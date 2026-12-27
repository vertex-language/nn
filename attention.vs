package nn

import "tensor"
import { Float, Mask, SdpaOptions, Tensor } from "tensor"

/// The shape and options of an `Attention` layer.
@derive(Copy, Clone, Debug)
public struct AttentionConfig {
    hidden: uint
    heads: uint
    kvHeads: uint
    headDim: uint
    mask: Mask
    qkNorm: Option<float32>
    scale: Option<float32>
    logitCap: Option<float32>
}

implement AttentionConfig {
    /// Causal attention with `heads` heads over `hidden` values, each head
    /// `hidden / heads` wide and with keys of its own.
    public func new(hidden: uint, heads: uint) -> AttentionConfig {
        if heads == 0 {
            panic("nn: attention with 0 heads")
        }
        AttentionConfig {
            hidden, heads, kvHeads: heads, headDim: hidden / heads,
            mask: Mask.Causal, qkNorm: None, scale: None, logitCap: None,
        }
    }

    /// Shares each key and value head between `heads / n` query heads.
    public func withKvHeads(var self, n: uint) -> AttentionConfig {
        self.kvHeads = n
        self
    }

    /// Heads that aren't `hidden / heads` wide, as in Qwen3 and Gemma.
    public func withHeadDim(var self, n: uint) -> AttentionConfig {
        self.headDim = n
        self
    }

    public func withMask(var self, mask: Mask) -> AttentionConfig {
        self.mask = mask
        self
    }

    /// Normalizes queries and keys, with this epsilon: Qwen3 and Gemma 3.
    public func withQkNorm(var self, eps: float32) -> AttentionConfig {
        self.qkNorm = Some(eps)
        self
    }

    /// Multiplies scores by `scale` instead of `1 / sqrt(headDim)`. For Gemma,
    /// `1 / sqrt(query_pre_attn_scalar)`.
    public func withScale(var self, scale: float32) -> AttentionConfig {
        self.scale = Some(scale)
        self
    }

    /// Limits scores to `±cap`, as Gemma 2 does.
    public func withLogitCap(var self, cap: float32) -> AttentionConfig {
        self.logitCap = Some(cap)
        self
    }
}

enum QkvProj<T: Float> {
    Separate(Linear<T>, Linear<T>, Linear<T>)
    Fused(Weight)
}

/// Multi-head attention, with rotary positions and an optional cache.
public struct Attention<T: Float> {
    qkv: QkvProj<T>
    out: Linear<T>
    qNorm: Option<RmsNorm<T>>
    kNorm: Option<RmsNorm<T>>
    config: AttentionConfig
    opts: SdpaOptions
}

implement<T: Float> Attention<T> {
    /// A layer from its parts, for checkpoints that store them differently,
    /// such as Q, K and V in one weight. `norms` are for queries and keys.
    public func new(
        config: &AttentionConfig,
        q: Linear<T>, k: Linear<T>, v: Linear<T>, out: Linear<T>,
        norms: Option<(RmsNorm<T>, RmsNorm<T>)>,
    ) -> Attention<T> {
        if config.kvHeads == 0 || config.heads % config.kvHeads != 0 {
            panic("nn: {} heads can't share {} key heads", config.heads, config.kvHeads)
        }
        var opts = SdpaOptions.new().withMask(config.mask)
        if let Some(s) = config.scale {
            opts = opts.withScale(s)
        }
        if let Some(c) = config.logitCap {
            opts = opts.withLogitCap(c)
        }
        let (qNorm, kNorm) = match norms {
            Some((a, b)) => (Some(a), Some(b))
            None => (None, None)
        }
        let qkv = if config.headDim <= 256 && q.bias().isNone() && k.bias().isNone() && v.bias().isNone() {
            match Weight.concatRows(&[q.weight(), k.weight(), v.weight()]) {
                Some(w) => QkvProj.Fused(w)
                None => QkvProj.Separate(q, k, v)
            }
        } else {
            QkvProj.Separate(q, k, v)
        }
        Attention { qkv, out, qNorm, kNorm, config: *config, opts }
    }

    /// Loads `q_proj`, `k_proj`, `v_proj` and `o_proj`, with biases where the
    /// checkpoint has them, and `q_norm` and `k_norm` if the config asks.
    public func load(w: &WeightLoader, config: &AttentionConfig) -> (Attention<T>, error<Error>) {
        let (wide, narrow) = (config.heads * config.headDim, config.kvHeads * config.headDim)
        let norms = match config.qkNorm {
            Some(eps) => Some((
                RmsNorm.load(&w.scope("q_norm"), config.headDim, eps)?,
                RmsNorm.load(&w.scope("k_norm"), config.headDim, eps)?,
            ))
            None => None
        }
        Attention.new(
            config,
            Linear.load(&w.scope("q_proj"), config.hidden, wide)?,
            Linear.load(&w.scope("k_proj"), config.hidden, narrow)?,
            Linear.load(&w.scope("v_proj"), config.hidden, narrow)?,
            Linear.load(&w.scope("o_proj"), wide, config.hidden)?,
            norms,
        )
    }

    /// Attention within `x`, `[batch, seq, hidden]`, and nothing before it.
    public func forward(&self, x: &Tensor<T>, turn: &Rotation) -> Tensor<T> {
        let s = x.shape()
        if s.rank() != 3 {
            panic("nn: attention needs [batch, seq, hidden], and got {}", s)
        }
        let (batch, seq) = (s.dim(0), s.dim(1))
        let c = &self.config
        match &self.qkv {
            QkvProj.Fused(w) => {
                let qkv = w.linear(x)
                let dev = x.device()
                var k = tensor.on(dev).zeros<T>(&[batch, seq, c.kvHeads, c.headDim])
                var v = tensor.on(dev).zeros<T>(&[batch, seq, c.kvHeads, c.headDim])
                let qNormW = match &self.qNorm { Some(n) => Some(n.weight()); None => None }
                let kNormW = match &self.kNorm { Some(n) => Some(n.weight()); None => None }
                let eps = match &self.qNorm {
                    Some(n) => n.eps()
                    None => match &self.kNorm { Some(n) => n.eps(); None => 1.0e-6f32 }
                }
                let q = tensor.qkvPostRopeCache(
                    &qkv, qNormW, kNormW, eps, turn.table(), turn.start(), turn.pairing(),
                    c.heads, c.kvHeads, c.headDim, &mut k, &mut v, 0,
                )
                self.join(tensor.sdpa(&q, &k, &v, &self.opts))
            }
            QkvProj.Separate(ql, kl, vl) => {
                let (q, k, v) = self.projectSeparate(x, turn, ql, kl, vl)
                self.join(tensor.sdpa(&q, &k, &v, &self.opts))
            }
        }
    }

    /// Adds `x` to the cache, and attends over everything in it. `turn` must
    /// start at the cache's length before the step, and the cache must have
    /// room: see `KvCache.reserve`.
    public func forwardCached(&self, x: &Tensor<T>, turn: &Rotation, cache: &mut KvCache, layer: uint) -> Tensor<T> {
        match &self.qkv {
            QkvProj.Fused(w) => {
                let s = x.shape()
                if s.rank() != 3 {
                    panic("nn: attention needs [batch, seq, hidden], and got {}", s)
                }
                let qkv = w.linear(x)
                let q = cache.appendQkvFused(layer, &qkv, &self.qNorm, &self.kNorm, turn, &self.config)
                self.join(cache.attend(layer, &q, &self.opts))
            }
            QkvProj.Separate(ql, kl, vl) => {
                let (q, k, v) = self.projectSeparate(x, turn, ql, kl, vl)
                cache.append(layer, &k, &v)
                self.join(cache.attend(layer, &q, &self.opts))
            }
        }
    }

    /// Graph-capturable single-token cached attention reading `[id, pos, kvLen, 0]`
    /// from `state`. Returns `None` if this layer's shape doesn't support indirect capture.
    public func forwardCachedIndirect(&self, x: &Tensor<T>, turn: &Rotation, state: &Tensor<uint32>, cache: &mut KvCache, layer: uint) -> Option<Tensor<T>> {
        match &self.qkv {
            QkvProj.Fused(w) => {
                let qkv = w.linear(x)
                let q = cache.appendQkvIndirect(layer, &qkv, &self.qNorm, &self.kNorm, turn, state, &self.config)
                let y = cache.attendIndirect(layer, &q, state, &self.opts)?
                Some(self.join(y))
            }
            QkvProj.Separate(_, _, _) => None
        }
    }

    /// Q, K and V as `[batch, seq, heads, headDim]`, normalized and rotated.
    func projectSeparate(&self, x: &Tensor<T>, turn: &Rotation, ql: &Linear<T>, kl: &Linear<T>, vl: &Linear<T>) -> (Tensor<T>, Tensor<T>, Tensor<T>) {
        let s = x.shape()
        if s.rank() != 3 {
            panic("nn: attention needs [batch, seq, hidden], and got {}", s)
        }
        let (batch, seq) = (s.dim(0), s.dim(1))
        let c = &self.config
        var q = ql.forward(x).reshape(&[batch, seq, c.heads, c.headDim])
        var k = kl.forward(x).reshape(&[batch, seq, c.kvHeads, c.headDim])
        let v = vl.forward(x).reshape(&[batch, seq, c.kvHeads, c.headDim])
        if let Some(n) = &self.qNorm {
            q = n.forward(&q)
        }
        if let Some(n) = &self.kNorm {
            k = n.forward(&k)
        }
        (turn.apply(&q), turn.apply(&k), v)
    }

    func join(&self, y: Tensor<T>) -> Tensor<T> {
        let (batch, seq) = (y.shape().dim(0), y.shape().dim(1))
        self.out.forward(&y.reshape(&[batch, seq, self.config.heads * self.config.headDim]))
    }
}
