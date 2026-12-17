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

/// Multi-head attention, with rotary positions and an optional cache.
public struct Attention<T: Float> {
    q: Linear<T>
    k: Linear<T>
    v: Linear<T>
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
        Attention { q, k, v, out, qNorm, kNorm, config: *config, opts }
    }

    /// Loads `q_proj`, `k_proj`, `v_proj` and `o_proj`, with biases where the
    /// checkpoint has them, and `q_norm` and `k_norm` if the config asks.
    public func load(w: &WeightLoader, config: &AttentionConfig) -> Result<Attention<T>> {
        let (wide, narrow) = (config.heads * config.headDim, config.kvHeads * config.headDim)
        let norms = match config.qkNorm {
            Some(eps) => Some((
                RmsNorm.load(&w.scope("q_norm"), config.headDim, eps)?,
                RmsNorm.load(&w.scope("k_norm"), config.headDim, eps)?,
            ))
            None => None
        }
        Ok(Attention.new(
            config,
            Linear.load(&w.scope("q_proj"), config.hidden, wide)?,
            Linear.load(&w.scope("k_proj"), config.hidden, narrow)?,
            Linear.load(&w.scope("v_proj"), config.hidden, narrow)?,
            Linear.load(&w.scope("o_proj"), wide, config.hidden)?,
            norms,
        ))
    }

    /// Attention within `x`, `[batch, seq, hidden]`, and nothing before it.
    public func forward(&self, x: &Tensor<T>, turn: &Rotation) -> Tensor<T> {
        let (q, k, v) = self.project(x, turn)
        self.join(tensor.sdpa(&q, &k, &v, &self.opts))
    }

    /// Adds `x` to the cache, and attends over everything in it. `turn` must
    /// start at the cache's length before the step, and the cache must have
    /// room: see `KvCache.reserve`.
    public func forwardCached(&self, x: &Tensor<T>, turn: &Rotation, cache: &mut KvCache, layer: uint) -> Tensor<T> {
        let (q, k, v) = self.project(x, turn)
        cache.append(layer, &k, &v)
        self.join(cache.attend(layer, &q, &self.opts))
    }

    /// Q, K and V as `[batch, seq, heads, headDim]`, normalized and rotated.
    func project(&self, x: &Tensor<T>, turn: &Rotation) -> (Tensor<T>, Tensor<T>, Tensor<T>) {
        let s = x.shape()
        if s.rank() != 3 {
            panic("nn: attention needs [batch, seq, hidden], and got {}", s)
        }
        let (batch, seq) = (s.dim(0), s.dim(1))
        let c = &self.config
        var q = self.q.forward(x).reshape(&[batch, seq, c.heads, c.headDim])
        var k = self.k.forward(x).reshape(&[batch, seq, c.kvHeads, c.headDim])
        let v = self.v.forward(x).reshape(&[batch, seq, c.kvHeads, c.headDim])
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
