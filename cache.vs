package nn

import "gpu"
import "tensor"
import { Float, SdpaOptions, Tensor } from "tensor"

/// The size and type of a `KvCache`.
@derive(Copy, Clone, Debug)
public struct CacheOptions {
    layers: uint
    kvHeads: uint
    headDim: uint
    maxLen: uint
    batch: uint
    initialLen: uint
    encoding: Encoding
}

implement CacheOptions {
    /// A cache for a model with `layers` attention layers, for up to `maxLen`
    /// tokens. `F16`, for one sequence, with room for 4,096 tokens at first.
    public func new(layers: uint, kvHeads: uint, headDim: uint, maxLen: uint) -> CacheOptions {
        CacheOptions { layers, kvHeads, headDim, maxLen, batch: 1, initialLen: 4096, encoding: Encoding.F16 }
    }

    public func withEncoding(var self, encoding: Encoding) -> CacheOptions {
        self.encoding = encoding
        self
    }

    public func withBatch(var self, batch: uint) -> CacheOptions {
        self.batch = batch
        self
    }

    /// How many tokens to make room for at first. The cache doubles from there.
    public func withInitialLen(var self, n: uint) -> CacheOptions {
        self.initialLen = n
        self
    }
}

/// One layer's keys and values, each `[batch, capacity, kvHeads, headDim]`.
struct LayerCache {
    keys: Weight
    values: Weight
    len: uint
}

/// The keys and values of the tokens a model has already read, so each new
/// token costs one step instead of a pass over the whole text.
///
/// ```vertex
/// cache.reserve(tokens)?                          // the only part that can fail
/// let turn = rope.at(cache.len(), tokens)
/// for (i, layer) in layers.iter().enumerate() {
///     x = layer.forward(&x, &turn, &mut cache, i)
/// }
/// ```
public struct KvCache {
    layers: Vec<LayerCache>
    opts: CacheOptions
    device: gpu.Device
}

implement KvCache {
    public func new(opts: &CacheOptions, device: &gpu.Device) -> Result<KvCache> {
        let capacity = opts.initialLen.min(opts.maxLen)
        var layers: Vec<LayerCache> = Vec.withCapacity(opts.layers)
        for _ in 0..opts.layers {
            layers.push(newLayer(opts, capacity, device)?)
        }
        Ok(KvCache { layers, opts: *opts, device: device.clone() })
    }

    /// Tokens every layer holds.
    public func len(&self) -> uint {
        self.layers.iter().map(func(l) { l.len }).min().unwrapOr(0)
    }

    public func isEmpty(&self) -> bool {
        self.len() == 0
    }

    /// Tokens there's room for without growing.
    public func capacity(&self) -> uint {
        self.layers.iter().map(func(l) { l.keys.shape().dim(1) }).min().unwrapOr(0)
    }

    /// The device memory it takes, in bytes.
    public func nbytes(&self) -> uint {
        self.layers.iter().map(func(l) { l.keys.nbytes() + l.values.nbytes() }).sum()
    }

    /// Makes room for `extra` more tokens, doubling the capacity as needed.
    /// Call it before each step. An `Err` leaves the cache usable as it was.
    public func reserve(&mut self, extra: uint) -> Result<()> {
        let needed = self.len() + extra
        if needed > self.opts.maxLen {
            return Err(Error.ContextFull { needed, max: self.opts.maxLen })
        }
        let have = self.capacity()
        if needed <= have {
            return Ok(())
        }
        let capacity = needed.max(have * 2).min(self.opts.maxLen)
        for l in &mut self.layers {
            // A layer can be ahead, if an earlier `reserve` failed part way.
            if l.keys.shape().dim(1) >= capacity {
                continue
            }
            var bigger = newLayer(&self.opts, capacity, &self.device)?
            bigger.keys.writeWeightAt(1, 0, &l.keys)
            bigger.values.writeWeightAt(1, 0, &l.values)
            bigger.len = l.len
            *l = bigger
        }
        Ok(())
    }

    /// Forgets everything after the first `n` tokens, such as to reuse a
    /// shared prefix. Does nothing if there are no more than `n`.
    public func truncate(&mut self, n: uint) {
        for l in &mut self.layers {
            l.len = l.len.min(n)
        }
    }

    /// Forgets every token, and keeps the memory.
    public func clear(&mut self) {
        self.truncate(0)
    }

    /// Adds `k` and `v`, `[batch, seq, kvHeads, headDim]`, to a layer. Panics if
    /// there's no room: `reserve` first.
    public func append<T: Float>(&mut self, layer: uint, k: &Tensor<T>, v: &Tensor<T>) {
        let l = &mut self.layers[layer]
        let (seq, capacity) = (k.shape().dim(1), l.keys.shape().dim(1))
        if seq > capacity - l.len {
            panic("nn: no room for {} more tokens in a cache holding {} of {}; call reserve first", seq, l.len, capacity)
        }
        l.keys.writeAt(1, l.len, k)
        l.values.writeAt(1, l.len, v)
        l.len += seq
    }

    /// Attention of `q` over a layer's tokens.
    public func attend<T: Float>(&self, layer: uint, q: &Tensor<T>, opts: &SdpaOptions) -> Tensor<T> {
        let l = &self.layers[layer]
        let opts = opts.withKeyLen(l.len)
        match (&l.keys, &l.values) {
            (Weight.F32(k), Weight.F32(v)) => tensor.sdpa(q, k, v, &opts)
            (Weight.F16(k), Weight.F16(v)) => tensor.sdpa(q, k, v, &opts)
            (Weight.BF16(k), Weight.BF16(v)) => tensor.sdpa(q, k, v, &opts)
            _ => panic("nn: a cache's keys and values have the same type")
        }
    }
}

func newLayer(opts: &CacheOptions, capacity: uint, device: &gpu.Device) -> Result<LayerCache> {
    let shape = [opts.batch, capacity, opts.kvHeads, opts.headDim]
    Ok(LayerCache {
        keys: Weight.zeros(opts.encoding, &shape, device, "the KV cache")?,
        values: Weight.zeros(opts.encoding, &shape, device, "the KV cache")?,
        len: 0,
    })
}
