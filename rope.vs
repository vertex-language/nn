package nn

import "gpu"
import "tensor"
import { Mutex } from "sync"
import { Float, RopePairing, Tensor } from "tensor"

/// How a model stretches rotary positions past the context it was first
/// trained on.
@derive(Copy, Clone, PartialEq, Debug)
public enum RopeScaling {
    None
    /// Positions divided by a factor: Gemma 3's global layers.
    Linear(float64)
    /// Llama 3.1 and 3.2: slow frequencies divided by `factor`, fast ones
    /// kept, and a blend between.
    Llama3 { factor: float64; lowFreqFactor: float64; highFreqFactor: float64; originalContext: uint }
}

/// Cached precomputed `[capacity, pairs, 2]` cos/sin table on GPU.
struct RopeTableCache {
    table: Option<Tensor<float32>>
    capacity: uint
}

// `Tensor<float32>` is `Send`.
unsafe implement Send for RopeTableCache {}

/// Rotary position embedding: the angle each position turns each pair of
/// values by.
///
/// Precomputes and caches the cos/sin table on the device in `float64` so
/// per-token decode steps perform zero host trig, zero GPU allocation, and zero
/// host-to-device transfers.
public struct RotaryEmbedding {
    /// Radians per position, for each pair.
    frequencies: Vec<float64>
    pairing: RopePairing
    device: gpu.Device
    cache: Mutex<RopeTableCache>
}

/// The rotation for a run of positions, from `RotaryEmbedding.at`.
public struct Rotation {
    table: Tensor<float32>
    start: uint
    len: uint
    pairing: RopePairing
}

implement RotaryEmbedding {
    /// Rotates `dim` values of each head, usually all of them. `base` is
    /// `rope_theta` in a Hugging Face config.
    public func new(dim: uint, base: float64, scaling: RopeScaling, pairing: RopePairing, device: &gpu.Device) -> RotaryEmbedding {
        if dim % 2 != 0 {
            panic("nn: rotary positions need an even number of values, and got {}", dim)
        }
        var frequencies: Vec<float64> = Vec.withCapacity(dim / 2)
        for i in 0..dim / 2 {
            frequencies.push(scaled(base.powf(-2.0 * (i as float64) / (dim as float64)), scaling))
        }
        RotaryEmbedding {
            frequencies,
            pairing,
            device: device.clone(),
            cache: Mutex.new(RopeTableCache { table: None, capacity: 0 }),
        }
    }

    /// The rotation for positions `start ..< start + len`. Computed on the
    /// host in `float64`, cached on the device, and reused across steps.
    public func at(&self, start: uint, len: uint) -> Rotation {
        let needed = start + len
        var g = self.cache.lock()
        if g.capacity < needed || g.table.isNone() {
            var cap: uint = if g.capacity == 0 { 4096 } else { g.capacity }
            while cap < needed {
                cap *= 2
            }
            let pairs = self.frequencies.len()
            var host: Vec<float32> = Vec.withCapacity(cap * pairs * 2)
            for p in 0..cap {
                for f in &self.frequencies {
                    let angle = (p as float64) * *f
                    host.push(angle.cos() as float32)
                    host.push(angle.sin() as float32)
                }
            }
            g.table = Some(tensor.on(&self.device).fromSlice(&host[..], &[cap, pairs, 2]))
            g.capacity = cap
        }
        let table = g.table.asRef().unwrap().clone()
        Rotation { table, start, len, pairing: self.pairing }
    }
}

implement Rotation {
    /// How many positions it covers.
    public func len(&self) -> uint {
        self.len
    }

    /// Total cached positions in the underlying GPU RoPE table.
    public func tableCapacity(&self) -> uint {
        self.table.shape().dim(0)
    }

    /// Starting position in the cached RoPE table.
    internal func start(&self) -> uint {
        self.start
    }

    /// Underlying `[capacity, pairs, 2]` cos/sin table on the device.
    internal func table(&self) -> &Tensor<float32> {
        &self.table
    }

    internal func pairing(&self) -> RopePairing {
        self.pairing
    }

    /// Rotates `x`, of shape `[batch, len, heads, headDim]`.
    public func apply<T: Float>(&self, x: &Tensor<T>) -> Tensor<T> {
        tensor.ropeAt(x, &self.table, self.start, self.pairing)
    }
}

func scaled(f: float64, scaling: RopeScaling) -> float64 {
    match scaling {
        RopeScaling.None => f
        RopeScaling.Linear(factor) => f / factor
        RopeScaling.Llama3 { factor, lowFreqFactor, highFreqFactor, originalContext } => {
            // Turns a pair makes over the original context.
            let turns = (originalContext as float64) * f / 6.283185307179586
            if turns < lowFreqFactor {
                f / factor
            } else if turns > highFreqFactor {
                f
            } else {
                let t = (turns - lowFreqFactor) / (highFreqFactor - lowFreqFactor)
                (1.0 - t) * f / factor + t * f
            }
        }
    }
}
