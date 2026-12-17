package nn

import "gpu"
import "tensor"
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

/// Rotary position embedding: the angle each position turns each pair of
/// values by.
///
/// `at` works out the angles for one step, and every layer of that step
/// shares them:
///
/// ```vertex
/// let rope = RotaryEmbedding.new(128, 1.0e6, RopeScaling.None, RopePairing.Halves, &device)
/// let turn = rope.at(cache.len(), 1)
/// ```
///
/// Models with two base frequencies, such as Gemma 3, hold two of these.
public struct RotaryEmbedding {
    /// Radians per position, for each pair.
    frequencies: Vec<float64>
    pairing: RopePairing
    device: gpu.Device
}

/// The rotation for a run of positions, from `RotaryEmbedding.at`.
public struct Rotation {
    table: Tensor<float32>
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
        RotaryEmbedding { frequencies, pairing, device: device.clone() }
    }

    /// The rotation for positions `start ..< start + len`. Computed on the
    /// host in `float64`, so far positions stay accurate on every device.
    public func at(&self, start: uint, len: uint) -> Rotation {
        var table: Vec<float32> = Vec.withCapacity(len * self.frequencies.len() * 2)
        for p in start..start + len {
            for f in &self.frequencies {
                let angle = (p as float64) * *f
                table.push(angle.cos() as float32)
                table.push(angle.sin() as float32)
            }
        }
        let table = tensor.on(&self.device).fromSlice(&table[..], &[len, self.frequencies.len(), 2])
        Rotation { table, pairing: self.pairing }
    }
}

implement Rotation {
    /// How many positions it covers.
    public func len(&self) -> uint {
        self.table.shape().dim(0)
    }

    /// Rotates `x`, of shape `[batch, len, heads, headDim]`.
    public func apply<T: Float>(&self, x: &Tensor<T>) -> Tensor<T> {
        tensor.rope(x, &self.table, self.pairing)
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
