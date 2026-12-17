package nn

import { Float, Tensor } from "tensor"

/// The activation on a gated layer's gate.
@derive(Copy, Clone, PartialEq, Eq, Debug)
public enum Activation {
    /// SwiGLU: Llama, Qwen, Mistral, Phi.
    Silu
    /// GeGLU with the tanh approximation: Gemma.
    GeluTanh
}

/// `down(activation(gate(x)) * up(x))`: the feed-forward half of a
/// transformer block.
public struct GatedMlp<T: Float> {
    gate: Linear<T>
    up: Linear<T>
    down: Linear<T>
    activation: Activation
}

implement<T: Float> GatedMlp<T> {
    public func new(gate: Linear<T>, up: Linear<T>, down: Linear<T>, activation: Activation) -> GatedMlp<T> {
        GatedMlp { gate, up, down, activation }
    }

    /// Loads `gate_proj`, `up_proj` and `down_proj`.
    public func load(w: &WeightLoader, dim: uint, hidden: uint, activation: Activation) -> Result<GatedMlp<T>> {
        Ok(GatedMlp {
            gate: Linear.load(&w.scope("gate_proj"), dim, hidden)?,
            up: Linear.load(&w.scope("up_proj"), dim, hidden)?,
            down: Linear.load(&w.scope("down_proj"), hidden, dim)?,
            activation,
        })
    }
}

implement<T: Float> Module<T> for GatedMlp<T> {
    func forward(&self, x: &Tensor<T>) -> Tensor<T> {
        let (gate, up) = (self.gate.forward(x), self.up.forward(x))
        self.down.forward(&match self.activation {
            Activation.Silu => swiglu(&gate, &up)
            Activation.GeluTanh => geglu(&gate, &up)
        })
    }
}
