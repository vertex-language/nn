package nn

import "tensor"
import { Float, Tensor } from "tensor"

/// The activation on a gated layer's gate.
@derive(Copy, Clone, PartialEq, Eq, Debug)
public enum Activation {
    /// SwiGLU: Llama, Qwen, Mistral, Phi.
    Silu
    /// GeGLU with the tanh approximation: Gemma.
    GeluTanh
}

enum GateUpProj<T: Float> {
    Separate(Linear<T>, Linear<T>)
    Fused(Weight)
}

/// `down(activation(gate(x)) * up(x))`: the feed-forward half of a
/// transformer block. Automatically fuses bias-free `gate` + `up` weights of
/// matching encoding into one linear projection + fused SwiGLU/GeGLU split.
public struct GatedMlp<T: Float> {
    gateUp: GateUpProj<T>
    down: Linear<T>
    activation: Activation
}

implement<T: Float> GatedMlp<T> {
    public func new(gate: Linear<T>, up: Linear<T>, down: Linear<T>, activation: Activation) -> GatedMlp<T> {
        let gateUp = if gate.bias().isNone() && up.bias().isNone() {
            match Weight.concatRows(&[gate.weight(), up.weight()]) {
                Some(w) => GateUpProj.Fused(w)
                None => GateUpProj.Separate(gate, up)
            }
        } else {
            GateUpProj.Separate(gate, up)
        }
        GatedMlp { gateUp, down, activation }
    }

    /// Loads `gate_proj`, `up_proj` and `down_proj`.
    public func load(w: &WeightLoader, dim: uint, hidden: uint, activation: Activation) -> (GatedMlp<T>, error<Error>) {
        let gate = Linear.load(&w.scope("gate_proj"), dim, hidden)?
        let up = Linear.load(&w.scope("up_proj"), dim, hidden)?
        let down = Linear.load(&w.scope("down_proj"), hidden, dim)?
        GatedMlp.new(gate, up, down, activation)
    }
}

implement<T: Float> Module<T> for GatedMlp<T> {
    func forward(&self, x: &Tensor<T>) -> Tensor<T> {
        let act = match &self.gateUp {
            GateUpProj.Fused(w) => {
                let gu = w.linear(x)
                match self.activation {
                    Activation.Silu => tensor.swigluSplit(&gu)
                    Activation.GeluTanh => tensor.gegluSplit(&gu)
                }
            }
            GateUpProj.Separate(gate, up) => {
                let (g, u) = (gate.forward(x), up.forward(x))
                match self.activation {
                    Activation.Silu => swiglu(&g, &u)
                    Activation.GeluTanh => geglu(&g, &u)
                }
            }
        }
        self.down.forward(&act)
    }
}
