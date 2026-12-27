package nn

import { Float, Tensor } from "tensor"

/// `x @ weightᵀ + bias`, over the last axis of `x`.
///
/// The weight stays in the type its file has and the result is in `T`, so one
/// layer type serves every checkpoint.
public struct Linear<T: Float> {
    weight: Weight
    bias: Option<Tensor<T>>
}

implement<T: Float> Linear<T> {
    /// A layer from its parts. `weight` is `[outputs, inputs]` and `bias` is
    /// `[outputs]`. Panics if they aren't.
    public func new(weight: Weight, bias: Option<Tensor<T>>) -> Linear<T> {
        let s = weight.shape()
        if s.rank() != 2 {
            panic("nn: a linear weight is [outputs, inputs], and got {}", s)
        }
        if let Some(b) = &bias {
            if b.rank() != 1 || b.numel() != s.dim(0) {
                panic("nn: a bias of shape {} doesn't fit a weight of shape {}", b.shape(), s)
            }
        }
        Linear { weight, bias }
    }

    /// Loads `weight`, and `bias` if the checkpoint has one.
    public func load(w: &WeightLoader, inputs: uint, outputs: uint) -> (Linear<T>, error<Error>) {
        let weight = w.weight("weight", &[outputs, inputs])?
        let bias = if w.has("bias") { Some(w.dense<T>("bias", &[outputs])?) } else { None }
        Linear { weight, bias }
    }

    public func weight(&self) -> &Weight {
        &self.weight
    }

    public func bias(&self) -> Option<&Tensor<T>> {
        self.bias.asRef()
    }
}

implement<T: Float> Module<T> for Linear<T> {
    func forward(&self, x: &Tensor<T>) -> Tensor<T> {
        let y = self.weight.linear(x)
        match &self.bias {
            Some(b) => &y + b
            None => y
        }
    }
}
