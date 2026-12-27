package nn

import { PhantomData } from "marker"
import "tensor"
import { Float, Tensor } from "tensor"

// Both norms compute in `float32` whatever `T` is: squaring a `float16` above
// 255 overflows, and model activations do get that large.

/// Root-mean-square normalization over the last axis:
/// `x / sqrt(mean(x²) + eps) * weight`.
public struct RmsNorm<T: Float> {
    weight: Tensor<float32>
    eps: float32
    marker: PhantomData<T>
}

implement<T: Float> RmsNorm<T> {
    /// `weight` is `[dim]`.
    public func new(weight: Tensor<float32>, eps: float32) -> RmsNorm<T> {
        if weight.rank() != 1 {
            panic("nn: a norm's weight has one axis, and got {}", weight.shape())
        }
        RmsNorm { weight, eps, marker: PhantomData }
    }

    public func load(w: &WeightLoader, dim: uint, eps: float32) -> (RmsNorm<T>, error<Error>) {
        RmsNorm.new(w.dense<float32>("weight", &[dim])?, eps)
    }

    /// Fused residual add + RMSNorm: returns `(x + delta, rmsNorm(x + delta))`.
    public func addForward(&self, x: &Tensor<T>, delta: &Tensor<T>) -> (Tensor<T>, Tensor<T>) {
        tensor.addRmsNorm(x, delta, &self.weight, self.eps)
    }

    internal func weight(&self) -> &Tensor<float32> {
        &self.weight
    }

    internal func eps(&self) -> float32 {
        self.eps
    }
}

implement<T: Float> Module<T> for RmsNorm<T> {
    func forward(&self, x: &Tensor<T>) -> Tensor<T> {
        tensor.rmsNorm(x, &self.weight, self.eps)
    }
}

/// Normalization to mean 0 and variance 1 over the last axis:
/// `(x - mean(x)) / sqrt(var(x) + eps) * weight + bias`.
public struct LayerNorm<T: Float> {
    weight: Tensor<float32>
    bias: Option<Tensor<float32>>
    eps: float32
    marker: PhantomData<T>
}

implement<T: Float> LayerNorm<T> {
    /// `weight` is `[dim]`, and so is `bias`.
    public func new(weight: Tensor<float32>, bias: Option<Tensor<float32>>, eps: float32) -> LayerNorm<T> {
        if weight.rank() != 1 {
            panic("nn: a norm's weight has one axis, and got {}", weight.shape())
        }
        if let Some(b) = &bias {
            if b.shape() != weight.shape() {
                panic("nn: a bias of shape {} doesn't fit a norm of shape {}", b.shape(), weight.shape())
            }
        }
        LayerNorm { weight, bias, eps, marker: PhantomData }
    }

    /// Loads `weight`, and `bias` if the checkpoint has one.
    public func load(w: &WeightLoader, dim: uint, eps: float32) -> (LayerNorm<T>, error<Error>) {
        let weight = w.dense<float32>("weight", &[dim])?
        let bias = if w.has("bias") { Some(w.dense<float32>("bias", &[dim])?) } else { None }
        LayerNorm.new(weight, bias, eps)
    }
}

implement<T: Float> Module<T> for LayerNorm<T> {
    func forward(&self, x: &Tensor<T>) -> Tensor<T> {
        checkDim(x, &self.weight)
        let x = x.cast<float32>()
        let d = &x - &x.mean(tensor.keep(-1))
        let scale = ((&d * &d).mean(tensor.keep(-1)) + self.eps).rsqrt()
        let y = (&d * &scale) * &self.weight
        match &self.bias {
            Some(b) => (&y + b).cast<T>()
            None => y.cast<T>()
        }
    }
}

/// Broadcasting would accept a last axis of 1, and give a wrong answer.
func checkDim<T: Float>(x: &Tensor<T>, weight: &Tensor<float32>) {
    if x.rank() == 0 || x.shape().dim(-1) != weight.numel() {
        panic("nn: a norm over {} values got an input of shape {}", weight.numel(), x.shape())
    }
}
