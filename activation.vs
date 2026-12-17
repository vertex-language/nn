package nn

import "tensor"
import { BinaryOp, Float, Tensor, UnaryOp } from "tensor"

// Each op is a type `tensor` compiles into one kernel. All compute in
// `float32` and round once.

/// `max(x, 0)`.
public struct ReluOp {}
/// `x * sigmoid(x)`, also called swish.
public struct SiluOp {}
/// `x * Φ(x)`, with Φ the normal distribution: PyTorch's default `gelu`.
public struct GeluOp {}
/// `gelu`'s tanh approximation: `approximate="tanh"` in PyTorch, and
/// `gelu_pytorch_tanh` in Hugging Face configs.
public struct GeluTanhOp {}
/// `silu(gate) * up`.
public struct SwiGluOp {}
/// `geluTanh(gate) * up`, as Gemma uses.
public struct GeGluOp {}

@inline
func silu32(x: float32) -> float32 {
    x / (1.0 + (-x).exp())
}

@inline
func geluTanh32(x: float32) -> float32 {
    // sqrt(2 / π)
    0.5 * x * (1.0 + (0.7978845608 * (x + 0.044715 * x * x * x)).tanh())
}

/// `x * erfc(-x / √2) / 2`. GPUs have no `erfc`, so this is the Chebyshev fit
/// from Numerical Recipes, whose relative error is under 1.2e-7 everywhere.
@inline
func gelu32(x: float32) -> float32 {
    let z = x.abs() * 0.7071067812
    let t = 1.0 / (1.0 + 0.5 * z)
    let p = -1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806
        + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
    let tail = 0.5 * t * (p - z * z).exp()
    if x >= 0.0 { x * (1.0 - tail) } else { x * tail }
}

implement<T: Float> UnaryOp<T> for ReluOp {
    func apply(a: T.Storage) -> T.Storage {
        let x = T.load32(a)
        // NaN passes through, as in PyTorch.
        T.store32(if x <= 0.0 { 0.0 } else { x })
    }
}
implement<T: Float> UnaryOp<T> for SiluOp {
    func apply(a: T.Storage) -> T.Storage { T.store32(silu32(T.load32(a))) }
}
implement<T: Float> UnaryOp<T> for GeluOp {
    func apply(a: T.Storage) -> T.Storage { T.store32(gelu32(T.load32(a))) }
}
implement<T: Float> UnaryOp<T> for GeluTanhOp {
    func apply(a: T.Storage) -> T.Storage { T.store32(geluTanh32(T.load32(a))) }
}
implement<T: Float> BinaryOp<T> for SwiGluOp {
    func apply(a: T.Storage, b: T.Storage) -> T.Storage { T.store32(silu32(T.load32(a)) * T.load32(b)) }
}
implement<T: Float> BinaryOp<T> for GeGluOp {
    func apply(a: T.Storage, b: T.Storage) -> T.Storage { T.store32(geluTanh32(T.load32(a)) * T.load32(b)) }
}

public func relu<T: Float>(x: &Tensor<T>) -> Tensor<T> { tensor.unary<T, ReluOp>(x) }
public func silu<T: Float>(x: &Tensor<T>) -> Tensor<T> { tensor.unary<T, SiluOp>(x) }
public func gelu<T: Float>(x: &Tensor<T>) -> Tensor<T> { tensor.unary<T, GeluOp>(x) }
public func geluTanh<T: Float>(x: &Tensor<T>) -> Tensor<T> { tensor.unary<T, GeluTanhOp>(x) }
/// The gate and the product in one kernel.
public func swiglu<T: Float>(gate: &Tensor<T>, up: &Tensor<T>) -> Tensor<T> { tensor.binary<T, SwiGluOp>(gate, up) }
public func geglu<T: Float>(gate: &Tensor<T>, up: &Tensor<T>) -> Tensor<T> { tensor.binary<T, GeGluOp>(gate, up) }
