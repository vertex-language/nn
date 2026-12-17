package nn

import "gpu"
import "tensor"
import { Float, Shape, Tensor } from "tensor"

/// How a weight's bytes are encoded, in either file format.
@derive(Copy, Clone, PartialEq, Eq, Debug)
public enum Encoding {
    F32
    F16
    BF16
}

implement Encoding {
    /// Bytes per element.
    public func size(self) -> uint {
        match self {
            Encoding.F32 => 4
            Encoding.F16 | Encoding.BF16 => 2
        }
    }
}

/// A weight as its file holds it, before it goes to a device. `data` usually
/// borrows a memory-mapped file.
public struct RawWeight<a> {
    public encoding: Encoding
    /// Row-major, outermost axis first.
    public shape: Vec<uint>
    public data: &a [uint8]
}

/// A weight on a device, in the type its file has.
///
/// `Linear` computes with it directly, so a 16-bit model keeps its size in
/// memory whatever type it computes in.
public enum Weight {
    F32(Tensor<float32>)
    F16(Tensor<float16>)
    BF16(Tensor<bfloat16>)
}

implement Weight {
    /// Zeros of a type chosen at run time. `name` is for the error.
    func zeros(encoding: Encoding, shape: &[uint], device: &gpu.Device, name: &string) -> Result<Weight> {
        let on = tensor.on(device)
        let r = match encoding {
            Encoding.F32 => on.tryZeros<float32>(shape).map(func(t) { Weight.F32(t) })
            Encoding.F16 => on.tryZeros<float16>(shape).map(func(t) { Weight.F16(t) })
            Encoding.BF16 => on.tryZeros<bfloat16>(shape).map(func(t) { Weight.BF16(t) })
        }
        r.mapErr(func(e) { allocError(e, name, Shape.new(shape).numel() * encoding.size()) })
    }

    /// `Tensor.writeAt`, converting `src`.
    func writeAt<T: Float>(&mut self, axis: int, start: uint, src: &Tensor<T>) {
        match self {
            Weight.F32(t) => t.writeAt(axis, start, src)
            Weight.F16(t) => t.writeAt(axis, start, src)
            Weight.BF16(t) => t.writeAt(axis, start, src)
        }
    }

    func writeWeightAt(&mut self, axis: int, start: uint, src: &Weight) {
        match src {
            Weight.F32(t) => self.writeAt(axis, start, t)
            Weight.F16(t) => self.writeAt(axis, start, t)
            Weight.BF16(t) => self.writeAt(axis, start, t)
        }
    }

    public func encoding(&self) -> Encoding {
        match self {
            Weight.F32(_) => Encoding.F32
            Weight.F16(_) => Encoding.F16
            Weight.BF16(_) => Encoding.BF16
        }
    }

    public func shape(&self) -> &Shape {
        match self {
            Weight.F32(t) => t.shape()
            Weight.F16(t) => t.shape()
            Weight.BF16(t) => t.shape()
        }
    }

    /// The device memory it takes, in bytes.
    public func nbytes(&self) -> uint {
        self.shape().numel() * self.encoding().size()
    }

    /// Converted to `T`.
    public func cast<T: Float>(&self) -> Tensor<T> {
        match self {
            Weight.F32(t) => t.cast<T>()
            Weight.F16(t) => t.cast<T>()
            Weight.BF16(t) => t.cast<T>()
        }
    }

    /// The rows `ids` names, converted to `T`.
    public func take<T: Float>(&self, ids: &Tensor<uint32>) -> Tensor<T> {
        match self {
            Weight.F32(t) => t.take(ids).cast<T>()
            Weight.F16(t) => t.take(ids).cast<T>()
            Weight.BF16(t) => t.take(ids).cast<T>()
        }
    }

    /// `x @ selfᵀ`, for a weight of shape `[outputs, inputs]`.
    public func linear<T: Float>(&self, x: &Tensor<T>) -> Tensor<T> {
        match self {
            Weight.F32(t) => tensor.linear(x, t)
            Weight.F16(t) => tensor.linear(x, t)
            Weight.BF16(t) => tensor.linear(x, t)
        }
    }
}
