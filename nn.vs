/// Neural network layers on `tensor`, and loading their weights.
///
/// ```vertex
/// import "nn"
/// import "safetensors"
/// import { Linear, Module, WeightLoader } from "nn"
///
/// let ckpt = safetensors.Checkpoint.openBlocking("model.safetensors")?
/// let load = WeightLoader.new(&ckpt, tensor.defaultDevice())
/// let up = Linear<float32>.load(&load.scope("layers").at(0), 8, 16)?
/// let y = nn.silu(&up.forward(&x))
/// ```
///
/// A model is a struct whose fields are layers: no registration and no base
/// class. Layers are generic over the type they compute in; weights keep the
/// type their file has. Every GPU kernel is in `tensor`.
///
/// `Attention`, `KvCache` and `RotaryEmbedding` make a transformer: see
/// `examples/tiny_transformer`.
package nn

import { Float, Tensor } from "tensor"

/// A layer with one input and one output.
///
/// `forward` panics on a shape mistake or a device error, as `tensor`'s
/// operators do.
public trait Module<T: Float> {
    func forward(&self, x: &Tensor<T>) -> Tensor<T>
}
