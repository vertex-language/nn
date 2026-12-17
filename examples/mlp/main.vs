// Loads a small network from a .safetensors file and runs it.
//
//     vertex run ./examples/mlp
package main

import "nn"
import "safetensors"
import "tensor"
import { LayerNorm, Linear, Module, RmsNorm, WeightLoader } from "nn"
import { Float, Tensor } from "tensor"

/// A model is a struct whose fields are layers.
struct Mlp<T: Float> {
    norm1: LayerNorm<T>
    up: Linear<T>
    norm2: RmsNorm<T>
    down: Linear<T>
}

implement<T: Float> Mlp<T> {
    func load(w: &WeightLoader) -> nn.Result<Mlp<T>> {
        let layers = w.scope("layers")
        Ok(Mlp {
            norm1: LayerNorm.load(&w.scope("norm1"), 8, 1e-5)?,
            up: Linear.load(&layers.at(0), 8, 16)?,
            norm2: RmsNorm.load(&w.scope("norm2"), 16, 1e-5)?,
            down: Linear.load(&layers.at(1), 16, 3)?,
        })
    }
}

implement<T: Float> Module<T> for Mlp<T> {
    func forward(&self, x: &Tensor<T>) -> Tensor<T> {
        let h = nn.gelu(&self.up.forward(&self.norm1.forward(x)))
        self.down.forward(&self.norm2.forward(&h))
    }
}

func main() {
    let ckpt = safetensors.Checkpoint.openBlocking("tests/data/mlp.safetensors").expect("run this from the nn folder")
    let load = WeightLoader.new(&ckpt, tensor.defaultDevice())
    let model = match Mlp<float32>.load(&load) {
        Ok(m) => m
        Err(e) => panic("{}", e)
    }
    println("weights not used: {:?}", load.unused())
    println("{}", model.forward(&tensor.linspace<float32>(0.0, 10.0, 16).sin().reshape(&[2, 8])))
}
