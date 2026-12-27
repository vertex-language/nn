# nn

Neural network layers for [Vertex](https://github.com/vertex-language/vertex), and loading their weights from `.safetensors` and `.gguf` files. Runs on any `gpu.Device` through [tensor](https://github.com/vertex-language/tensor).

## Installation

Install [Vertex](https://github.com/vertex-language/vertex) if you haven't yet:

```bash
# Linux and macOS
curl -fsSL https://vertex-language.github.io/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://vertex-language.github.io/install.ps1 | iex
```

Then add `nn` to your module:

```bash
vertex add nn
```

## Usage

A model is a struct whose fields are layers. `load` builds it from a checkpoint, and `forward` runs it:

```vertex
import "nn"
import { Linear, Module, RmsNorm, WeightLoader } from "nn"
import { Float, Tensor } from "tensor"

struct FeedForward<T: Float> {
    norm: RmsNorm<T>
    up: Linear<T>
    down: Linear<T>
}

implement<T: Float> FeedForward<T> {
    func load(w: &WeightLoader, dim: uint, hidden: uint) -> (FeedForward<T>, error<nn.Error>) {
        FeedForward {
            norm: RmsNorm.load(&w.scope("norm"), dim, 1e-6)?,
            up: Linear.load(&w.scope("up_proj"), dim, hidden)?,
            down: Linear.load(&w.scope("down_proj"), hidden, dim)?,
        }
    }
}

implement<T: Float> Module<T> for FeedForward<T> {
    func forward(&self, x: &Tensor<T>) -> Tensor<T> {
        x + &self.down.forward(&nn.silu(&self.up.forward(&self.norm.forward(x))))
    }
}
```

Or add `nn` manually in `vs.mod`:

```pkl
deps {
    nn = "*"
}
```

### Loading Weights

`WeightLoader` is a cursor into a checkpoint. `scope` and `at` move down by name or layer number:

```vertex
let ckpt = safetensors.Checkpoint.openBlocking("model.safetensors")?
let load = WeightLoader.new(&ckpt, tensor.defaultDevice())
let layer0 = FeedForward<float32>.load(&load.scope("model.layers").at(0).scope("mlp"), 4096, 12288)?
```

| API | Purpose |
| --- | --- |
| `scope(name)`, `at(i)` | A loader for part of the model |
| `weight(name, shape)` | A `Weight`, kept in the type its file has |
| `dense<T>(name, shape)` | A `Tensor<T>`, converted |
| `weightRows(name, rows, shape)` | Some rows of a weight, for files that store several as one |
| `has(name)` | Whether an optional weight is there |
| `withNames(map)` | Translate names with a `NameMap`, for GGUF files |
| `unused()` | Weights nothing asked for, which usually means the wrong architecture |

Every load checks the shape. Errors give the weight's full name.

To load from somewhere else, implement `WeightSource`.

### Layers

| Area | Available APIs |
| --- | --- |
| Layers | `Linear`, `Embedding`, `GatedMlp`, `RmsNorm`, `LayerNorm` |
| Attention | `Attention`, with grouped heads, normalized Q and K, score caps, and causal or sliding-window masks |
| Positions | `RotaryEmbedding`, with linear and Llama 3 scaling, in both pairings |
| Cache | `KvCache`, in `F16`, `BF16` or `F32` |
| Activations | `relu`, `silu`, `gelu`, `geluTanh` |
| Gated activations | `swiglu`, `geglu`, each one GPU kernel |
| Weight types | `F32`, `F16`, `BF16` |

Weights stay in the type their file has, whatever type the layer computes in, so a 16-bit model keeps its size in memory.

### Generating With a Cache

`KvCache` keeps the keys and values of tokens already read, so each new token costs one step. `reserve` grows it, and is the only part that can fail:

```vertex
cache.reserve(ids.len())?
let turn = rope.at(cache.len(), ids.len())          // shared by every layer
for i in 0..layers.len() {
    x = layers[i].forward(&x, &turn, &mut cache, i)  // calls attn.forwardCached
}
```

`truncate(n)` goes back to the first `n` tokens, to reuse a shared prefix. See [examples/tiny_transformer](examples/tiny_transformer/main.vs) for a whole model.

### Features

- `loadSafetensors` *(default)*: loading from `safetensors.Checkpoint`.
- `loadGguf` *(default)*: loading from `gguf.Checkpoint`. Quantized weights aren't supported yet.

## Examples

```bash
vertex run ./examples/mlp                # load a small network and run it
vertex run ./examples/tiny_transformer   # generate with a KV cache
```

## Testing

```bash
vertex test                     # run on the default GPU
VERTEX_GPU=cpu vertex test      # run on the CPU fallback
vertex test --gpu-check         # run with the GPU race checker
python3 etc/gen_goldens.py      # regenerate the expected values (needs PyTorch)
```
