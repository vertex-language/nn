// A transformer shaped like Qwen3, run one token at a time with a KV cache.
// Its weights are made up, so the tokens it picks mean nothing.
//
//     vertex run ./examples/tiny_transformer
package main

import "nn"
import "safetensors"
import "tensor"
import {
    Activation, Attention, AttentionConfig, CacheOptions, Embedding, GatedMlp, KvCache, Module, RmsNorm,
    RopeScaling, RotaryEmbedding, Rotation, WeightLoader,
} from "nn"
import { Float, RopePairing, Tensor } from "tensor"

struct Block<T: Float> {
    attnNorm: RmsNorm<T>
    attn: Attention<T>
    mlpNorm: RmsNorm<T>
    mlp: GatedMlp<T>
}

implement<T: Float> Block<T> {
    func load(w: &WeightLoader, attention: &AttentionConfig) -> (Block<T>, error<nn.Error>) {
        Block {
            attnNorm: RmsNorm.load(&w.scope("input_layernorm"), 16, 1e-6)?,
            attn: Attention.load(&w.scope("self_attn"), attention)?,
            mlpNorm: RmsNorm.load(&w.scope("post_attention_layernorm"), 16, 1e-6)?,
            mlp: GatedMlp.load(&w.scope("mlp"), 16, 24, Activation.Silu)?,
        }
    }

    func forward(&self, x: &Tensor<T>, turn: &Rotation, cache: &mut KvCache, layer: uint) -> Tensor<T> {
        let h = x + &self.attn.forwardCached(&self.attnNorm.forward(x), turn, cache, layer)
        &h + &self.mlp.forward(&self.mlpNorm.forward(&h))
    }
}

struct Model<T: Float> {
    embed: Embedding
    layers: Vec<Block<T>>
    norm: RmsNorm<T>
    rope: RotaryEmbedding
}

implement<T: Float> Model<T> {
    func load(w: &WeightLoader) -> (Model<T>, error<nn.Error>) {
        let w = w.scope("model")
        let attention = AttentionConfig.new(16, 4).withKvHeads(2).withHeadDim(6).withQkNorm(1e-6)
        var layers: Vec<Block<T>> = Vec.new()
        for i in 0..2 {
            layers.push(Block.load(&w.scope("layers").at(i), &attention)?)
        }
        Model {
            embed: Embedding.load(&w.scope("embed_tokens"), 11, 16)?,
            layers,
            norm: RmsNorm.load(&w.scope("norm"), 16, 1e-6)?,
            rope: RotaryEmbedding.new(6, 1.0e4, RopeScaling.None, RopePairing.Halves, w.device()),
        }
    }

    /// Reads `ids` after what's in the cache, and scores every next token.
    func forward(&self, ids: &[uint32], cache: &mut KvCache) -> (Tensor<T>, error<nn.Error>) {
        cache.reserve(ids.len())?
        let turn = self.rope.at(cache.len(), ids.len())
        var x: Tensor<T> = self.embed.forward(&tensor.fromSlice(ids, &[1, ids.len()]))
        for i in 0..self.layers.len() {
            x = self.layers[i].forward(&x, &turn, cache, i)
        }
        self.embed.asLinear(&self.norm.forward(&x))
    }
}

func main() {
    let ckpt = safetensors.Checkpoint.openBlocking("tests/data/tiny.safetensors").expect("run this from the nn folder")
    let dev = tensor.defaultDevice()
    let model: Model<float32> = Model.load(&WeightLoader.new(&ckpt, dev)).expect("loading the model")
    var cache = KvCache.new(&CacheOptions.new(2, 2, 6, 64), dev).expect("making the cache")

    // The prompt in one step, then one token per step.
    var step: Vec<uint32> = vec[3, 1, 4]
    for _ in 0..8 {
        let scores = model.forward(&step[..], &mut cache).expect("running the model").toVecBlocking().unwrap()
        let last = &scores[scores.len() - 11..]
        var best: uint = 0
        for i in 1..11 {
            if last[i] > last[best] {
                best = i
            }
        }
        println("after {} tokens: {}", cache.len(), best)
        step = vec[best as uint32]
    }
}
