// Phase N1: attention, rotary positions, the KV cache, and a small transformer
// made of them, against goldens.vs.
package nn_tests

import "gpu"
import "nn"
import "safetensors"
import "tensor"
import {
    Activation, Attention, AttentionConfig, CacheOptions, Embedding, Encoding, GatedMlp, KvCache,
    Module, RmsNorm, RopeScaling, RotaryEmbedding, Rotation, WeightLoader,
} from "nn"
import { Float, Mask, RopePairing, Shape, Tensor } from "tensor"

func openTiny() -> safetensors.Checkpoint {
    safetensors.Checkpoint.openBlocking("tests/data/tiny.safetensors").unwrap()
}

func plainRope() -> RotaryEmbedding {
    RotaryEmbedding.new(6, 1.0e4, RopeScaling.None, RopePairing.Halves, tensor.defaultDevice())
}

/// 4 heads of 6 over 16 values, so heads aren't `hidden / heads` wide, and 2
/// key heads.
func config() -> AttentionConfig {
    AttentionConfig.new(16, 4).withHeadDim(6).withKvHeads(2)
}

/// The largest difference between two tensors.
func furthest(a: &Tensor<float32>, b: &Tensor<float32>) -> float32 {
    assertEq(a.shape(), b.shape())
    (a - b).abs().max(..).itemBlocking().unwrap()
}

// ---- A Qwen3-shaped model -------------------------------------------------

struct Block<T: Float> {
    attnNorm: RmsNorm<T>
    attn: Attention<T>
    mlpNorm: RmsNorm<T>
    mlp: GatedMlp<T>
}

struct Tiny<T: Float> {
    embed: Embedding
    layers: Vec<Block<T>>
    norm: RmsNorm<T>
    rope: RotaryEmbedding
}

implement<T: Float> Tiny<T> {
    func load(w: &WeightLoader, config: &AttentionConfig) -> (Tiny<T>, error<nn.Error>) {
        let w = w.scope("model")
        var layers: Vec<Block<T>> = Vec.new()
        for i in 0..2 {
            let l = w.scope("layers").at(i)
            layers.push(Block {
                attnNorm: RmsNorm.load(&l.scope("input_layernorm"), 16, 1e-6)?,
                attn: Attention.load(&l.scope("self_attn"), config)?,
                mlpNorm: RmsNorm.load(&l.scope("post_attention_layernorm"), 16, 1e-6)?,
                mlp: GatedMlp.load(&l.scope("mlp"), 16, 24, Activation.Silu)?,
            })
        }
        Tiny {
            embed: Embedding.load(&w.scope("embed_tokens"), 11, 16)?,
            layers,
            norm: RmsNorm.load(&w.scope("norm"), 16, 1e-6)?,
            rope: plainRope(),
        }
    }

    /// Logits for each of `ids`, after what's in `cache`.
    func forward(&self, ids: &[uint32], cache: Option<&mut KvCache>) -> Tensor<T> {
        var x: Tensor<T> = self.embed.forward(&tensor.fromSlice(ids, &[1, ids.len()]))
        match cache {
            None => {
                let turn = self.rope.at(0, ids.len())
                for l in &self.layers {
                    x = l.finish(&x, l.attn.forward(&l.attnNorm.forward(&x), &turn))
                }
            }
            Some(c) => {
                c.reserve(ids.len()).unwrap()
                let turn = self.rope.at(c.len(), ids.len())
                for i in 0..self.layers.len() {
                    let l = &self.layers[i]
                    x = l.finish(&x, l.attn.forwardCached(&l.attnNorm.forward(&x), &turn, c, i))
                }
            }
        }
        self.embed.asLinear(&self.norm.forward(&x))
    }
}

implement<T: Float> Block<T> {
    func finish(&self, x: &Tensor<T>, attended: Tensor<T>) -> Tensor<T> {
        let h = x + &attended
        &h + &self.mlp.forward(&self.mlpNorm.forward(&h))
    }
}

const tokens: [uint32; 7] = [3, 1, 4, 1, 5, 9, 2]

func tiny(config: &AttentionConfig) -> Tiny<float32> {
    let ckpt = openTiny()
    Tiny.load(&WeightLoader.new(&ckpt, tensor.defaultDevice()), config).unwrap()
}

/// Runs `tokens` in steps of these sizes through `cache`, and gives the logits
/// of the last token of each step.
func stepped(model: &Tiny<float32>, cache: &mut KvCache, steps: &[uint]) -> Vec<(uint, Vec<float32>)> {
    var out: Vec<(uint, Vec<float32>)> = Vec.new()
    for &n in steps {
        let at = cache.len()
        let y = model.forward(&tokens[at..at + n], Some(&mut *cache)).toVecBlocking().unwrap()
        assertEq(y.len(), n * 11)
        for i in 0..n {
            out.push((at + i, y[i * 11..(i + 1) * 11].toVec()))
        }
    }
    out
}

/// How far float32 logits may differ when the same text goes through in other
/// pieces. They reach 8.8 here, and on Metal kernels of other shapes round
/// differently by up to 2.7e-5.
const roundingTol: float32 = 5e-5

func checkSteps(got: &[(uint, Vec<float32>)], want: &[float32], tol: float32) {
    for (at, row) in got {
        for i in 0..11 {
            let err = (row[i] - want[*at * 11 + i]).abs()
            assert(err <= tol, "token {}, logit {}: off by {:e}", *at, i, err)
        }
    }
}

// ---- Against PyTorch --------------------------------------------------------

@test
func transformerMatchesPyTorch() {
    let ckpt = openTiny()
    let load = WeightLoader.new(&ckpt, tensor.defaultDevice())
    let model: Tiny<float32> = Tiny.load(&load, &config().withQkNorm(1e-6)).unwrap()
    assertEq(load.unused().len(), 0)
    let y = model.forward(&tokens, None)
    assertEq(y.shape(), &Shape.new(&[1, 7, 11]))
    // PyTorch's own float32 run is 7e-6 from its float64 one here.
    assertClose(&y, &transformerGolden, 1e-5)
}

@test
func attentionStylesMatchPyTorch() {
    let ckpt = openTiny()
    let dev = tensor.defaultDevice()
    let load = WeightLoader.new(&ckpt, dev).scope("model.layers.0.self_attn")
    let x = constant<float32>(&attentionInput, &[2, 7, 16])
    let run = func(c: AttentionConfig, turn: Rotation) -> Tensor<float32> {
        Attention<float32>.load(&load, &c).unwrap().forward(&x, &turn)
    }
    let rope = plainRope()
    assertClose(&run(config().withQkNorm(1e-6), rope.at(0, 7)), &attentionQwenGolden, 1e-6)

    let gemma = config().withMask(Mask.SlidingWindow(3)).withScale(0.5).withLogitCap(2.0)
    assertClose(&run(gemma, rope.at(0, 7)), &attentionGemmaGolden, 1e-6)

    let scaling = RopeScaling.Llama3 { factor: 8.0, lowFreqFactor: 1.0, highFreqFactor: 4.0, originalContext: 64 }
    let llama = RotaryEmbedding.new(6, 100.0, scaling, RopePairing.Halves, dev)
    assertClose(&run(config(), llama.at(40, 7)), &attentionLlamaGolden, 1e-6)

    let interleaved = RotaryEmbedding.new(6, 1.0e4, RopeScaling.None, RopePairing.Interleaved, dev)
    assertClose(&run(config(), interleaved.at(5, 7)), &attentionInterleavedGolden, 1e-6)
}

// ---- The cache ----------------------------------------------------------------

@test
func cachedEqualsUncached() {
    // Plain causal, and a window that the text outgrows.
    for c in [config().withQkNorm(1e-6), config().withMask(Mask.SlidingWindow(3))] {
        let model = tiny(&c)
        let want = model.forward(&tokens, None).toVecBlocking().unwrap()
        for (encoding, tol) in [(Encoding.F32, roundingTol), (Encoding.F16, 2e-2)] {
            // Room for 2 tokens at first, so every run grows the cache.
            let opts = CacheOptions.new(2, 2, 6, 16).withInitialLen(2).withEncoding(encoding)
            for steps in [vec[7 as uint], vec[1, 1, 1, 1, 1, 1, 1], vec[3, 1, 3], vec[1, 6]] {
                var cache = KvCache.new(&opts, tensor.defaultDevice()).unwrap()
                checkSteps(&stepped(&model, &mut cache, &steps[..])[..], &want[..], tol)
                assertEq(cache.len(), 7)
            }
        }
    }
}

@test
func truncateThenContinue() {
    let model = tiny(&config().withQkNorm(1e-6))
    let want = model.forward(&tokens, None).toVecBlocking().unwrap()
    let opts = CacheOptions.new(2, 2, 6, 16).withEncoding(Encoding.F32)
    var cache = KvCache.new(&opts, tensor.defaultDevice()).unwrap()
    // Other text after the first three tokens must leave no trace.
    let _ = model.forward(&[3, 1, 4, 10, 10, 10, 10, 10], Some(&mut cache))
    cache.truncate(3)
    assertEq(cache.len(), 3)
    checkSteps(&stepped(&model, &mut cache, &[1, 3])[..], &want[..], roundingTol)
    cache.truncate(100)
    assertEq(cache.len(), 7)
    cache.clear()
    assert(cache.isEmpty())
    checkSteps(&stepped(&model, &mut cache, &[7])[..], &want[..], roundingTol)
}

@test
func cacheGrowsToItsLimit() {
    let opts = CacheOptions.new(3, 2, 4, 10).withInitialLen(4).withBatch(2)
    var cache = KvCache.new(&opts, tensor.defaultDevice()).unwrap()
    assertEq((cache.len(), cache.capacity()), (0, 4))
    // 3 layers, keys and values, batch 2, 4 tokens, 2 heads of 4, 2 bytes.
    assertEq(cache.nbytes(), 3 * 2 * 2 * 4 * 2 * 4 * 2)
    cache.reserve(4).unwrap()
    assertEq(cache.capacity(), 4)
    cache.reserve(5).unwrap()
    assertEq(cache.capacity(), 8)
    cache.reserve(9).unwrap()
    assertEq(cache.capacity(), 10)
    match cache.reserve(11) {
        Err(nn.Error.ContextFull { needed, max }) => assertEq((needed, max), (11, 10))
        _ => panic("expected ContextFull")
    }
    assertEq(cache.capacity(), 10)
}

@test
func tooLargeACacheIsAnError() {
    // Addressable, but more than any device has. The CPU fallback would end
    // the program instead.
    if tensor.defaultDevice().backend() != gpu.Backend.Cpu {
        let opts = CacheOptions.new(1, 8, 128, 1 << 36).withInitialLen(1 << 36)
        match KvCache.new(&opts, tensor.defaultDevice()) {
            Err(nn.Error.OutOfMemory { name, needed }) => {
                assertEq(name, "the KV cache")
                assertEq(needed, (1 << 36) * 8 * 128 * 2)
            }
            _ => panic("expected OutOfMemory")
        }
    }
}

// ---- Positions and embeddings ---------------------------------------------------

@test
func onlyRelativePositionMatters() {
    // Rotary attention scores depend on how far apart two tokens are, so moving
    // the whole text to a distant position changes nothing.
    let ckpt = openTiny()
    let load = WeightLoader.new(&ckpt, tensor.defaultDevice()).scope("model.layers.0.self_attn")
    let attn: Attention<float32> = Attention.load(&load, &config()).unwrap()
    let x = constant<float32>(&attentionInput, &[2, 7, 16])
    let rope = plainRope()
    let near = attn.forward(&x, &rope.at(0, 7))
    assert(furthest(&near, &attn.forward(&x, &rope.at(100000, 7))) < 1e-6)
    // But the order does matter.
    let flat = RotaryEmbedding.new(6, 1.0e4, RopeScaling.Linear(1.0e12), RopePairing.Halves, tensor.defaultDevice())
    assert(furthest(&near, &attn.forward(&x, &flat.at(0, 7))) > 1e-3)
}

@test
func embeddings() {
    let ckpt = openTiny()
    let load = WeightLoader.new(&ckpt, tensor.defaultDevice()).scope("model.embed_tokens")
    let e = Embedding.load(&load, 11, 16).unwrap()
    assertEq(e.weight().encoding(), Encoding.BF16)
    let all = e.weight().cast<float32>().toVecBlocking().unwrap()
    let y: Tensor<float32> = e.forward(&tensor.fromSlice(&[10u32, 0], &[2, 1]))
    assertEq(y.shape(), &Shape.new(&[2, 1, 16]))
    let y = y.toVecBlocking().unwrap()
    assertEq(&y[..16], &all[160..])
    assertEq(&y[16..], &all[..16])
}
