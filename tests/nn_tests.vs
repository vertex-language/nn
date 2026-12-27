// Phase N0: loading, linear layers, norms and activations, against
// goldens.vs (see etc/gen_goldens.py). They run on the default device:
//
//     vertex test                    # the GPU
//     VERTEX_GPU=cpu vertex test     # the CPU fallback
package nn_tests

import "env"
import "fs"
import "gguf"
import "nn"
import "process"
import "safetensors"
import "tensor"
import { Encoding, LayerNorm, Linear, Module, NameMap, RmsNorm, Weight, WeightLoader, WeightSource } from "nn"
import { Float, Shape, Tensor } from "tensor"

const modelPath: &string = "tests/data/mlp.safetensors"

func open() -> safetensors.Checkpoint {
    safetensors.Checkpoint.openBlocking(modelPath).unwrap()
}

/// Every element within `tol` of `want`, absolute plus relative.
func assertClose<T: Float>(got: &Tensor<T>, want: &[float64], tol: float64) {
    let got = got.toVecBlocking().unwrap()
    assertEq(got.len(), want.len())
    for i in 0..got.len() {
        let g = got[i].toFloat64()
        let err = (g - want[i]).abs()
        // Not `err > ...`, which a NaN would pass.
        if !(err <= tol * (1.0 + want[i].abs())) {
            panic("element {}: got {}, want {} (off by {:e})", i, g, want[i], err)
        }
    }
}

func constant<T: Float>(v: &[float64], shape: &[uint]) -> Tensor<T> {
    var out: Vec<T> = Vec.new()
    for &x in v {
        out.push(T.fromFloat64(x))
    }
    tensor.fromSlice(&out[..], shape)
}

// ---- The model ------------------------------------------------------------

struct Mlp<T: Float> {
    norm1: LayerNorm<T>
    up: Linear<T>
    norm2: RmsNorm<T>
    down: Linear<T>
}

implement<T: Float> Mlp<T> {
    func load(w: &WeightLoader) -> (Mlp<T>, error<nn.Error>) {
        let layers = w.scope("layers")
        Mlp {
            norm1: LayerNorm.load(&w.scope("norm1"), 8, 1e-5)?,
            up: Linear.load(&layers.at(0), 8, 16)?,
            norm2: RmsNorm.load(&w.scope("norm2"), 16, 1e-5)?,
            down: Linear.load(&layers.at(1), 16, 3)?,
        }
    }
}

implement<T: Float> Module<T> for Mlp<T> {
    func forward(&self, x: &Tensor<T>) -> Tensor<T> {
        let h = nn.gelu(&self.up.forward(&self.norm1.forward(x)))
        self.down.forward(&self.norm2.forward(&h))
    }
}

func checkMlp<T: Float>(tol: float64) {
    let ckpt = open()
    let load = WeightLoader.new(&ckpt, tensor.defaultDevice())
    let model: Mlp<T> = Mlp.load(&load).unwrap()
    let y = model.forward(&constant<T>(&inputValues, &[4, 8]))
    assertEq(y.shape(), &Shape.new(&[4, 3]))
    assertClose(&y, &mlpGolden, tol)
}

@test
func mlpFromSafetensors() {
    checkMlp<float32>(2e-6)
}

@test
func mlpInHalfPrecision() {
    checkMlp<float16>(5e-3)
    checkMlp<bfloat16>(5e-2)
}

@test
func mlpFromGguf() {
    // The same bytes under llama.cpp-style names must give the same bits.
    let ckpt = open()
    let pairs = [
        ("norm1.weight", "in_norm.weight"), ("norm1.bias", "in_norm.bias"),
        ("layers.0.weight", "blk.0.ffn.weight"), ("layers.0.bias", "blk.0.ffn.bias"),
        ("norm2.weight", "out_norm.weight"), ("layers.1.weight", "blk.1.ffn.weight"),
    ]
    var out = gguf.WriterBuilder.new()
    for (from, to) in &pairs {
        let raw = WeightSource.get(&ckpt, *from).unwrap()
        let ty = match raw.encoding {
            Encoding.F32 => gguf.GgmlType.F32
            Encoding.F16 => gguf.GgmlType.F16
            Encoding.BF16 => gguf.GgmlType.BF16
        }
        out.addTensor(*to, &gguf.TensorView.fromRowMajor(ty, &raw.shape[..], raw.data).unwrap()).unwrap()
    }
    let path = env.tempDir().join(format("vertex-nn-{}.gguf", process.id()).asStr())
    let path = path.asStr()
    out.writeToFileBlocking(path).unwrap()
    let other = gguf.Checkpoint.openBlocking(path).unwrap()

    let dev = tensor.defaultDevice()
    let names = NameMap.new(&[("norm1", "in_norm"), ("norm2", "out_norm"), ("layers.{}", "blk.{}.ffn")])
    let load = WeightLoader.new(&other, dev).withNames(names)
    let b: Mlp<float32> = Mlp.load(&load).unwrap()
    assertEq(load.unused().len(), 0)
    let a: Mlp<float32> = Mlp.load(&WeightLoader.new(&ckpt, dev)).unwrap()
    let x = constant<float32>(&inputValues, &[4, 8])
    assertEq(a.forward(&x).toVecBlocking().unwrap(), b.forward(&x).toVecBlocking().unwrap())

    // An error gives both names.
    match load.at(7).weight("weight", &[1]) {
        Err(nn.Error.MissingWeight(n)) => assertEq(n, "7.weight")
        _ => panic("expected MissingWeight")
    }
    match load.scope("layers").at(7).weight("weight", &[1]) {
        Err(nn.Error.MissingWeight(n)) => assertEq(n, "layers.7.weight (blk.7.ffn.weight in the file)")
        _ => panic("expected MissingWeight")
    }
    fs.removeFileBlocking(path).unwrap()
}

// ---- Layers -----------------------------------------------------------------

@test
func layersMatchGoldens() {
    let ckpt = open()
    let load = WeightLoader.new(&ckpt, tensor.defaultDevice())
    let x = constant<float32>(&inputValues, &[4, 8])
    let norm = load.scope("norm1")
    assertClose(&LayerNorm<float32>.load(&norm, 8, 1e-5).unwrap().forward(&x), &layerNormGolden, 1e-6)
    assertClose(&RmsNorm<float32>.load(&norm, 8, 1e-5).unwrap().forward(&x), &rmsNormGolden, 1e-6)
    let up = Linear<float32>.load(&load.scope("layers.0"), 8, 16).unwrap()
    assert(up.bias().isSome())
    assertEq(up.weight().encoding(), Encoding.F16)
    assertEq(up.weight().nbytes(), 256)
    assertClose(&up.forward(&x), &linearGolden, 1e-6)
    assert(Linear<float32>.load(&load.scope("layers.1"), 16, 3).unwrap().bias().isNone())
}

@test
func activationsMatchGoldens() {
    let x = constant<float32>(&activationPoints, &[activationPoints.len()])
    assertClose(&nn.relu(&x), &reluGolden, 1e-6)
    assertClose(&nn.silu(&x), &siluGolden, 1e-6)
    assertClose(&nn.gelu(&x), &geluGolden, 1e-6)
    assertClose(&nn.geluTanh(&x), &geluTanhGolden, 1e-6)
    var gated: Vec<float64> = Vec.new()
    for &v in &siluGolden { gated.push(v * -1.5) }
    let up = tensor.full(&[1], -1.5f32)
    assertClose(&nn.swiglu(&x, &up), &gated[..], 1e-6)
    gated.clear()
    for &v in &geluTanhGolden { gated.push(v * -1.5) }
    assertClose(&nn.geglu(&x, &up), &gated[..], 1e-6)
    let h = constant<float16>(&activationPoints, &[activationPoints.len()])
    assertClose(&nn.gelu(&h), &geluGolden, 1e-3)
}

@test
func normsDontOverflowInFloat16() {
    // 1000² is past float16's largest value, 65504.
    let x = tensor.fromSlice(&[1000.0f16, -1000.0, 1000.0, -1000.0], &[1, 4])
    let one = tensor.ones<float32>(&[4])
    let want = [1.0, -1.0, 1.0, -1.0]
    assertClose(&RmsNorm<float16>.new(one.clone(), 1e-6).forward(&x), &want, 1e-3)
    assertClose(&LayerNorm<float16>.new(one, None, 1e-6).forward(&x), &want, 1e-3)
}

// ---- Loading ------------------------------------------------------------------

@test
func loaderErrorsAndUnused() {
    let ckpt = open()
    let load = WeightLoader.new(&ckpt, tensor.defaultDevice())
    assert(load.has("norm1.weight") && !load.has("norm1.scale"))
    assertEq(load.unused().len(), 7)                      // `has` isn't a read
    match load.scope("layers").at(5).weight("weight", &[1]) {
        Err(nn.Error.MissingWeight(n)) => assertEq(n, "layers.5.weight")
        _ => panic("expected MissingWeight")
    }
    // [8, 16] holds as many values as [16, 8], so only the shape can tell.
    match Linear<float32>.load(&load.scope("layers.0"), 16, 8) {
        Err(nn.Error.ShapeMismatch { name, expected, found }) => {
            assertEq(name, "layers.0.weight")
            assertEq(expected, vec[8 as uint, 16])
            assertEq(found, vec[16 as uint, 8])
        }
        _ => panic("expected ShapeMismatch")
    }
    let _ = Mlp<float32>.load(&load).unwrap()
    assertEq(load.unused(), vec[String.from("pad")])
}

@test
func weightRowsTakesPartOfAWeight() {
    let ckpt = open()
    let load = WeightLoader.new(&ckpt, tensor.defaultDevice()).scope("layers.1")
    let all = load.weight("weight", &[3, 16]).unwrap()
    assertEq(all.encoding(), Encoding.BF16)
    let rows = load.weightRows("weight", 1..3, &[3, 16]).unwrap()
    assertEq(rows.shape(), &Shape.new(&[2, 16]))
    let (a, b) = (all.cast<float32>().toVecBlocking().unwrap(), rows.cast<float32>().toVecBlocking().unwrap())
    assertEq(&a[16..], &b[..])
    assertEq(load.weightRows("weight", 2..2, &[3, 16]).unwrap().nbytes(), 0)
}

@test
func unsupportedTypesAreErrors() {
    let path = env.tempDir().join(format("vertex-nn-{}.safetensors", process.id()).asStr())
    let path = path.asStr()
    let ints = safetensors.TensorView.new(safetensors.DType.I32, &[2], &[0, 0, 0, 0, 0, 0, 0, 0]).unwrap()
    safetensors.serializeToFileBlocking(path, &[("ids", &ints)], None).unwrap()
    let ckpt = safetensors.Checkpoint.openBlocking(path).unwrap()
    match WeightLoader.new(&ckpt, tensor.defaultDevice()).weight("ids", &[2]) {
        Err(nn.Error.UnsupportedEncoding { name, encoding }) => {
            assertEq(name, "ids")
            assertEq(encoding, "I32")
        }
        _ => panic("expected UnsupportedEncoding")
    }
    fs.removeFileBlocking(path).unwrap()
}

@test
func nameRules() {
    let m = NameMap.new(&[
        ("model", "m"),
        ("model.layers.{}.mlp.up_proj", "blk.{}.ffn_up"),
        ("model.layers.{}.experts.{}", "blk.{}.exp.{}"),
        ("model.norm", "output_norm"),
    ])
    assertEq(m.apply("model.layers.31.mlp.up_proj.weight"), "blk.31.ffn_up.weight")
    assertEq(m.apply("model.layers.2.experts.5.weight"), "blk.2.exp.5.weight")
    assertEq(m.apply("model.norm.weight"), "output_norm.weight")     // the longest rule
    assertEq(m.apply("model.norms.weight"), "m.norms.weight")        // whole parts only
    assertEq(m.apply("lm_head.weight"), "lm_head.weight")
}
