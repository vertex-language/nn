package nn

import "gpu"
import "slice"
import "tensor"
import { HashSet } from "collections"
import { sizeOf } from "mem"
import { Range } from "ops"
import { Arc, Mutex } from "sync"
import { Element, Float, Tensor } from "tensor"

/// Where weights come from. `nn` implements it for `safetensors.Checkpoint`
/// and `gguf.Checkpoint`.
public trait WeightSource {
    /// Every weight in the source, in any order.
    func names(&self) -> Vec<string>
    func contains(&self, name: &string) -> bool
    func get<a>(&a self, name: &string) -> (RawWeight<a>, error<Error>)
}

/// Loads weights by name from a `WeightSource` onto a device.
///
/// It's a cursor: `scope` and `at` give a loader for part of the model, and a
/// layer asks its own loader for plain names such as `weight`.
///
/// ```vertex
/// let load = WeightLoader.new(&ckpt, &device)
/// let layer = load.scope("model.layers").at(0)
/// let norm = RmsNorm<float32>.load(&layer.scope("input_layernorm"), 4096, 1e-6)?
/// ```
public struct WeightLoader<a> {
    source: &a dyn WeightSource
    device: &a gpu.Device
    prefix: string
    names: Option<Arc<NameMap>>
    /// The source's names read so far, shared by every loader from one `new`.
    used: Arc<Mutex<HashSet<string>>>
}

implement<a> WeightLoader<a> {
    public func new(source: &a dyn WeightSource, device: &a gpu.Device) -> WeightLoader<a> {
        WeightLoader { source, device, prefix: String.new(), names: None, used: Arc.new(Mutex.new(HashSet.new())) }
    }

    /// Looks names up through `map`, for files that name weights differently.
    public func withNames(var self, map: NameMap) -> WeightLoader<a> {
        self.names = Some(Arc.new(map))
        self
    }

    public func device(&self) -> &a gpu.Device {
        self.device
    }

    /// A loader for the part of the model called `name`, which can have
    /// several dotted parts.
    public func scope(&self, name: &string) -> WeightLoader<a> {
        WeightLoader {
            source: self.source,
            device: self.device,
            prefix: self.fullName(name),
            names: self.names.clone(),
            used: self.used.clone(),
        }
    }

    /// A loader for entry `i` of a list, such as a layer.
    public func at(&self, i: uint) -> WeightLoader<a> {
        self.scope(format("{i}").asStr())
    }

    /// True if the source has this weight: for optional ones, such as biases.
    public func has(&self, name: &string) -> bool {
        self.source.contains(self.sourceName(self.fullName(name).asStr()).asStr())
    }

    /// A weight of exactly `shape`, in the type its file has.
    public func weight(&self, name: &string, shape: &[uint]) -> (Weight, error<Error>) {
        let (label, raw) = self.raw(name)?
        checkShape(&label, &raw, shape)?
        self.upload(&label, &raw, raw.data, shape)?
    }

    /// A weight of exactly `shape`, converted to `T`: for small weights that
    /// aren't worth keeping in the file's type, such as norms and biases.
    public func dense<T: Float>(&self, name: &string, shape: &[uint]) -> (Tensor<T>, error<Error>) {
        self.weight(name, shape)?.cast<T>()
    }

    /// Entries `rows` along the first axis of a weight of exactly `shape`: one
    /// piece of several that a file stores as one, such as Q, K and V. Only
    /// those rows go to the device.
    public func weightRows(&self, name: &string, rows: Range<uint>, shape: &[uint]) -> (Weight, error<Error>) {
        let (label, raw) = self.raw(name)?
        checkShape(&label, &raw, shape)?
        if shape.isEmpty() || rows.start > rows.end || rows.end > shape[0] {
            panic("nn: rows {}..{} aren't in shape {:?} of {}", rows.start, rows.end, shape, label)
        }
        var part = shape.toVec()
        part[0] = rows.end - rows.start
        let rowBytes = if shape[0] == 0 { 0 } else { raw.data.len() / shape[0] }
        self.upload(&label, &raw, &raw.data[rows.start * rowBytes..rows.end * rowBytes], &part[..])?
    }

    /// The source's names nothing has asked for, sorted. Anything left once a
    /// model has loaded usually means the model is the wrong architecture.
    public func unused(&self) -> Vec<string> {
        let used = self.used.lock()
        var out: Vec<string> = Vec.new()
        for n in self.source.names() {
            if !used.contains(&n) {
                out.push(n)
            }
        }
        out.sort()
        out
    }

    func fullName(&self, name: &string) -> string {
        if self.prefix.isEmpty() { String.from(name) } else { format("{}.{}", self.prefix, name) }
    }

    func sourceName(&self, full: &string) -> string {
        match &self.names {
            Some(m) => m.apply(full)
            None => String.from(full)
        }
    }

    /// The weight's bytes, and its name for error messages: the model's name,
    /// and the file's when that's different.
    func raw(&self, name: &string) -> (string, RawWeight<a>, error<Error>) {
        let full = self.fullName(name)
        let inSource = self.sourceName(full.asStr())
        let label = if inSource == full { full } else { format("{full} ({inSource} in the file)") }
        if !self.source.contains(inSource.asStr()) {
            return (nil, nil, Error.MissingWeight(label))
        }
        let raw = self.source.get(inSource.asStr())?
        self.used.lock().insert(inSource)
        (label, raw)
    }

    func upload(&self, label: &string, raw: &RawWeight, data: &[uint8], shape: &[uint]) -> (Weight, error<Error>) {
        match raw.encoding {
            Encoding.F32 => Weight.F32(uploadAs<float32>(self.device, label, data, shape)?)
            Encoding.F16 => Weight.F16(uploadAs<float16>(self.device, label, data, shape)?)
            Encoding.BF16 => Weight.BF16(uploadAs<bfloat16>(self.device, label, data, shape)?)
        }
    }
}

func checkShape(label: &string, raw: &RawWeight, shape: &[uint]) -> error<Error> {
    if &raw.shape[..] != shape {
        return Error.ShapeMismatch { name: String.from(label), expected: shape.toVec(), found: raw.shape.clone() }
    }
}

/// `data`, little-endian elements of `S`, as a tensor. Straight from the file
/// when the bytes are aligned for `S`, and through one copy when they aren't.
func uploadAs<S: Element>(dev: &gpu.Device, label: &string, data: &[uint8], shape: &[uint]) -> (Tensor<S>, error<Error>) {
    let size = sizeOf<S.Storage>()
    if data.len() % size != 0 {
        return (nil, Error.Source(format("weight {label} has {} bytes, which isn't a whole number of {}", data.len(), S.DTYPE)))
    }
    let n = data.len() / size
    let (uploaded, err) = if n == 0 {
        tensor.on(dev).tryUpload<S>(&[], shape)
    } else if (data.asPtr() as uint) % size == 0 {
        // Aligned, in bounds, and any bytes are a valid number.
        tensor.on(dev).tryUpload<S>(unsafe { slice.fromRawParts(data.asPtr() as *const S.Storage, n) }, shape)
    } else {
        var host: Vec<S.Storage> = Vec.withCapacity(n)
        for i in 0..n {
            host.push(unsafe { (data.asPtr().add(i * size) as *const S.Storage).readUnaligned() })
        }
        tensor.on(dev).tryUpload<S>(&host[..], shape)
    }
    if err != nil {
        return (nil, allocError(err, label, data.len()))
    }
    uploaded
}

/// A failed allocation of `needed` bytes for `name`, as an `Error`.
func allocError(e: tensor.Error, name: &string, needed: uint) -> Error {
    match e {
        tensor.Error.Device(gpu.Error.OutOfMemory) => Error.OutOfMemory { name: String.from(name), needed }
        e => Error.Tensor(e)
    }
}
