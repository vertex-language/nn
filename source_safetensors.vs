package nn

@cfg(feature = "loadSafetensors")
import "safetensors"

@cfg(feature = "loadSafetensors")
implement WeightSource for safetensors.Checkpoint {
    func names(&self) -> Vec<string> {
        var out: Vec<string> = Vec.new()
        for n in safetensors.Checkpoint.names(self) {
            out.push(String.from(n))
        }
        out
    }

    func contains(&self, name: &string) -> bool {
        self.info(name).isSome()
    }

    func get<a>(&a self, name: &string) -> (RawWeight<a>, error<Error>) {
        let (v, err) = self.tensor(name)
        if err != nil { return (nil, Error.Source(format("{err}"))) }
        let encoding = match v.dtype() {
            safetensors.DType.F32 => Encoding.F32
            safetensors.DType.F16 => Encoding.F16
            safetensors.DType.BF16 => Encoding.BF16
            d => return (nil, Error.UnsupportedEncoding { name: String.from(name), encoding: String.from(d.asStr()) })
        }
        RawWeight { encoding, shape: v.shape().toVec(), data: v.data() }
    }
}
