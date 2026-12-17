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

    func get<a>(&a self, name: &string) -> Result<RawWeight<a>> {
        let v = match self.tensor(name) {
            Ok(v) => v
            Err(e) => return Err(Error.Source(format("{e}")))
        }
        let encoding = match v.dtype() {
            safetensors.DType.F32 => Encoding.F32
            safetensors.DType.F16 => Encoding.F16
            safetensors.DType.BF16 => Encoding.BF16
            d => return Err(Error.UnsupportedEncoding { name: String.from(name), encoding: String.from(d.asStr()) })
        }
        Ok(RawWeight { encoding, shape: v.shape().toVec(), data: v.data() })
    }
}
