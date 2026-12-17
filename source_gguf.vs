package nn

@cfg(feature = "loadGguf")
import "gguf"

/// Shapes come out row-major, as for safetensors. GGUF names weights
/// differently, so give the loader a `NameMap`.
@cfg(feature = "loadGguf")
implement WeightSource for gguf.Checkpoint {
    func names(&self) -> Vec<string> {
        gguf.Checkpoint.names(self).toVec()
    }

    func contains(&self, name: &string) -> bool {
        self.info(name).isSome()
    }

    func get<a>(&a self, name: &string) -> Result<RawWeight<a>> {
        let v = match self.tensor(name) {
            Ok(v) => v
            Err(e) => return Err(Error.Source(format("{e}")))
        }
        let encoding = match v.ggmlType() {
            gguf.GgmlType.F32 => Encoding.F32
            gguf.GgmlType.F16 => Encoding.F16
            gguf.GgmlType.BF16 => Encoding.BF16
            t => return Err(Error.UnsupportedEncoding { name: String.from(name), encoding: String.from(t.asStr()) })
        }
        Ok(RawWeight { encoding, shape: v.shape(), data: v.data() })
    }
}
