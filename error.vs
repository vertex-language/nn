package nn

import "tensor"
import { Debug, Display, Formatter, Error as FmtError } from "fmt"
import { Error as CoreError } from "error"
import { Result as CoreResult } from "result"

/// What can go wrong while loading a model or making room for its context.
@derive(Debug)
public enum Error {
    /// The checkpoint has no weight of this name.
    MissingWeight(string)
    /// The weight isn't the shape the layer needs.
    ShapeMismatch { name: string; expected: Vec<uint>; found: Vec<uint> }
    /// The weight is stored in a format `nn` can't compute with.
    UnsupportedEncoding { name: string; encoding: string }
    /// The device has no room for `needed` bytes, for a weight or a cache.
    OutOfMemory { name: string; needed: uint }
    /// A `KvCache` was asked to hold more tokens than its limit.
    ContextFull { needed: uint; max: uint }
    /// The checkpoint couldn't be read: `safetensors` or `gguf`'s error.
    Source(string)
    /// The device failed.
    Tensor(tensor.Error)
}

implement Display for Error {
    func fmt(&self, f: &mut Formatter) -> error<FmtError> {
        let s = match self {
            Error.MissingWeight(name) => format("no weight named {name}")
            Error.ShapeMismatch { name, expected, found } => format("weight {} has shape {:?}, and the model needs {:?}", name, found, expected)
            Error.UnsupportedEncoding { name, encoding } => format("weight {name} is stored as {encoding}, which nn can't use")
            Error.OutOfMemory { name, needed } => format("no room on the device for {name} ({needed} bytes)")
            Error.ContextFull { needed, max } => format("{needed} tokens don't fit a context of {max}")
            Error.Source(e) => format("reading the checkpoint: {e}")
            Error.Tensor(e) => format("{e}")
        }
        f.writeStr("nn: ")?
        f.writeStr(s.asStr())?
    }
}

implement CoreError for Error {}

/// `Result<T, nn.Error>`.
public type Result<T> = CoreResult<T, Error>
