name = "nn"
version = "0.1.0"
vertex = "0.2"

deps {
    tensor = "*"
    safetensors { optional = true }
    gguf { optional = true }
}

defaultFeatures { "loadSafetensors"; "loadGguf" }

features {
    loadSafetensors { "safetensors" }
    loadGguf { "gguf" }
}
