#!/usr/bin/env python3
"""Writes tests/goldens.vs, and the checkpoints in tests/data.

    python3 etc/gen_goldens.py          # needs PyTorch 2.4 or later

Expected values are computed in float64 from the weights as rounded to the
type they're stored in. Weights come from formulas, not a random generator, so
every run writes the same files.
"""
import json
import math
import os
import struct

import torch
from torch import nn
from torch.nn import functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}


def wave(shape, a, b, scale, shift=0.0):
    n = math.prod(shape)
    v = torch.tensor([shift + scale * math.sin(a * i + b) for i in range(n)], dtype=torch.float64)
    return v.reshape(shape)

def store(weights):
    """{name: (dtype, values)} with the values rounded to their type."""
    return {k: (d, v.float().to(TYPES[d])) for k, (d, v) in weights.items()}

def write_safetensors(name, weights):
    header, data = {}, b""
    for k, (d, v) in weights.items():
        b = v.reshape(-1).view(torch.uint8).numpy().tobytes() if HAS_NUMPY else bytes(v.reshape(-1).view(torch.uint8).tolist())
        header[k] = {"dtype": d, "shape": list(v.shape), "data_offsets": [len(data), len(data) + len(b)]}
        data += b
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(os.path.join(ROOT, "tests", "data", name), "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + data)

try:
    import numpy  # noqa: F401
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


# ---- A small network: norm, up, gelu, norm, down -------------------------

BATCH, DIM, HIDDEN, OUT, EPS = 4, 8, 16, 3, 1e-5

# In file order. `pad` has three float16s, so what follows it is misaligned.
MLP = store({
    "pad": ("F16", torch.tensor([1.0, 2.0, 3.0])),
    "norm1.weight": ("F32", wave([DIM], 0.7, 0.2, 0.3, 1.0)),
    "norm1.bias": ("F32", wave([DIM], 0.9, 0.5, 0.1)),
    "layers.0.weight": ("F16", wave([HIDDEN, DIM], 0.37, 0.1, 0.6)),
    "layers.0.bias": ("F32", wave([HIDDEN], 1.1, 0.3, 0.2)),
    "norm2.weight": ("BF16", wave([HIDDEN], 0.5, 0.9, 0.4, 1.0)),
    "layers.1.weight": ("BF16", wave([OUT, HIDDEN], 0.23, 1.0, 0.5)),
})
# Both tails, the middle, and where a float16's square overflows.
POINTS = [-1000.0, -50.0, -10.0, -5.0, -3.0, -1.0, -0.5, 0.0, 0.25, 1.0, 2.0, 4.0, 12.0, 300.0]

def mlp_goldens():
    def filled(layer, name):
        layer = layer.double()
        layer.weight.copy_(MLP[name + ".weight"][1])
        if getattr(layer, "bias", None) is not None:
            layer.bias.copy_(MLP[name + ".bias"][1])
        return layer

    x = wave([BATCH, DIM], 0.41, 0.6, 2.0).float().double()
    p = torch.tensor(POINTS, dtype=torch.float64)
    norm1 = filled(nn.LayerNorm(DIM, eps=EPS), "norm1")
    rms1 = filled(nn.RMSNorm(DIM, eps=EPS), "norm1")
    up = filled(nn.Linear(DIM, HIDDEN), "layers.0")
    norm2 = filled(nn.RMSNorm(HIDDEN, eps=EPS), "norm2")
    down = filled(nn.Linear(HIDDEN, OUT, bias=False), "layers.1")
    return {
        "layerNormGolden": norm1(x),
        "linearGolden": up(x),
        "rmsNormGolden": rms1(x),
        "reluGolden": F.relu(p),
        "siluGolden": F.silu(p),
        "geluGolden": F.gelu(p),
        "geluTanhGolden": F.gelu(p, approximate="tanh"),
        "mlpGolden": down(norm2(F.gelu(up(norm1(x))))),
        "inputValues": x,
        "activationPoints": p,
    }


# ---- A small transformer, with Hugging Face's names ----------------------

VOCAB, WIDE, HEADS, KV, HEAD, MID, LAYERS, SEQ = 11, 16, 4, 2, 6, 24, 2, 7
TOKENS = [3, 1, 4, 1, 5, 9, 2]

def tiny_weights():
    out = {"model.embed_tokens.weight": ("BF16", wave([VOCAB, WIDE], 0.91, 0.3, 0.8))}
    for i in range(LAYERS):
        p, s = f"model.layers.{i}.", 0.05 * i
        out.update({
            p + "input_layernorm.weight": ("F32", wave([WIDE], 0.7, 0.2 + s, 0.3, 1.0)),
            p + "self_attn.q_proj.weight": ("BF16", wave([HEADS * HEAD, WIDE], 0.37 + s, 0.1, 0.5)),
            p + "self_attn.k_proj.weight": ("BF16", wave([KV * HEAD, WIDE], 0.53 + s, 0.4, 0.5)),
            p + "self_attn.v_proj.weight": ("F16", wave([KV * HEAD, WIDE], 0.29 + s, 0.8, 0.5)),
            p + "self_attn.o_proj.weight": ("F32", wave([WIDE, HEADS * HEAD], 0.43 + s, 1.2, 0.4)),
            p + "self_attn.q_norm.weight": ("F32", wave([HEAD], 1.3, 0.1 + s, 0.3, 1.2)),
            p + "self_attn.k_norm.weight": ("F32", wave([HEAD], 1.7, 0.6 + s, 0.3, 1.2)),
            p + "post_attention_layernorm.weight": ("F32", wave([WIDE], 0.9, 0.7 + s, 0.3, 1.0)),
            p + "mlp.gate_proj.weight": ("BF16", wave([MID, WIDE], 0.31 + s, 0.5, 0.5)),
            p + "mlp.up_proj.weight": ("BF16", wave([MID, WIDE], 0.47 + s, 0.9, 0.5)),
            p + "mlp.down_proj.weight": ("BF16", wave([WIDE, MID], 0.59 + s, 0.2, 0.3)),
        })
    out["model.norm.weight"] = ("F32", wave([WIDE], 1.1, 0.4, 0.3, 1.0))
    return store(out)

TINY = tiny_weights()

def w(name):
    return TINY[name][1].double()

def frequencies(base, llama3=None):
    f = 1.0 / base ** (torch.arange(0, HEAD, 2, dtype=torch.float64) / HEAD)
    if llama3:
        # As `_compute_llama3_parameters` in Hugging Face's transformers.
        factor, low, high, context = llama3
        wavelen = 2 * math.pi / f
        smooth = (context / wavelen - low) / (high - low)
        blend = (1 - smooth) * f / factor + smooth * f
        f = torch.where(wavelen > context / low, f / factor, torch.where(wavelen < context / high, f, blend))
    return f

def rotate(x, f, start, interleaved=False):
    """x: [batch, heads, seq, head]. Each pair is one complex number, turned."""
    angle = torch.outer(torch.arange(start, start + x.shape[2], dtype=torch.float64), f)
    turn = torch.polar(torch.ones_like(angle), angle)
    if interleaved:
        z = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2).contiguous()) * turn
        return torch.view_as_real(z).reshape(x.shape)
    a, b = x.chunk(2, -1)
    z = torch.complex(a, b) * turn
    return torch.cat([z.real, z.imag], -1)

def attention(x, p, f, start=0, qk_norm=None, window=None, scale=None, cap=None, interleaved=False):
    b, n, _ = x.shape
    split = lambda t, heads: t.reshape(b, n, heads, HEAD).transpose(1, 2)
    q = split(F.linear(x, w(p + "q_proj.weight")), HEADS)
    k = split(F.linear(x, w(p + "k_proj.weight")), KV)
    v = split(F.linear(x, w(p + "v_proj.weight")), KV)
    if qk_norm:
        q = F.rms_norm(q, (HEAD,), w(p + "q_norm.weight"), qk_norm)
        k = F.rms_norm(k, (HEAD,), w(p + "k_norm.weight"), qk_norm)
    q, k = rotate(q, f, start, interleaved), rotate(k, f, start, interleaved)
    k, v = (t.repeat_interleave(HEADS // KV, 1) for t in (k, v))
    mask = torch.ones(n, n, dtype=torch.bool).tril()
    if window:
        mask = mask.triu(1 - window)
    if cap:
        s = q @ k.transpose(-1, -2) * scale
        s = (cap * torch.tanh(s / cap)).masked_fill(~mask, -math.inf)
        y = s.softmax(-1) @ v
    else:
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
    return F.linear(y.transpose(1, 2).reshape(b, n, HEADS * HEAD), w(p + "o_proj.weight"))

def transformer(ids):
    x, f = F.embedding(ids, w("model.embed_tokens.weight")), frequencies(1e4)
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        h = F.rms_norm(x, (WIDE,), w(p + "input_layernorm.weight"), 1e-6)
        x = x + attention(h, p + "self_attn.", f, qk_norm=1e-6)
        h = F.rms_norm(x, (WIDE,), w(p + "post_attention_layernorm.weight"), 1e-6)
        gate, up = F.linear(h, w(p + "mlp.gate_proj.weight")), F.linear(h, w(p + "mlp.up_proj.weight"))
        x = x + F.linear(F.silu(gate) * up, w(p + "mlp.down_proj.weight"))
    return F.linear(F.rms_norm(x, (WIDE,), w("model.norm.weight"), 1e-6), w("model.embed_tokens.weight"))

def transformer_goldens():
    x = wave([2, SEQ, WIDE], 0.77, 0.2, 1.5).float().double()
    p, f = "model.layers.0.self_attn.", frequencies(1e4)
    return {
        "attentionInput": x,
        # Qwen3: grouped heads and normalized Q and K.
        "attentionQwenGolden": attention(x, p, f, qk_norm=1e-6),
        # Gemma 2: a window, its own scale, and capped scores.
        "attentionGemmaGolden": attention(x, p, f, window=3, scale=0.5, cap=2.0),
        # Llama 3.1: scaled frequencies, one in each band, far from position 0.
        "attentionLlamaGolden": attention(x, p, frequencies(100.0, (8.0, 1.0, 4.0, 64)), start=40),
        # GGUF's `llama` pairing.
        "attentionInterleavedGolden": attention(x, p, f, start=5, interleaved=True),
        "transformerGolden": transformer(torch.tensor([TOKENS])),
    }


def main():
    with torch.no_grad():
        values = {**mlp_goldens(), **transformer_goldens()}
    with open(os.path.join(ROOT, "tests", "goldens.vs"), "w") as f:
        f.write(f"// Generated by etc/gen_goldens.py with PyTorch {torch.__version__}. Do not edit.\npackage nn_tests\n")
        for k, v in values.items():
            v = v.reshape(-1).tolist()
            f.write(f"\nconst {k}: [float64; {len(v)}] = [\n" + "".join(f"    {x!r},\n" for x in v) + "]\n")
    write_safetensors("mlp.safetensors", MLP)
    write_safetensors("tiny.safetensors", TINY)

main()
