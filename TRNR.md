# trnr.cpp

[llama.cpp](https://github.com/ggml-org/llama.cpp) at `16f090f9`, plus **one commit** on branch
`trnr-rot`: the expert-input rotation that trnr ternary models need.

## What the commit adds

| file | change |
| --- | --- |
| `src/llama-model.h` | one member: `struct ggml_tensor * trnr_rot = nullptr;` |
| `src/llama-arch.h` | one enum value, `LLM_TENSOR_TRNR_ROT` |
| `src/llama-arch.cpp` | the tensor name `trnr.rot` and its layer/op registration |
| `src/models/olmoe.cpp` | load `trnr.rot` (**optional**), and one graph line |

The whole functional change is this, between `ffn_norm` and `build_moe_ffn`:

```c
if (model.trnr_rot != nullptr) {
    cur = build_lora_mm(model.trnr_rot, cur);
    cb(cur, "trnr_rot", il);
}
```

## Why

The trnr pipeline does not store the expert weights `W` in the GGUF. It stores `W @ R` for a
fixed orthogonal `R` (downloaded as `trnr.rot.weight`, `n_embd x n_embd`) and multiplies the
activation by `R` at runtime instead. The expert router weights are pre-multiplied by the same
`R` at conversion time -- `G = (W_router @ R)^T` -- so the router still produces exactly the
logits it would have produced on the unrotated input, because `R` is orthogonal.

Rotation buys nothing on its own: it is a change of basis that makes the expert weights
friendlier to a *ternary* quantizer by concentrating each block's energy into fewer
coefficients. Without this patch the model still loads -- then produces garbage, because the
experts are being asked to rotate an input they never saw.

Stock OLMoE models are unaffected: `trnr.rot` is created with `TENSOR_NOT_REQUIRED`, so with
no such tensor in the GGUF the graph line is a no-op and behaviour is bit-identical to
upstream.

## Getting it

```sh
git clone -b trnr-rot https://github.com/fourthyplayz/trnr.cpp.git
```

Or apply `trnr_rot.patch` (shipped in the trnr model repositories) to a clean checkout of
`16f090f92c0e`:

```sh
git checkout 16f090f92c0e && git apply trnr_rot.patch
```

Build as usual: `cmake -B build && cmake --build build --config Release -j$(nproc)`.

## Models

Ternary OLMoE-1B-7B with 1.69 bits per weight, packed in llama.cpp's existing `TQ1_0` type --
no new ggml type, only this rotation. See the trnr model repositories on HuggingFace.

## Credit

Everything here is llama.cpp (MIT, ggml-org). The commit adds a tensor and one line; the
quantizer, the GGUF conversion and the kernel are all upstream work.
