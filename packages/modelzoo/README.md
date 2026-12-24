# `modelzoo` — Unified LiTorch Model Zoo Core Hub

Shared runtime backbone and cross-modality catalog powering all packages in [`litorch-modelzoo`](../../README.md).

## Features

- **Zero-Dependency C++17 JSON & BPE Tokenizer** (`native.scm`): `zoo-json-parse-file`, `zoo-json-parse-string`, `zoo-json-encode`, `zoo-safetensors-save`, and `BPETokenizer` (Byte-Level GPT-2/Llama/Qwen/Whisper + Metaspace SentencePiece + special tokens).
- **Precision-Safe Lazy Building Blocks** (`layers.scm`): `ZooRMSNorm` (standard & Gemma `1+w`), `ZooLayerNorm`, `ZooGroupNorm`, `ZooLayerScale`, `ZooLinear`, `ZooEmbedding`, `ZooConv1d`, `ZooConv2d`, `ZooConv3d`, `ZooConvTranspose1d`, `ZooConvTranspose2d`, `ZooRoPECache` (standard/Llama3/Linear/LongRoPE), `zoo-make-rope-2d`, `zoo-make-rope-3d`, and `SinusoidalTimestepEmbed`.
- **Sharded Hugging Face Checkpoint I/O** (`hub.scm`): `zoo-build-weight-map`, `zoo-read-weight`, `zoo-download-hf-dir`, `zoo-save-sharded-safetensors`.
- **Unified Catalog & Auto-Dispatch** (`registry.scm`): `zoo-list`, `zoo-search`, `zoo-info`, `zoo-resolve`, and `zoo-load`.

## Quick Start

```scheme
(import "modelzoo")

(zoo-list)                    ; All 50+ curated models across 6 modalities
(zoo-list 'vision)            ; Vision foundation models only
(zoo-search "gemma")          ; Search catalog
(zoo-info "dinov2-small")     ; Inspect Hugging Face repo & family

;; Load any curated model (automatically imports the required modality package)
(define bundle (zoo-load "qwen3-0.6b" 'device (torch-default-device) 'dtype 'bfloat16))
```
