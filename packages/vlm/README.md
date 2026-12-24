# `vlm` — Multimodal Vision-Language Models for LiTorch

Native PyTorch/LiTorch implementations of modern Vision-Language Models composing `vision` encoders with `llm` `CausalLM` decoders.

## Included Architectures

- **LLaVA / LLaVA-OneVision** (`LLaVAModel`, `LLaVAProjector`): CLIP/SigLIP vision tower + 2-layer GELU MLP projector + `<image>` token splice into `CausalLM`.
- **Qwen2-VL / Qwen2.5-VL** (`Qwen2VLModel`, `Qwen2VLVisionEncoder`): 2D-RoPE RMSNorm+SwiGLU ViT + 2×2 spatial patch merger (4× token compression) + Qwen2.5 decoder.
- **PaliGemma** (`PaliGemmaModel`): SigLIP vision encoder + linear projector + Gemma 2/3 decoder.
- **InternVL** (`InternVLModel`): ViT + 2×2 pixel-unshuffle (4× compression) + LayerNorm-MLP projector + `CausalLM`.
- **Meta Muse Glimmer** (`MuseGlimmerModel`, `MuseGlimmerVisionEncoder`): Perception ViT + 2×2 spatial patch merge + GELU vision adapter + 3:1 SWA/NoPE output-gated attention `CausalLM`.

## Quick Start

```scheme
(import "vlm")

(define model (LLaVAModel cfg 'device (torch-default-device) 'dtype 'float32))
(define gen-ids (model 'generate img-tensor prompt-ids 'max-new-tokens 32 'temperature 0.0))
```
