# litorch-modelzoo

Pretrained open-weights Model Zoo for [LiTorch](https://github.com/ylecun/litorch) spanning **7 packages** across LLMs/MoE/SSM, Vision Foundation Models, Multimodal VLMs, Speech & Audio, Generative Image & Video, and Object Detection & Segmentation — all built natively as differentiable `lib/nnlib` `Module`s with zero-dependency C++17 JSON/BPE and sharded Hugging Face `.safetensors` I/O.

## Install via `lipip`

```bash
# Install the entire litorch-modelzoo bundle (all 7 packages):
./lipip install gh:ylecun/litorch-modelzoo

# Or install any individual package (dependencies are installed automatically):
./lipip install modelzoo
./lipip install llm
./lipip install vision
./lipip install vlm
./lipip install speech
./lipip install genmodels
./lipip install detection
```

## Included Packages (7)

| Package | Alias | Architectures & Features | Install |
| :--- | :---: | :--- | :--- |
| [**`modelzoo`**](packages/modelzoo/README.md) | `zoo` | Unified Model Zoo catalog (`zoo-list`, `zoo-search`, `zoo-info`, `zoo-load`), zero-dependency C++17 JSON parser & Hugging Face BPE tokenizer, sharded `.safetensors` hub I/O, lazy precision-safe layers, and 1D/2D/3D RoPE | `./lipip install modelzoo` |
| [**`llm`**](packages/llm/README.md) | `llm` | Open-weights LLMs, Sparse MoE & Hybrid SSMs: **Qwen3 / Qwen3-MoE**, **Qwen2/2.5**, **Llama 3**, **Mistral / Ministral 3**, **SmolLM2**, **Gemma 2 / 3**, **Phi-3 / 4**, **DeepSeek-V3 MLA**, **GPT-OSS**, **Meta Muse Glimmer** (3:1 SWA/NoPE + output-gated attn), **NVIDIA Nemotron-H / Nemotron-3** (hybrid Mamba-2 + Relu2 MoE + GQA), and **Mamba S6** | `./lipip install llm` |
| [**`vision`**](packages/vision/README.md) | `vis` | Vision Foundation Models: **DINOv2** (registers + bicubic PE interpolation), **DINOv3** (2D RoPE + SwiGLU), **CLIP** & **SigLIP / SigLIP-2** (MAP attention pooling & zero-shot), **SAM / SAM-2** (promptable Two-Way Transformer segmentation), **Depth Anything V2** (DPT neck), and **V-JEPA 2** (3D tubelet + 3D RoPE video encoder & masked predictor) | `./lipip install vision` |
| [**`vlm`**](packages/vlm/README.md) | `vlm` | Multimodal Vision-Language Models with KV-cached generation: **LLaVA**, **Qwen2/2.5-VL** (2D-RoPE ViT + 2×2 patch merger), **PaliGemma** (SigLIP + Gemma), **InternVL** (2×2 pixel-unshuffle + MLP projector), and **Meta Muse Glimmer** (Perception ViT + GELU adapter + 3:1 SWA/NoPE) | `./lipip install vlm` |
| [**`speech`**](packages/speech/README.md) | `speech` | Audio & Speech Foundation Models: **Whisper** (encoder-decoder ASR with incremental encoder/decoder KV-cache), **Wav2Vec 2.0 / HuBERT** (7-layer waveform CNN + Transformer + CTC decoding), and **EnCodec / DAC** (SEANet + Residual Vector Quantizer neural codec) | `./lipip install speech` |
| [**`genmodels`**](packages/genmodels/README.md) | `gen` | Generative Image & Video Models: **AutoencoderKL** (SD/SDXL 4-ch & FLUX 16-ch VAE), **DiT** (AdaLN-Zero + CFG flow sampling), **FLUX / SD3 MMDiT** (dual-stream joint attention + single-stream 2D-RoPE Rectified Flow), and **VideoDiT** (3D tubelet + 3D RoPE) | `./lipip install genmodels` |
| [**`detection`**](packages/detection/README.md) | `det` | Object Detection & Universal Segmentation: **DETR** (2D sinusoidal PE + Transformer + GIoU), **YOLOv8 / YOLO11** (C2f + SPPF + PANet + anchor-free DFL head + NMS), **Mask2Former** (FPN Pixel Decoder + masked-attention Transformer), and box geometry/NMS ops | `./lipip install detection` |

## Quick Start

```scheme
(import "modelzoo")

(zoo-list)                    ; Browse 50+ curated models across all 6 modalities
(zoo-search "dino")           ; Search by keyword
(zoo-info "dinov2-small")     ; Inspect Hugging Face repo & architecture

;; One-line auto-dispatch loader across modalities:
(define bundle (zoo-load "qwen3-0.6b" 'device (torch-default-device) 'dtype 'bfloat16))
```

## Category Demo Programs

Each modality ships with a dedicated runnable demo (runs offline out of the box, or pass `--pretrained <alias-or-repo>` for real Hugging Face checkpoints):

| Category | Demo Script | Highlights |
| :--- | :--- | :--- |
| **All Modalities** | [`examples/modelzoo_tour.scm`](examples/modelzoo_tour.scm) | Quick end-to-end tour across all 6 categories |
| **LLMs, MoE & SSM** | [`examples/llm_zoo_demo.scm`](examples/llm_zoo_demo.scm) | Gemma 3, DeepSeek-V3 MLA+MoE, Qwen3-MoE training, Mamba S6 recurrent decode |
| **Vision Foundation** | [`examples/vision_zoo_demo.scm`](examples/vision_zoo_demo.scm) | DINOv2/v3, CLIP/SigLIP-2 zero-shot, SAM promptable masks, Depth Anything V2, V-JEPA 2 |
| **Multimodal VLMs** | [`examples/vlm_zoo_demo.scm`](examples/vlm_zoo_demo.scm) | LLaVA `<image>` splicing, Qwen2.5-VL 2×2 merger, PaliGemma, InternVL fine-tuning |
| **Audio & Speech** | [`examples/speech_zoo_demo.scm`](examples/speech_zoo_demo.scm) | Whisper KV-cached ASR, Wav2Vec 2.0 + CTC decode, EnCodec RVQ training |
| **Generative Image/Video** | [`examples/genmodels_zoo_demo.scm`](examples/genmodels_zoo_demo.scm) | AutoencoderKL VAE morphing, DiT CFG flow training, FLUX MMDiT, VideoDiT 3D |
| **Detection & Segmentation** | [`examples/detection_zoo_demo.scm`](examples/detection_zoo_demo.scm) | Differentiable GIoU & NMS, DETR, YOLOv8/11, Mask2Former pixel segmentation |

## Running Tests

After installing into LiTorch (`./lipip install gh:ylecun/litorch-modelzoo`), run all 7 test suites:

```bash
for t in tests/test_*.scm; do ./litorch "$t"; done
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
