# `genmodels` — Generative Image & Video Models for LiTorch

Native PyTorch/LiTorch implementations of modern latent generative image and video architectures.

## Included Architectures

- **AutoencoderKL VAE** (`AutoencoderKL`, `VAEResBlock`, `VAEAttnBlock`): Stable Diffusion / SDXL (4-ch) & FLUX (16-ch) variational autoencoder with `encode`, `encode-latent`, `decode`, and KL loss.
- **DiT** (`DiTModel`, `AdaLNZeroBlock`): Diffusion Transformer with zero-initialized AdaLN-Zero conditioning, 2D RoPE, CFG null-class support, and Rectified Flow ODE sampling (`sample-flow`).
- **FLUX & SD3 MMDiT** (`MMDiTModel`, `FLUXModel`, `SD3Model`, `JointMMDiTBlock`, `SingleMMDiTBlock`): Dual-stream joint image+text attention with QK-RMSNorm + FLUX parallel single-stream blocks + Euler Rectified Flow sampling.
- **VideoDiT** (`VideoDiTModel`): 3D tubelet Conv3d patchify + factorized 3D RoPE + AdaLN-Zero spatiotemporal blocks + Rectified Flow video sampling.

## Quick Start

```scheme
(import "genmodels")

(define vae (AutoencoderKL (zoo-json-parse-string "{\"latent_channels\":16,\"block_out_channels\":[32,64]}")))
(define z   (vae 'encode-latent (tensor-randn '(1 3 32 32))))
(define rec (vae 'decode z))
```
