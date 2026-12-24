# `vision` — Vision Foundation Models for LiTorch

Pretrained open-weights vision foundation architectures built natively on `lib/nnlib` and `modelzoo`.

## Included Architectures

- **DINOv2 & DINOv3** (`DINOv2Model`, `DINOv3Model`): Register tokens, LayerScale, SwiGLU (DINOv3), axial 2D RoPE (DINOv3), bicubic 2D positional embedding interpolation for arbitrary resolutions, and multi-layer intermediate feature extraction.
- **CLIP & SigLIP / SigLIP-2** (`CLIPVisionEncoder`, `CLIPTextEncoder`, `SigLIPVisionEncoder`, `SigLIPMAPHead`, `CLIPModel`, `SigLIPModel`): Zero-shot classification & image-text retrieval with Multihead Attention Pooling (MAP) and sigmoid/softmax contrastive heads.
- **SAM / SAM-2** (`SAMImageEncoder`, `SAMPromptEncoder`, `SAMMaskDecoder`, `SAMModel`): Promptable point/box/mask segmentation with Two-Way Transformer & IoU prediction.
- **Depth Anything V2** (`DepthAnythingV2`, `DPTFusionBlock`): 4-scale DPT reassembly & residual Feature Fusion neck over a DINOv2 backbone.
- **V-JEPA 2** (`VJEPA2Encoder`, `VJEPA2Predictor`, `VJEPA2Model`): 3D tubelet Conv3d patch embedding, factorized 3D RoPE, and narrow-bottleneck masked latent prediction.

## Quick Start

```scheme
(import "vision")

(define bundle (vision-load "dinov2-small" 'device (torch-default-device)))
(define dino   (dict-ref bundle 'model))
(define feats  (dino 'forward-features (tensor-randn '(1 3 224 224))))
(println ((dict-ref feats 'cls) 'shape))           ; => (1 384)
(println ((dict-ref feats 'patch-tokens) 'shape))  ; => (1 256 384)
```
