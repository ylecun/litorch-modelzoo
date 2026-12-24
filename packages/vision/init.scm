;; ============================================================================
;; packages/vision/init.scm — Vision Foundation Models for LiTorch
;; ============================================================================
;;
;; Provides:
;;   - `DINOv2Model` / `DINOv3Model` : Self-supervised ViT + registers + 2D RoPE + bicubic PE
;;   - `CLIPModel` / `SigLIPModel`   : Dual-encoder image-text models (with MAP attention pooling)
;;   - `SAMModel`                    : Segment Anything promptable mask segmentation
;;   - `DepthAnythingV2`             : Monocular depth estimation (DINOv2 + DPT neck)
;;   - `VJEPA2Model`                 : 3D tubelet + 3D RoPE spatiotemporal video JEPA

(define __doc__
  "Pretrained Vision Foundation Models for LiTorch: DINOv2 & DINOv3, CLIP & SigLIP/SigLIP-2, SAM / SAM-2, Depth Anything V2, and V-JEPA 2.")

(import "nnlib")
(import "modelzoo")

(load "dinov2.scm")
(load "clip.scm")
(load "sam.scm")
(load "depth.scm")
(load "vjepa.scm")
(load "loader.scm")

(zoo-register-loader! 'vision (lambda (repo opts) (apply vision-load repo opts)))
