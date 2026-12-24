# `detection` — Object Detection & Segmentation Models for LiTorch

Native PyTorch/LiTorch implementations of modern object detectors and universal segmentation models.

## Included Architectures & Geometry Ops

- **Bounding Box Ops** (`boxes.scm`): `box-cxcywh->xyxy`, `box-xyxy->cxcywh`, `box-area`, `box-iou`, differentiable `generalized-box-iou` (GIoU), and `nms`.
- **DETR** (`DETRModel`, `detr-sine-pos-embed-2d`): End-to-end Transformer object detector with 2D sinusoidal PE, learnable object queries, and post-processed `(detr 'detect img)`.
- **YOLOv8 / YOLO11** (`YOLOModel`, `CBS`, `C2fBlock`, `SPPF`, `YOLODetectHead`): Anchor-free CSPDarknet + SPPF + FPN-PANet + Distribution Focal Loss (DFL) decoupled heads + NMS `(yolo 'detect img)`.
- **Mask2Former** (`Mask2FormerModel`, `MaskedAttentionDecoderLayer`): Multi-scale FPN Pixel Decoder + iterative mask-guided cross-attention Transformer for semantic, instance, and panoptic segmentation.

## Quick Start

```scheme
(import "detection")

(define yolo (YOLOModel (zoo-json-parse-string "{\"num_classes\":80,\"width_mult\":0.25,\"depth_mult\":0.34}")))
(define dets (yolo 'detect (tensor-randn '(1 3 128 128)) 'conf-thresh 0.4 'iou-thresh 0.45))
```
