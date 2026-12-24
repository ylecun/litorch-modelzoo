;; ============================================================================
;; packages/detection/init.scm — Object Detection & Segmentation for LiTorch
;; ============================================================================

(define __doc__
  "Object Detection & Universal Segmentation models for LiTorch: DETR (2D-Sine Transformer + GIoU), YOLOv8/YOLO11 (C2f + SPPF + PANet + DFL + NMS), and Mask2Former (FPN Pixel Decoder + Masked-Attention Transformer).")

(import "nnlib")
(import "modelzoo")

(load "boxes.scm")
(load "detr.scm")
(load "yolo.scm")
(load "mask2former.scm")
(load "loader.scm")

(zoo-register-loader! 'detection (lambda (repo opts) (apply det-load repo opts)))
