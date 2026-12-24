;; Automated test suite for `packages/detection` (Box Ops/GIoU/NMS, DETR, YOLOv8/11, Mask2Former)

(import "detection")

(define *p* 0)
(define *f* 0)
(define (chk name cond-val)
  (if cond-val
      (setq *p* (+ *p* 1))
      (begin (setq *f* (+ *f* 1))
             (println "  FAIL:" name))))

(println "=== Running test_detection.scm ===")
(torch-manual-seed! 42)

;; 1. Bounding box conversions, IoU, Differentiable GIoU & NMS
(let* ((b-xyxy (tensor '((10.0 20.0 30.0 60.0) (12.0 22.0 32.0 62.0) (100.0 100.0 140.0 140.0)) 'dtype 'float32))
       (b-cwh  (box-xyxy->cxcywh b-xyxy))
       (b-back (box-cxcywh->xyxy b-cwh))
       (iou    (box-iou b-xyxy b-xyxy))
       (giou   (generalized-box-iou b-xyxy b-xyxy))
       (keep   (nms b-xyxy (tensor '(0.95 0.80 0.70) 'dtype 'float32) 0.5)))
  (chk "cxcywh <-> xyxy round-trip exact" (< (((tensor-abs (- b-back b-xyxy)) 'max) 'item) 1e-5))
  (chk "box-iou diagonal = 1.0" (< (abs (- (((iou 'select 0 0) 'ref 0) 'item) 1.0)) 1e-5))
  (chk "box-iou disjoint = 0.0" (< (((iou 'select 0 0) 'ref 2) 'item) 1e-5))
  (chk "GIoU of disjoint boxes is negative" (< (((giou 'select 0 0) 'ref 2) 'item) 0.0))
  (chk "NMS suppresses overlapping box 1, keeps 0 and 2" (equal? keep '(0 2))))

;; Differentiable GIoU backward check
(let* ((p (tensor '((10.0 10.0 30.0 30.0)) 'dtype 'float32 'requires-grad #t))
       (g (tensor '((15.0 15.0 35.0 35.0)) 'dtype 'float32))
       (l (- 1.0 ((generalized-box-iou p g) 'mean))))
  (l 'backward!)
  (chk "GIoU loss produces non-zero box gradients"
       (and (p 'grad) (> (((tensor-abs (p 'grad)) 'sum) 'item) 0.0))))

;; 2. DETR (2D Sinusoidal PE + Encoder-Decoder + Object Queries + Autograd)
(define detr-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"detr\",\"d_model\":32,\"num_queries\":12,\"num_labels\":10,\"encoder_attention_heads\":4,\"encoder_layers\":1,\"decoder_layers\":1,\"encoder_ffn_dim\":64,\"backbone_out_ch\":64}"))
(define detr (DETRModel detr-cfg))
(define img  (tensor-randn '(1 3 64 64)))
(define d-out (detr img))
(chk "DETR logits shape [1, 12, 11]"     (equal? ((dict-ref d-out 'logits) 'shape) '(1 12 11)))
(chk "DETR pred-boxes shape [1, 12, 4]"  (equal? ((dict-ref d-out 'pred-boxes) 'shape) '(1 12 4)))
(chk "DETR boxes bounded in [0, 1]"
     (and (>= (((dict-ref d-out 'pred-boxes) 'min) 'item) 0.0)
          (<= (((dict-ref d-out 'pred-boxes) 'max) 'item) 1.0)))
(let ((loss (+ (((dict-ref d-out 'logits) 'pow 2.0) 'mean) (((dict-ref d-out 'pred-boxes) 'pow 2.0) 'mean))))
  (loss 'backward!)
  (chk "DETR autograd flows to query-embed"
       (let ((w (field (field detr 'query-embed) 'weight)))
         (and (w 'grad) (> (((tensor-abs (w 'grad)) 'sum) 'item) 0.0)))))
(chk "DETR detect returns list" (list? (detr 'detect img 'threshold 0.0)))

;; 3. YOLOv8 / YOLO11 (C2f + SPPF + PANet + DFL Head + NMS + Autograd)
(define yolo-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"yolov8\",\"num_classes\":10,\"width_mult\":0.25,\"depth_mult\":0.34,\"reg_max\":8}"))
(define yolo  (YOLOModel yolo-cfg))
(define y-out (yolo img))
;; 64x64 -> P3(8x8=64) + P4(4x4=16) + P5(2x2=4) = 84 anchor points!
(chk "YOLOv8 boxes shape [1, 84, 4]"       (equal? ((dict-ref y-out 'boxes) 'shape) '(1 84 4)))
(chk "YOLOv8 cls-logits shape [1, 84, 10]" (equal? ((dict-ref y-out 'cls-logits) 'shape) '(1 84 10)))
(let ((loss (+ (((dict-ref y-out 'boxes) 'pow 2.0) 'mean) (((dict-ref y-out 'cls-logits) 'pow 2.0) 'mean))))
  (loss 'backward!)
  (chk "YOLOv8 autograd flows to stem conv"
       (let ((w (field (field (field yolo 'stem) 'conv) 'weight)))
         (and (w 'grad) (> (((tensor-abs (w 'grad)) 'sum) 'item) 0.0)))))
(chk "YOLOv8 detect+NMS runs cleanly" (list? (yolo 'detect img 'conf-thresh 0.1 'iou-thresh 0.5)))

;; 4. Mask2Former (FPN Pixel Decoder + Masked-Attention Transformer + Autograd)
(define m2f-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"mask2former\",\"hidden_dim\":32,\"num_queries\":10,\"num_labels\":15,\"num_attention_heads\":4,\"decoder_layers\":3}"))
(define m2f   (Mask2FormerModel m2f-cfg))
(define m-out (m2f img))
(chk "Mask2Former class-logits shape [1, 10, 16]"     (equal? ((dict-ref m-out 'class-logits) 'shape) '(1 10 16)))
(chk "Mask2Former mask-logits shape [1, 10, 16, 16]"  (equal? ((dict-ref m-out 'mask-logits) 'shape) '(1 10 16 16)))
(let ((loss (+ (((dict-ref m-out 'class-logits) 'pow 2.0) 'mean) (((dict-ref m-out 'mask-logits) 'pow 2.0) 'mean))))
  (loss 'backward!)
  (chk "Mask2Former autograd flows to query-feat"
       (let ((w (field (field m2f 'query-feat) 'weight)))
         (and (w 'grad) (> (((tensor-abs (w 'grad)) 'sum) 'item) 0.0)))))

(println (format "test_detection.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_detection.scm failed"))
