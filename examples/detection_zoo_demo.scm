;; ============================================================================
;; examples/detection_zoo_demo.scm — Object Detection & Segmentation Demo
;; ============================================================================
;;
;; Demonstrates all 3 detection/segmentation families + box geometry in `packages/detection`:
;;   1. Box Geometry, Differentiable GIoU Optimization & Non-Maximum Suppression (NMS)
;;   2. DETR        (2D sinusoidal PE + Transformer encoder-decoder + object queries)
;;   3. YOLOv8/11   (CSPDarknet C2f + SPPF + FPN-PANet + Anchor-Free DFL Head + NMS)
;;   4. Mask2Former (FPN Pixel Decoder + Mask-Guided Cross-Attention Universal Segmentation)
;;
;; Usage:
;;   ./litorch local/examples/detection/detection_zoo_demo.scm
;;   ./litorch local/examples/detection/detection_zoo_demo.scm --pretrained detr-resnet50

(import "modelzoo")
(import "detection")

(if (and (>= (length *args*) 2) (string=? (car *args*) "--pretrained"))
    (let* ((repo   (cadr *args*))
           (dev    (torch-default-device))
           (bundle (det-load repo 'device dev 'dtype 'float32))
           (model  (dict-ref bundle 'model)))
      (println "\n--- Loaded pretrained Detection model:" repo "on" dev "---")
      (println (model 'summary)))
    (begin
      (torch-manual-seed! 42)
      (println "=====================================================================")
      (println "  LiTorch Model Zoo — Category 6: Detection & Segmentation")
      (println "=====================================================================")
      (println "Curated Detection presets:" (zoo-list 'detection))
      (println "(Tip: run with `--pretrained detr-resnet50` or `yolov8-n`)\n")

      ;; ---- 1. Differentiable GIoU Box Regression & NMS ----
      (println "[1/4] Differentiable GIoU Box Optimization & Non-Maximum Suppression (NMS)")
      (let* ((pred-box (tensor '((10.0 10.0 30.0 30.0)) 'dtype 'float32 'requires-grad #t))
             (gt-box   (tensor '((25.0 20.0 55.0 50.0)) 'dtype 'float32))
             (opt      (optim-adam (list pred-box) 2.5)))
        (for (step 1 6)
          (opt 'zero-grad!)
          (let* ((giou ((generalized-box-iou pred-box gt-box) 'mean))
                 (loss (- 1.0 giou)))
            (loss 'backward!)
            (opt 'step!)
            (when (or (= step 1) (= step 3) (= step 6))
              (println (format "  Step ~a | GIoU=~a | pred=~a"
                               step (giou 'item) ((pred-box 'select 0 0) '->list))))))
        (let* ((cand-boxes (tensor '((10.0 10.0 50.0 50.0)
                                     (12.0 11.0 51.0 49.0)   ; heavy overlap with box 0
                                     (60.0 60.0 95.0 95.0)   ; distinct object
                                     (62.0 58.0 94.0 96.0))  ; heavy overlap with box 2
                                   'dtype 'float32))
               (scores     (tensor '(0.92 0.84 0.88 0.71) 'dtype 'float32))
               (kept       (nms cand-boxes scores 0.5)))
          (println "  NMS (4 overlapping candidates -> kept indices):" kept "\n")))

      (define img (tensor-randn '(1 3 64 64)))

      ;; ---- 2. DETR (End-to-End Transformer Object Detector) ----
      (println "[2/4] DETR — End-to-End 2D-Sine Transformer Object Detector")
      (let* ((detr (DETRModel (zoo-json-parse-string
                                "{\"model_type\":\"detr\",\"d_model\":32,\"num_queries\":12,\"num_labels\":10,\"encoder_attention_heads\":4,\"encoder_layers\":2,\"decoder_layers\":2,\"encoder_ffn_dim\":64,\"backbone_out_ch\":64}")))
             (out  (no-grad (detr img)))
             (dets (detr 'detect img 'threshold 0.08)))
        (println "  " (detr 'summary))
        (println "  Query logits:" ((dict-ref out 'logits) 'shape)
                 "| Normalized boxes:" ((dict-ref out 'pred-boxes) 'shape))
        (println (format "  Detections above threshold 0.08: ~a (first: ~a)\n"
                         (length dets) (if (pair? dets) (car dets) 'none))))

      ;; ---- 3. YOLOv8 / YOLO11 (Anchor-Free CSP + SPPF + PANet + DFL + NMS) ----
      (println "[3/4] YOLOv8 / YOLO11 — Multi-Scale Anchor-Free Detector + NMS")
      (let* ((yolo (YOLOModel (zoo-json-parse-string
                                "{\"model_type\":\"yolov8\",\"num_classes\":10,\"width_mult\":0.25,\"depth_mult\":0.34,\"reg_max\":8}")))
             (out  (no-grad (yolo img)))
             (dets (yolo 'detect img 'conf-thresh 0.45 'iou-thresh 0.45)))
        (println "  " (yolo 'summary))
        (println "  Multi-scale P3/P4/P5 boxes:" ((dict-ref out 'boxes) 'shape)
                 "| Class logits:" ((dict-ref out 'cls-logits) 'shape))
        (println (format "  Post-NMS detections (conf>=0.45, iou<=0.45): ~a (first: ~a)\n"
                         (length dets) (if (pair? dets) (car dets) 'none))))

      ;; ---- 4. Mask2Former (FPN Pixel Decoder + Masked-Attention Segmentation) ----
      (println "[4/4] Mask2Former — Universal Semantic / Instance / Panoptic Segmentation")
      (let* ((m2f    (Mask2FormerModel (zoo-json-parse-string
                                         "{\"model_type\":\"mask2former\",\"hidden_dim\":32,\"num_queries\":10,\"num_labels\":15,\"num_attention_heads\":4,\"decoder_layers\":3}")))
             (out    (no-grad (m2f img)))
             (c-lg   (dict-ref out 'class-logits))
             (m-lg   (dict-ref out 'mask-logits))
             (m-prob (nn-sigmoid m-lg))
             ;; Compute semantic segmentation map: sum_q P(class|q) * P(mask|q,x,y)
             (c-prob ((nn-softmax c-lg -1) 'narrow -1 0 15)) ; [1, Q, 15]
             (Q      (m-prob 'size 1))
             (H      (m-prob 'size 2))
             (W      (m-prob 'size 3))
             (sem    ((tensor-matmul ((c-prob 'select 0 0) 'transpose 0 1)
                                     ((m-prob 'select 0 0) 'reshape (list Q (* H W))))
                      'reshape (list 15 H W)))
             (pred-map (sem 'argmax 0)))                     ; [H, W] per-pixel class IDs
        (println "  " (m2f 'summary))
        (println "  Class logits:" (c-lg 'shape) "| Per-query mask logits:" (m-lg 'shape))
        (println "  Fused per-pixel semantic class map shape:" (pred-map 'shape)
                 "| mean mask prob:" ((m-prob 'mean) 'item)))

      (println "\n=== detection_zoo_demo.scm finished ===")))
