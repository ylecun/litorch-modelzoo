;; ============================================================================
;; examples/vision_zoo_demo.scm — Vision Foundation Models Demo
;; ============================================================================
;;
;; Demonstrates all 5 vision foundation model families in `packages/vision`:
;;   1. DINOv2 & DINOv3  (registers, 2D RoPE, bicubic arbitrary-resolution PE, cosine similarity)
;;   2. CLIP & SigLIP-2  (zero-shot image-text classification via softmax vs sigmoid + MAP head)
;;   3. SAM / SAM-2      (point + box promptable multi-mask segmentation & IoU prediction)
;;   4. Depth Anything V2 (DINOv2 + 4-stage DPT monocular relative depth estimation)
;;   5. V-JEPA 2         (3D tubelet + 3D RoPE video encoding + masked latent prediction)
;;
;; Usage:
;;   ./litorch local/examples/vision/vision_zoo_demo.scm
;;   ./litorch local/examples/vision/vision_zoo_demo.scm --pretrained dinov2-small

(import "modelzoo")
(import "vision")

(define (run-pretrained repo)
  (let* ((dev    (torch-default-device))
         (bundle (vision-load repo 'device dev 'dtype 'float32))
         (model  (dict-ref bundle 'model)))
    (println "\n--- Loaded pretrained Vision model:" repo "on" dev "---")
    (println (model 'summary))
    (when (is-a? model DINOv2Model)
      (let* ((img   (tensor-randn '(1 3 224 224) 'device dev))
             (feats (no-grad (model 'forward-features img))))
        (println "  CLS shape:" ((dict-ref feats 'cls) 'shape)
                 "| Patches shape:" ((dict-ref feats 'patch-tokens) 'shape)
                 "| Grid:" (dict-ref feats 'grid))))))

(if (and (>= (length *args*) 2) (string=? (car *args*) "--pretrained"))
    (run-pretrained (cadr *args*))
    (begin
      (torch-manual-seed! 42)
      (println "=====================================================================")
      (println "  LiTorch Model Zoo — Category 2: Vision Foundation Models")
      (println "=====================================================================")
      (println "Curated Vision presets:" (zoo-list 'vision))
      (println "(Tip: run with `--pretrained dinov2-small` for real HF weights)\n")

      ;; Synthetic structured images: vertical stripes vs horizontal stripes
      (let* ((grid  (tensor-linspace -1.0 1.0 32))
             (v-img (((sin (* grid 6.283)) 'reshape '(1 1 1 32)) 'expand '(1 3 32 32)))
             (h-img (((sin (* grid 6.283)) 'reshape '(1 1 32 1)) 'expand '(1 3 32 32)))
             (v-noisy (+ v-img (* (tensor-randn '(1 3 32 32)) 0.05)))
             (batch (tensor-cat (list v-img v-noisy h-img) 0)))

        ;; ---- 1. DINOv2 (Registers + Bicubic PE) & DINOv3 (2D RoPE + SwiGLU) ----
        (println "[1/5] DINOv2 (with Registers) & DINOv3 (2D RoPE + SwiGLU)")
        (let* ((d2 (DINOv2Model (zoo-json-parse-string
                                  "{\"model_type\":\"dinov2_with_registers\",\"image_size\":32,\"patch_size\":8,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_register_tokens\":4,\"mlp_ratio\":2.0}")))
               (d3 (DINOv3Model (zoo-json-parse-string
                                  "{\"model_type\":\"dinov3_vit\",\"image_size\":32,\"patch_size\":8,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_register_tokens\":4,\"mlp_ratio\":2.0}")))
               (f2 (no-grad (d2 'forward-features batch)))
               (f2-hr (no-grad (d2 'forward-features (tensor-randn '(1 3 48 48)))))
               (c3 (no-grad (d3 batch)))
               (sim-same (nn-cosine-similarity (c3 'narrow 0 0 1) (c3 'narrow 0 1 1) 1))
               (sim-diff (nn-cosine-similarity (c3 'narrow 0 0 1) (c3 'narrow 0 2 1) 1)))
          (println "  " (d2 'summary))
          (println "  32x32 -> CLS:" ((dict-ref f2 'cls) 'shape)
                   "Registers:" ((dict-ref f2 'registers) 'shape)
                   "Patches:" ((dict-ref f2 'patch-tokens) 'shape))
          (println "  48x48 (bicubic PE interp) -> Patches:" ((dict-ref f2-hr 'patch-tokens) 'shape)
                   "Grid:" (dict-ref f2-hr 'grid))
          (println "  " (d3 'summary))
          (println (format "  DINOv3 cosine similarity: same texture=~a vs orthogonal texture=~a\n"
                           (sim-same 'item) (sim-diff 'item))))

        ;; ---- 2. CLIP & SigLIP-2 Zero-Shot Image-Text Classification ----
        (println "[2/5] CLIP & SigLIP (MAP Head) — Zero-Shot Image-Text Matching")
        (let* ((clip (CLIPModel (zoo-json-parse-string
                                  "{\"model_type\":\"clip\",\"projection_dim\":24,\"vision_config\":{\"image_size\":32,\"patch_size\":8,\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"intermediate_size\":64},\"text_config\":{\"vocab_size\":64,\"max_position_embeddings\":16,\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"intermediate_size\":64}}")))
               (sig  (SigLIPModel (zoo-json-parse-string
                                    "{\"model_type\":\"siglip2\",\"projection_dim\":32,\"vision_config\":{\"image_size\":32,\"patch_size\":8,\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"intermediate_size\":64},\"text_config\":{\"vocab_size\":64,\"max_position_embeddings\":16,\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"intermediate_size\":64}}")))
               (prompts (tensor '((1 10 11 2) (1 20 21 2) (1 30 31 2)) 'dtype 'int64))
               (cp      (no-grad (clip 'zero-shot-probs v-img prompts)))
               (sp      (no-grad (sig  'zero-shot-probs v-img prompts))))
          (println "  " (clip 'summary) "-> softmax probs:" ((cp 'select 0 0) '->list))
          (println "  " (sig  'summary) "-> sigmoid probs:" ((sp 'select 0 0) '->list) "\n"))

        ;; ---- 3. SAM (Segment Anything) Promptable Segmentation ----
        (println "[3/5] SAM — Point & Box Promptable Multi-Mask Segmentation")
        (let* ((sam (SAMModel (zoo-json-parse-string
                                "{\"model_type\":\"sam\",\"vision_config\":{\"image_size\":32,\"patch_size\":8,\"hidden_size\":32,\"output_channels\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"mlp_dim\":64},\"mask_decoder_config\":{\"num_multimask_outputs\":3,\"num_attention_heads\":4,\"num_hidden_layers\":2}}")))
               (emb (no-grad (sam 'encode-image v-img)))
               (out (no-grad (sam 'predict-masks emb
                                  'points (tensor '(((16.0 16.0) (4.0 4.0))) 'dtype 'float32)
                                  'point-labels (tensor '((1 0)) 'dtype 'int64)
                                  'boxes (tensor '((6.0 6.0 26.0 26.0)) 'dtype 'float32)))))
          (println "  " (sam 'summary))
          (println "  Image embed:" (emb 'shape)
                   "| Masks:" ((dict-ref out 'masks) 'shape)
                   "| Predicted IoUs:" (((dict-ref out 'iou-predictions) 'select 0 0) '->list) "\n"))

        ;; ---- 4. Depth Anything V2 (DINOv2 + DPT Monocular Depth) ----
        (println "[4/5] Depth Anything V2 — Monocular Relative Depth Estimation")
        (let* ((dav2 (DepthAnythingV2 (zoo-json-parse-string
                                        "{\"model_type\":\"depth_anything\",\"fusion_hidden_size\":16,\"reassemble_factors\":[8,16,32,32],\"out_indices\":[0,1,2,3],\"backbone_config\":{\"image_size\":32,\"patch_size\":8,\"hidden_size\":32,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"mlp_ratio\":2.0}}")))
               (dmap (no-grad (dav2 v-img))))
          (println "  " (dav2 'summary))
          (println (format "  Depth map shape: ~a | min=~a max=~a mean=~a\n"
                           (dmap 'shape) ((dmap 'min) 'item) ((dmap 'max) 'item) ((dmap 'mean) 'item))))

        ;; ---- 5. V-JEPA 2 (3D Tubelet Video Encoder + Masked Latent Predictor) ----
        (println "[5/5] V-JEPA 2 — 3D Video Latent Prediction Training Step")
        (let* ((vj   (VJEPA2Model (zoo-json-parse-string
                                    "{\"model_type\":\"vjepa2\",\"patch_size\":8,\"tubelet_size\":2,\"hidden_size\":48,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"mlp_ratio\":2.0,\"pred_hidden_size\":24,\"pred_num_hidden_layers\":2,\"pred_num_attention_heads\":2,\"pred_mlp_ratio\":2.0}")))
               (opt  (optim-adam ((field vj 'predictor) 'parameters) 0.01))
               (vid  (tensor-randn '(1 3 4 16 16)))          ; 4 frames, 16x16 -> (2,2,2)=8 tokens
               (ctx  (tensor '(0 1 2 3 4) 'dtype 'int64))
               (tgt  (tensor '(5 6 7) 'dtype 'int64)))
          (println "  " (vj 'summary))
          (for (step 1 3)
            (opt 'zero-grad!)
            (let* ((res  (vj 'predict vid ctx tgt))
                   (loss (nn-l1-loss (dict-ref res 'pred-latents) (dict-ref res 'target-latents))))
              (loss 'backward!)
              (opt 'step!)
              (println (format "  Step ~a | V-JEPA 2 masked L1 loss = ~a (grid ~a)"
                               step (loss 'item) (dict-ref res 'grid)))))))

      (println "\n=== vision_zoo_demo.scm finished ===")))
