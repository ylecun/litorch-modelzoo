;; Automated test suite for `packages/vision` (DINOv2/v3, CLIP/SigLIP, SAM, DepthAnythingV2, V-JEPA2)

(import "vision")

(define *p* 0)
(define *f* 0)
(define (chk name cond-val)
  (if cond-val
      (setq *p* (+ *p* 1))
      (begin (setq *f* (+ *f* 1))
             (println "  FAIL:" name))))

(println "=== Running test_vision.scm ===")
(torch-manual-seed! 42)
(define tmp-dir "/tmp/litorch_test_vision_ckpt")
(shell-exec (format "rm -rf '~a'" tmp-dir))
(mkdir-p tmp-dir)

;; 1. DINOv2 with registers + bicubic PE interpolation + HF checkpoint save/reload
(define dino2-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"dinov2_with_registers\",\"image_size\":32,\"patch_size\":8,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_register_tokens\":2,\"mlp_ratio\":2.0}"))
(define dino2 (DINOv2Model dino2-cfg))
(define img32 (tensor-randn '(2 3 32 32)))
(define f2    (no-grad (dino2 'forward-features img32)))
(chk "DINOv2 CLS shape [2, 32]"          (equal? ((dict-ref f2 'cls) 'shape) '(2 32)))
(chk "DINOv2 registers shape [2, 2, 32]" (equal? ((dict-ref f2 'registers) 'shape) '(2 2 32)))
(chk "DINOv2 patches shape [2, 16, 32]"  (equal? ((dict-ref f2 'patch-tokens) 'shape) '(2 16 32)))

;; Arbitrary resolution (48x48 -> 6x6 = 36 patches via bicubic PE interpolation)
(define f2-48 (no-grad (dino2 'forward-features (tensor-randn '(1 3 48 48)))))
(chk "DINOv2 bicubic PE handles arbitrary 48x48 -> 36 patches"
     (equal? ((dict-ref f2-48 'patch-tokens) 'shape) '(1 36 32)))

;; Save & reload DINOv2 checkpoint
(define d2-dir (string-append tmp-dir "/dinov2"))
(vision-save-checkpoint dino2 d2-dir 'num-shards 2)
(define dino2-rel (dict-ref (vision-load-local d2-dir 'device 'cpu 'dtype 'float32 'verbose? #f) 'model))
(chk "DINOv2 sharded reload bit-exact (< 1e-5)"
     (< (((tensor-abs (- (no-grad (dino2-rel img32)) (dict-ref f2 'cls))) 'max) 'item) 1e-5))

;; 2. DINOv3 (2D RoPE + SwiGLU + registers) + autograd
(define dino3-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"dinov3_vit\",\"image_size\":32,\"patch_size\":8,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_register_tokens\":2,\"mlp_ratio\":2.0}"))
(define dino3 (DINOv3Model dino3-cfg))
(chk "DINOv3 auto-enables 2D RoPE & SwiGLU"
     (and (field dino3 'use-rope-2d?) (field dino3 'use-swiglu?)))
(define d3-out (dino3 img32))
(chk "DINOv3 CLS output shape [2, 32]" (equal? (d3-out 'shape) '(2 32)))
(((d3-out 'pow 2.0) 'mean) 'backward!)
(chk "DINOv3 autograd flows to patch-embed"
     (and ((field (field dino3 'patch-embed) 'weight) 'grad)
          (> (((tensor-abs ((field (field dino3 'patch-embed) 'weight) 'grad)) 'sum) 'item) 0.0)))

;; 3. CLIP & SigLIP (with MAP pooling head)
(define clip-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"clip\",\"projection_dim\":24,\"vision_config\":{\"image_size\":32,\"patch_size\":8,\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"intermediate_size\":64},\"text_config\":{\"vocab_size\":64,\"max_position_embeddings\":16,\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"intermediate_size\":64}}"))
(define clip (CLIPModel clip-cfg))
(define tids (tensor '((1 4 7 2) (3 5 8 2) (9 1 6 2)) 'dtype 'int64))
(define cp   (no-grad (clip 'zero-shot-probs img32 tids)))
(chk "CLIP zero-shot probs shape [2, 3]" (equal? (cp 'shape) '(2 3)))
(chk "CLIP softmax rows sum to 1" (< (abs (- (((cp 'select 0 0) 'sum) 'item) 1.0)) 1e-4))

(define sig-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"siglip\",\"projection_dim\":32,\"vision_config\":{\"image_size\":32,\"patch_size\":8,\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"intermediate_size\":64},\"text_config\":{\"vocab_size\":64,\"max_position_embeddings\":16,\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"intermediate_size\":64}}"))
(define siglip (SigLIPModel sig-cfg))
(define sp     (no-grad (siglip 'zero-shot-probs img32 tids)))
(chk "SigLIP MAP-head zero-shot sigmoid probs shape [2, 3]"
     (and (equal? (sp 'shape) '(2 3)) (> ((sp 'min) 'item) 0.0) (< ((sp 'max) 'item) 1.0)))

;; 4. SAM (Segment Anything) with point + box prompts
(define sam-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"sam\",\"vision_config\":{\"image_size\":32,\"patch_size\":8,\"hidden_size\":32,\"output_channels\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"mlp_dim\":64},\"mask_decoder_config\":{\"num_multimask_outputs\":3,\"num_attention_heads\":4,\"num_hidden_layers\":1}}"))
(define sam   (SAMModel sam-cfg))
(define s-emb (no-grad (sam 'encode-image (tensor-randn '(1 3 32 32)))))
(chk "SAM image embedding shape [1, 32, 4, 4]" (equal? (s-emb 'shape) '(1 32 4 4)))
(define s-out (no-grad (sam 'predict-masks s-emb
                            'points (tensor '(((12.0 16.0) (20.0 10.0))) 'dtype 'float32)
                            'point-labels (tensor '((1 0)) 'dtype 'int64)
                            'boxes (tensor '((4.0 4.0 28.0 28.0)) 'dtype 'float32))))
(chk "SAM masks shape [1, 3, 16, 16]" (equal? ((dict-ref s-out 'masks) 'shape) '(1 3 16 16)))
(chk "SAM iou-predictions shape [1, 3]" (equal? ((dict-ref s-out 'iou-predictions) 'shape) '(1 3)))

;; 5. Depth Anything V2 (DINOv2 + DPT multi-scale fusion)
(define dep-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"depth_anything\",\"fusion_hidden_size\":16,\"reassemble_factors\":[8,16,32,32],\"out_indices\":[0,1,2,3],\"backbone_config\":{\"image_size\":32,\"patch_size\":8,\"hidden_size\":32,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"mlp_ratio\":2.0}}"))
(define dav2 (DepthAnythingV2 dep-cfg))
(define dmap (no-grad (dav2 (tensor-randn '(1 3 32 32)))))
(chk "DepthAnythingV2 output shape [1, 1, 32, 32] & non-negative"
     (and (equal? (dmap 'shape) '(1 1 32 32)) (>= ((dmap 'min) 'item) 0.0)))

;; 6. V-JEPA 2 (3D Tubelet + 3D RoPE + Masked Latent Predictor + Autograd)
(define vj-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"vjepa2\",\"patch_size\":8,\"tubelet_size\":2,\"hidden_size\":48,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"mlp_ratio\":2.0,\"pred_hidden_size\":24,\"pred_num_hidden_layers\":1,\"pred_num_attention_heads\":2,\"pred_mlp_ratio\":2.0}"))
(define vjepa (VJEPA2Model vj-cfg))
;; Video [1, 3, 4, 16, 16] -> grid (2, 2, 2) = 8 tokens
(define vid   (tensor-randn '(1 3 4 16 16)))
(define ctx-i (tensor '(0 1 2 3 4) 'dtype 'int64))
(define tgt-i (tensor '(5 6 7) 'dtype 'int64))
(define vres  (vjepa 'predict vid ctx-i tgt-i))
(chk "V-JEPA 2 predicted latents shape [1, 3, 48]" (equal? ((dict-ref vres 'pred-latents) 'shape) '(1 3 48)))
(let ((jepa-loss (nn-l1-loss (dict-ref vres 'pred-latents) (dict-ref vres 'target-latents))))
  (jepa-loss 'backward!)
  (chk "V-JEPA 2 predictor autograd produces gradients on mask-token"
       (let ((mt (field (field vjepa 'predictor) 'mask-token)))
         (and (mt 'grad) (> (((tensor-abs (mt 'grad)) 'sum) 'item) 0.0)))))

(shell-exec (format "rm -rf '~a'" tmp-dir))
(println (format "test_vision.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_vision.scm failed"))
