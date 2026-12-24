;; ============================================================================
;; examples/genmodels_zoo_demo.scm — Generative Image & Video Models Demo
;; ============================================================================
;;
;; Demonstrates all 4 generative model families in `packages/genmodels`:
;;   1. AutoencoderKL VAE (16-ch FLUX / 4-ch SD latent encoding, decoding & interpolation)
;;   2. DiT               (AdaLN-Zero class-conditional Rectified Flow training + CFG sampling)
;;   3. FLUX / SD3 MMDiT  (Dual-stream Joint Attention + Single-stream 2D-RoPE Rectified Flow)
;;   4. VideoDiT          (3D Tubelet Patchify + 3D RoPE spatiotemporal video generation)
;;
;; Usage:
;;   ./litorch local/examples/genmodels/genmodels_zoo_demo.scm
;;   ./litorch local/examples/genmodels/genmodels_zoo_demo.scm --pretrained sd-vae

(import "modelzoo")
(import "genmodels")

(if (and (>= (length *args*) 2) (string=? (car *args*) "--pretrained"))
    (let* ((repo   (cadr *args*))
           (dev    (torch-default-device))
           (bundle (gen-load repo 'device dev 'dtype 'float32))
           (model  (dict-ref bundle 'model)))
      (println "\n--- Loaded pretrained Generative model:" repo "on" dev "---")
      (println (model 'summary)))
    (begin
      (torch-manual-seed! 42)
      (println "=====================================================================")
      (println "  LiTorch Model Zoo — Category 5: Generative Image & Video Models")
      (println "=====================================================================")
      (println "Curated Generative presets:" (zoo-list 'genmodels))
      (println "(Tip: run with `--pretrained sd-vae` or `flux-schnell`)\n")

      ;; ---- 1. AutoencoderKL (16-ch FLUX-style VAE + Latent Interpolation) ----
      (println "[1/4] AutoencoderKL — 16-Channel Latent VAE & Spherical/Linear Latent Morphing")
      (let* ((vae  (AutoencoderKL (zoo-json-parse-string
                                    "{\"model_type\":\"autoencoder_kl\",\"in_channels\":3,\"latent_channels\":16,\"block_out_channels\":[16,32],\"norm_num_groups\":8,\"scaling_factor\":0.3611,\"shift_factor\":0.1159}")))
             (imgA (tensor-randn '(1 3 16 16)))
             (imgB (tensor-randn '(1 3 16 16)))
             (zA   (no-grad (vae 'encode-latent imgA)))
             (zB   (no-grad (vae 'encode-latent imgB)))
             (zMid (* (+ zA zB) 0.5))
             (recM (no-grad (vae 'decode zMid)))
             (full (no-grad (vae imgA))))
        (println "  " (vae 'summary))
        (println "  Encoded latent:" (zA 'shape) "| Decoded midpoint:" (recM 'shape)
                 "| KL:" ((dict-ref full 'kl) 'item) "\n"))

      ;; ---- 2. DiT (AdaLN-Zero Rectified Flow Training + CFG Sampling) ----
      (println "[2/4] DiT — AdaLN-Zero Rectified Flow Training & Classifier-Free Guidance Sampling")
      (let* ((dit  (DiTModel (zoo-json-parse-string
                               "{\"model_type\":\"dit\",\"in_channels\":4,\"patch_size\":2,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_classes\":10,\"mlp_ratio\":2.0}")))
             (opt  (optim-adam (dit 'parameters) 0.01))
             (x1   (tensor-randn '(2 4 8 8)))                ; clean target latents
             (lbls (tensor '(2 7) 'dtype 'int64)))
        (println "  " (dit 'summary))
        ;; 4 Rectified Flow velocity-matching steps: x_t = (1 - t)*x0 + t*x1, v* = x1 - x0
        (for (step 1 4)
          (opt 'zero-grad!)
          (let* ((x0    (tensor-randn '(2 4 8 8)))
                 (t     (tensor-rand '(2)))
                 (t4    (t 'reshape '(2 1 1 1)))
                 (xt    (+ (* x0 (- 1.0 t4)) (* x1 t4)))
                 (v-tgt (- x1 x0))
                 (v-prd (dit xt t lbls))
                 (loss  (nn-mse-loss v-prd v-tgt)))
            (loss 'backward!)
            (opt 'step!)
            (println (format "  Step ~a | Rectified Flow velocity MSE = ~a" step (loss 'item)))))
        (let ((sample (dit 'sample-flow (tensor-randn '(2 4 8 8)) lbls 'steps 6 'cfg-scale 3.0)))
          (println "  CFG-guided sampled latents:" (sample 'shape) "mean:" ((sample 'mean) 'item) "\n")))

      ;; ---- 3. FLUX / SD3 MMDiT (Dual+Single-Stream 2D-RoPE Text-to-Image Flow) ----
      (println "[3/4] FLUX / SD3 MMDiT — Dual-Stream Joint Attn + Single-Stream 2D-RoPE Flow")
      (let* ((flux (FLUXModel (zoo-json-parse-string
                                "{\"model_type\":\"flux\",\"in_channels\":16,\"patch_size\":2,\"hidden_size\":32,\"num_attention_heads\":4,\"num_layers\":2,\"num_single_layers\":2,\"joint_attention_dim\":24,\"pooled_projection_dim\":24}")))
             (z0   (tensor-randn '(1 16 8 8)))
             (txt  (tensor-randn '(1 8 24)))                 ; T5-style sequence text embeds
             (ptxt (tensor-randn '(1 24)))                   ; CLIP-style pooled text embed
             (gen  (flux 'sample-rectified-flow z0 txt ptxt 'steps 6)))
        (println "  " (flux 'summary))
        (println "  Generated 16-ch FLUX latent:" (gen 'shape) "| std:" ((gen 'std) 'item) "\n"))

      ;; ---- 4. VideoDiT (3D Tubelet Patchify + 3D Factorized RoPE Video Generation) ----
      (println "[4/4] VideoDiT — 3D Patchify + 3D-RoPE Spatiotemporal Video Generation")
      (let* ((vdit (VideoDiTModel (zoo-json-parse-string
                                    "{\"model_type\":\"video_dit\",\"in_channels\":4,\"patch_size_t\":2,\"patch_size\":2,\"hidden_size\":48,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"text_embed_dim\":16}")))
             (vz0  (tensor-randn '(1 4 4 8 8)))              ; [B, C, T=4, H=8, W=8]
             (vtxt (tensor-randn '(1 16)))
             (vgen (vdit 'sample-video vz0 'steps 4 'txt vtxt)))
        (println "  " (vdit 'summary))
        (println "  Generated 5D video latent [B, C, T, H, W]:" (vgen 'shape)))

      (println "\n=== genmodels_zoo_demo.scm finished ===")))
