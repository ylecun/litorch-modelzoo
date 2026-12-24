;; ============================================================================
;; examples/vlm_zoo_demo.scm — Multimodal Vision-Language Models Demo
;; ============================================================================
;;
;; Demonstrates all 4 multimodal VLM families in `packages/vlm`:
;;   1. LLaVA      (CLIP ViT + 2-layer GELU MLP + <image> token splice + KV-cached generate)
;;   2. Qwen2.5-VL (2D-RoPE RMSNorm/SwiGLU ViT + 2x2 Spatial Patch Merger 4x compression)
;;   3. PaliGemma  (SigLIP ViT + Linear Projector + Gemma 2 decoder)
;;   4. InternVL   (ViT + 2x2 Pixel-Unshuffle 4x compression + LayerNorm-MLP + multimodal step)
;;
;; Usage:
;;   ./litorch local/examples/vlm/vlm_zoo_demo.scm
;;   ./litorch local/examples/vlm/vlm_zoo_demo.scm --pretrained qwen2.5-vl-3b

(import "modelzoo")
(import "vlm")

(if (and (>= (length *args*) 2) (string=? (car *args*) "--pretrained"))
    (let* ((repo   (cadr *args*))
           (dev    (torch-default-device))
           (dtype  (if (eq? dev 'cpu) 'float32 'bfloat16))
           (bundle (vlm-load repo 'device dev 'dtype dtype))
           (model  (dict-ref bundle 'model)))
      (println "\n--- Loaded pretrained VLM:" repo "on" dev "---")
      (println (model 'summary)))
    (begin
      (torch-manual-seed! 42)
      (println "=====================================================================")
      (println "  LiTorch Model Zoo — Category 3: Multimodal Vision-Language Models")
      (println "=====================================================================")
      (println "Curated VLM presets:" (zoo-list 'vlm))
      (println "(Tip: run with `--pretrained qwen2.5-vl-3b` or `llava-1.5-7b`)\n")

      (define img (tensor-randn '(1 3 32 32)))

      ;; ---- 1. LLaVA ----
      (println "[1/5] LLaVA — CLIP Vision Tower + 2-Layer MLP + <image> Token Splicing")
      (let* ((llava (LLaVAModel (zoo-json-parse-string
                                  "{\"model_type\":\"llava\",\"image_token_index\":31,\"vision_config\":{\"model_type\":\"clip_vision_model\",\"image_size\":32,\"patch_size\":8,\"hidden_size\":24,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"intermediate_size\":48},\"text_config\":{\"model_type\":\"llama\",\"vocab_size\":48,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"intermediate_size\":64}}")))
             (vis   (no-grad (llava 'encode-image img)))
             (prompt '(1 10 31 12 13))                       ; token 31 = <image> placeholder
             (gen   (llava 'generate img prompt 'max-new-tokens 8 'temperature 0.0)))
        (println "  " (llava 'summary))
        (println "  Visual prefix tokens:" (vis 'shape) "(16 patches spliced at token 31)")
        (println "  KV-cached image+text generation:" gen "\n"))

      ;; ---- 2. Qwen2.5-VL ----
      (println "[2/5] Qwen2.5-VL — 2D-RoPE ViT + 2x2 Spatial Patch Merger (4x Compression)")
      (let* ((qvl (Qwen2VLModel (zoo-json-parse-string
                                  "{\"model_type\":\"qwen2_5_vl\",\"vision_config\":{\"patch_size\":8,\"spatial_merge_size\":2,\"hidden_size\":24,\"depth\":2,\"num_heads\":4,\"intermediate_size\":48},\"text_config\":{\"model_type\":\"qwen2\",\"vocab_size\":48,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"intermediate_size\":64}}")))
             (vis (no-grad (qvl 'encode-image img)))
             (gen (qvl 'generate img '(1 5 6 7) 'max-new-tokens 8 'temperature 0.7 'top-k 16)))
        (println "  " (qvl 'summary))
        (println "  Merged visual tokens (16 -> 4 via 2x2 merger):" (vis 'shape))
        (println "  Multimodal sampled generation:" gen "\n"))

      ;; ---- 3. PaliGemma ----
      (println "[3/5] PaliGemma — SigLIP Vision Encoder + Linear Projector + Gemma 2")
      (let* ((pg  (PaliGemmaModel (zoo-json-parse-string
                                    "{\"model_type\":\"paligemma\",\"vision_config\":{\"image_size\":32,\"patch_size\":8,\"hidden_size\":24,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"intermediate_size\":48},\"text_config\":{\"model_type\":\"gemma2\",\"vocab_size\":48,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"intermediate_size\":64}}")))
             (lg  (no-grad (pg img (tensor '((1 4 8)) 'dtype 'int64))))
             (gen (pg 'generate img '(1 4 8) 'max-new-tokens 6 'temperature 0.0)))
        (println "  " (pg 'summary))
        (println "  Multimodal logits shape (16 vis + 3 txt = 19):" (lg 'shape))
        (println "  PaliGemma greedy answer tokens:" gen "\n"))

      ;; ---- 4. InternVL (Pixel-Unshuffle + Multimodal Fine-Tuning Step) ----
      (println "[4/5] InternVL — 2x2 Pixel-Unshuffle + End-to-End Projector Fine-Tuning")
      (let* ((ivl (InternVLModel (zoo-json-parse-string
                                   "{\"model_type\":\"internvl_chat\",\"downsample_factor\":2,\"vision_config\":{\"image_size\":32,\"patch_size\":8,\"hidden_size\":24,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"intermediate_size\":48},\"llm_config\":{\"model_type\":\"llama\",\"vocab_size\":48,\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"intermediate_size\":64}}")))
             (opt (optim-adam (ivl 'parameters) 0.01))
             (txt (tensor '((2 5 8 11)) 'dtype 'int64))
             (tgt (tensor '((5 8 11 14)) 'dtype 'int64)))
        (println "  " (ivl 'summary))
        (println "  Pixel-unshuffled visual tokens:" ((no-grad (ivl 'encode-image img)) 'shape))
        (for (step 1 3)
          (opt 'zero-grad!)
          ;; Predict next text tokens conditioned on 4 visual prefix tokens (slice last 4 logits)
          (let* ((logits (ivl img txt))
                 (t-lg   (logits 'narrow 1 4 4))
                 (loss   (nn-cross-entropy (t-lg 'reshape '(4 48)) (tgt 'reshape '(4)))))
            (loss 'backward!)
            (opt 'step!)
            (println (format "  Step ~a | InternVL multimodal CE loss = ~a" step (loss 'item)))))
        (newline))

      ;; ---- 5. Meta Muse Glimmer (Perception ViT + 2x2 Merge + GELU Adapter + SWA/NoPE Decoder) ----
      (println "[5/5] Meta Muse Glimmer — Perception ViT + GELU Adapter + 3:1 SWA/NoPE Decoder")
      (let* ((mg  (MuseGlimmerModel (zoo-json-parse-string
                                      "{\"model_type\":\"muse_glimmer\",\"image_token_id\":31,\"projector_hidden_size\":32,\"vision_config\":{\"patch_size\":8,\"merge_size\":2,\"hidden_size\":24,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"intermediate_size\":48},\"text_config\":{\"model_type\":\"muse_glimmer_text\",\"vocab_size\":48,\"hidden_size\":32,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":8,\"intermediate_size\":64,\"sliding_window\":4,\"output_multiplier\":0.196116,\"final_logit_softcapping\":20.0,\"layer_types\":[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"full_attention\"],\"layer_rope_theta\":[500000.0,500000.0,500000.0,0]}}")))
             (vis (no-grad (mg 'encode-image img)))
             (gen (mg 'generate img '(1 31 5 6) 'max-new-tokens 6 'temperature 0.0)))
        (println "  " (mg 'summary))
        (println "  Projected visual tokens (2x2 merge -> 4):" (vis 'shape))
        (println "  Muse Glimmer KV-cached multimodal generation:" gen))

      (println "\n=== vlm_zoo_demo.scm finished ===")))
