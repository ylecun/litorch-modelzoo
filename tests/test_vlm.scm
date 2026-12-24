;; Automated test suite for `packages/vlm` (LLaVA, Qwen2.5-VL, PaliGemma, InternVL)

(import "vlm")

(define *p* 0)
(define *f* 0)
(define (chk name cond-val)
  (if cond-val
      (setq *p* (+ *p* 1))
      (begin (setq *f* (+ *f* 1))
             (println "  FAIL:" name))))

(println "=== Running test_vlm.scm ===")
(torch-manual-seed! 42)
(define img (tensor-randn '(1 3 32 32)))

;; 1. LLaVA (CLIP + 2-layer MLP projector + Llama with <image> token splicing + KV-cached generate)
(define llava-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"llava\",\"image_token_index\":31,\"vision_config\":{\"model_type\":\"clip_vision_model\",\"image_size\":32,\"patch_size\":8,\"hidden_size\":24,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"intermediate_size\":48},\"text_config\":{\"model_type\":\"llama\",\"vocab_size\":40,\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"intermediate_size\":64}}"))
(define llava (LLaVAModel llava-cfg))
;; Prompt has token 31 (<image>) in the middle -> 16 patch tokens replace token 31 -> total seq = 2 + 16 + 1 = 19
(define p-ids (tensor '((1 2 31 5)) 'dtype 'int64))
(define lv-out (llava img p-ids))
(chk "LLaVA splices 16 image tokens into <image> placeholder -> [1, 19, 40]"
     (equal? (lv-out 'shape) '(1 19 40)))
(((lv-out 'pow 2.0) 'mean) 'backward!)
(chk "LLaVA autograd flows through projector to vision tower"
     (let ((w (field (field (field llava 'projector) 'fc1) 'weight)))
       (and (w 'grad) (> (((tensor-abs (w 'grad)) 'sum) 'item) 0.0))))
(define lv-gen (llava 'generate img '(1 2 31 5) 'max-new-tokens 5 'temperature 0.0))
(chk "LLaVA KV-cached multimodal generate yields 5 tokens" (= (length lv-gen) 5))

;; 2. Qwen2.5-VL (2D-RoPE ViT + 2x2 Spatial Patch Merger -> 4x compression + Qwen2.5 LM)
(define qvl-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"qwen2_5_vl\",\"vision_config\":{\"patch_size\":8,\"spatial_merge_size\":2,\"hidden_size\":24,\"depth\":1,\"num_heads\":4,\"intermediate_size\":48},\"text_config\":{\"model_type\":\"qwen2\",\"vocab_size\":40,\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"intermediate_size\":64}}"))
(define qvl (Qwen2VLModel qvl-cfg))
;; 32x32 / patch 8 = 4x4 = 16 patches -> 2x2 merge -> 4 visual tokens!
(chk "Qwen2.5-VL 2x2 patch merger compresses 16 -> 4 visual tokens"
     (equal? ((no-grad (qvl 'encode-image img)) 'shape) '(1 4 32)))
(define qvl-gen (qvl 'generate img '(1 2 3) 'max-new-tokens 4 'temperature 0.0))
(chk "Qwen2.5-VL multimodal generate yields 4 tokens" (= (length qvl-gen) 4))

;; 3. PaliGemma (SigLIP + Linear projector + Gemma 2 decoder)
(define pg-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"paligemma\",\"vision_config\":{\"image_size\":32,\"patch_size\":8,\"hidden_size\":24,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"intermediate_size\":48},\"text_config\":{\"model_type\":\"gemma2\",\"vocab_size\":40,\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"intermediate_size\":64}}"))
(define pg (PaliGemmaModel pg-cfg))
(define pg-out (no-grad (pg img (tensor '((1 2 3)) 'dtype 'int64))))
(chk "PaliGemma forward logits shape [1, 19, 40]" (equal? (pg-out 'shape) '(1 19 40)))

;; 4. InternVL (ViT + 2x2 Pixel-Unshuffle 4x compression + MLP + CausalLM)
(define ivl-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"internvl_chat\",\"downsample_factor\":2,\"vision_config\":{\"image_size\":32,\"patch_size\":8,\"hidden_size\":24,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"intermediate_size\":48},\"llm_config\":{\"model_type\":\"llama\",\"vocab_size\":40,\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"intermediate_size\":64}}"))
(define ivl (InternVLModel ivl-cfg))
(chk "InternVL 2x2 pixel-unshuffle produces 4 visual tokens [1, 4, 32]"
     (equal? ((no-grad (ivl 'encode-image img)) 'shape) '(1 4 32)))
(chk "InternVL forward logits shape [1, 7, 40]"
     (equal? ((no-grad (ivl img (tensor '((1 2 3)) 'dtype 'int64))) 'shape) '(1 7 40)))

;; 5. Meta Muse Glimmer Multimodal VLM (Perception ViT + 2x2 Merge + GELU Adapter + SWA/NoPE Decoder)
(define mg-vlm-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"muse_glimmer\",\"image_token_id\":31,\"projector_hidden_size\":24,\"vision_config\":{\"patch_size\":8,\"merge_size\":2,\"hidden_size\":24,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"intermediate_size\":48},\"text_config\":{\"model_type\":\"muse_glimmer_text\",\"vocab_size\":40,\"hidden_size\":32,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":8,\"intermediate_size\":64,\"sliding_window\":4,\"output_multiplier\":0.2,\"final_logit_softcapping\":20.0,\"layer_types\":[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"full_attention\"],\"layer_rope_theta\":[500000.0,500000.0,500000.0,0]}}"))
(define mg-vlm (MuseGlimmerModel mg-vlm-cfg))
(chk "MuseGlimmerModel 2x2 merge produces 4 visual tokens [1, 4, 32]"
     (equal? ((no-grad (mg-vlm 'encode-image img)) 'shape) '(1 4 32)))
;; Prompt has <image> token 31 -> 1 + 4 + 2 = 7 tokens
(define mg-out (mg-vlm img (tensor '((1 31 5 6)) 'dtype 'int64)))
(chk "MuseGlimmerModel spliced forward logits shape [1, 7, 40]"
     (equal? (mg-out 'shape) '(1 7 40)))
(((mg-out 'pow 2.0) 'mean) 'backward!)
(chk "MuseGlimmerModel autograd flows through vision_adapter"
     (let ((w (field (field (field mg-vlm 'vision-tower) 'adapter-fc1) 'weight)))
       (and (w 'grad) (> (((tensor-abs (w 'grad)) 'sum) 'item) 0.0))))
(chk "MuseGlimmerModel KV-cached multimodal generate yields 4 tokens"
     (= (length (mg-vlm 'generate img '(1 31 5 6) 'max-new-tokens 4 'temperature 0.0)) 4))

(println (format "test_vlm.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_vlm.scm failed"))
