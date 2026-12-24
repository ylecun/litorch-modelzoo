;; ============================================================================
;; examples/llm_zoo_demo.scm — LLMs, Sparse MoE, DeepSeek MLA & Mamba S6 Demo
;; ============================================================================
;;
;; Demonstrates every language model family in `packages/llm`:
;;   1. Gemma 3     (GeGLU, 1+w RMSNorm, logit softcapping, local/global SWA RoPE)
;;   2. DeepSeek-V3 (Multi-Head Latent Attention MLA + Shared & Routed Sparse MoE)
;;   3. Qwen3-MoE   (Top-k Sparse MoE + QK-RMSNorm + auxiliary load-balancing loss)
;;   4. Mamba S6    (Selective State-Space Model: O(1) recurrent decode + fine-tuning)
;;
;; Usage:
;;   ./litorch local/examples/llm/llm_zoo_demo.scm
;;   ./litorch local/examples/llm/llm_zoo_demo.scm --pretrained qwen3-0.6b

(import "modelzoo")
(import "llm")

(define (run-pretrained repo)
  (let* ((dev    (torch-default-device))
         (dtype  (if (eq? dev 'cpu) 'float32 'bfloat16))
         (bundle (llm-load repo 'device dev 'dtype dtype))
         (model  (dict-ref bundle 'model))
         (tok    (dict-ref bundle 'tokenizer)))
    (println "\n--- Loaded pretrained LLM:" repo "on" dev "---")
    (println (model 'summary))
    (when tok
      (model 'chat tok
             '((system . "You are a concise AI assistant.")
               (user   . "Give three bullet points on why Lisp + PyTorch is great for AI research."))
             'max-new-tokens 96 'temperature 0.7 'thinking? #f 'stream? #t))))

(if (and (>= (length *args*) 2) (string=? (car *args*) "--pretrained"))
    (run-pretrained (cadr *args*))
    (begin
      (torch-manual-seed! 42)
      (println "=====================================================================")
      (println "  LiTorch Model Zoo — Category 1: LLMs, Sparse MoE, MLA & Mamba S6")
      (println "=====================================================================")
      (println "Curated LLM presets:" (zoo-list 'llm))
      (println "(Tip: run with `--pretrained qwen3-0.6b` or `gemma-3-1b` for HF weights)\n")

      ;; ---- 1. Gemma 3 (GeGLU, 1+w RMSNorm, Softcap, Alternating Local/Global RoPE) ----
      (println "[1/6] Gemma 3 — GeGLU, (1+w) RMSNorm, Logit Softcap & Local/Global SWA")
      (let* ((cfg (zoo-json-parse-string
                    "{\"model_type\":\"gemma3_text\",\"vocab_size\":64,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":8,\"intermediate_size\":64,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000.0,\"rope_local_base_freq\":10000.0,\"sliding_window\":4,\"attn_logit_softcapping\":50.0,\"final_logit_softcapping\":30.0,\"tie_word_embeddings\":true}"))
             (m   (CausalLM cfg 'device 'cpu 'dtype 'float32))
             (ids (tensor '((1 8 15 22 30)) 'dtype 'int64))
             (lg  (no-grad (m ids)))
             (gen (m 'generate '(1 8 15) 'max-new-tokens 6 'temperature 0.0)))
        (println "  " (m 'summary))
        (println "  Logits shape:" (lg 'shape) "max |logit| (softcap=30):" (((tensor-abs lg) 'max) 'item))
        (println "  Gemma chat template preview:" (llm-format-chat '((user . "Hello Gemma!")) 'template 'gemma))
        (println "  KV-cached greedy generation:" gen "\n"))

      ;; ---- 2. DeepSeek-V3 (Multi-Head Latent Attention + Shared/Routed Sparse MoE) ----
      (println "[2/6] DeepSeek-V3 — Multi-Head Latent Attention (MLA) + Shared/Routed MoE")
      (let* ((cfg (zoo-json-parse-string
                    "{\"model_type\":\"deepseek_v3\",\"vocab_size\":64,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"kv_lora_rank\":8,\"q_lora_rank\":16,\"qk_nope_head_dim\":4,\"qk_rope_head_dim\":4,\"v_head_dim\":8,\"intermediate_size\":64,\"moe_intermediate_size\":32,\"num_experts\":4,\"num_experts_per_tok\":2,\"n_shared_experts\":1,\"first_k_dense_replace\":1,\"tie_word_embeddings\":true}"))
             (m   (CausalLM cfg 'device 'cpu 'dtype 'float32))
             (ids (tensor '((2 5 9 14 21)) 'dtype 'int64))
             (lg  (no-grad (m ids)))
             (gen (m 'generate '(2 5 9) 'max-new-tokens 6 'temperature 0.8 'top-k 16 'top-p 0.9)))
        (println "  " (m 'summary))
        (println "  Logits shape:" (lg 'shape) "| MoE aux load-balance loss:" ((m 'aux-loss) 'item))
        (println "  MLA KV-cached top-k/top-p generation:" gen "\n"))

      ;; ---- 3. Qwen3-MoE (QK-RMSNorm + 6 Experts Top-2 + Auxiliary Balance Loss) ----
      (println "[3/6] Qwen3-MoE — QK-RMSNorm + Sparse Top-2 MoE Training Step")
      (let* ((cfg (zoo-json-parse-string
                    "{\"model_type\":\"qwen3_moe\",\"vocab_size\":64,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":8,\"moe_intermediate_size\":32,\"num_experts\":6,\"num_experts_per_tok\":2,\"tie_word_embeddings\":true}"))
             (m   (CausalLM cfg 'device 'cpu 'dtype 'float32))
             (opt (optim-adam (m 'parameters) 0.01))
             (x   (tensor '((1 4 9 16 25 36)) 'dtype 'int64))
             (y   (tensor '((4 9 16 25 36 1)) 'dtype 'int64)))
        (println "  " (m 'summary))
        (for (step 1 4)
          (opt 'zero-grad!)
          (let* ((logits (m x))
                 (ce     (nn-cross-entropy (logits 'reshape '(6 64)) (y 'reshape '(6))))
                 (aux    (m 'aux-loss))
                 (loss   (+ ce (* aux 0.01))))
            (loss 'backward!)
            (opt 'step!)
            (println (format "  Step ~a | CE=~a | AuxLoss=~a | Total=~a"
                             step (ce 'item) (aux 'item) (loss 'item)))))
        (newline))

      ;; ---- 4. Mamba S6 (Selective State-Space Model + O(1) Recurrent Decoding) ----
      (println "[4/6] Mamba S6 — Selective State-Space Model (Recurrent O(1) Cache + Fine-Tuning)")
      (let* ((cfg (zoo-json-parse-string
                    "{\"model_type\":\"mamba\",\"vocab_size\":64,\"hidden_size\":32,\"num_hidden_layers\":2,\"state_size\":8,\"conv_kernel\":4,\"expand\":2,\"tie_word_embeddings\":true}"))
             (m   (MambaLM cfg 'device 'cpu 'dtype 'float32))
             (opt (optim-adam (m 'parameters) 0.015))
             (x   (tensor '((3 6 9 12 15 18)) 'dtype 'int64))
             (y   (tensor '((6 9 12 15 18 21)) 'dtype 'int64)))
        (println "  " (m 'summary))
        (for (step 1 4)
          (opt 'zero-grad!)
          (let* ((logits (m x))
                 (loss   (nn-cross-entropy (logits 'reshape '(6 64)) (y 'reshape '(6)))))
            (loss 'backward!)
            (opt 'step!)
            (println (format "  Step ~a | Mamba CE loss = ~a" step (loss 'item)))))
        (println "  O(1) recurrent SSM-cached greedy generation:"
                 (m 'generate '(3 6 9) 'max-new-tokens 6 'temperature 0.0) "\n"))

      ;; ---- 5. Meta Muse Glimmer (3:1 SWA/NoPE, Output-Gated Attention, 4-Norm & Softcap) ----
      (println "[5/6] Meta Muse Glimmer — 3:1 SWA/NoPE, Output-Gated Attention & Softcap")
      (let* ((cfg (zoo-json-parse-string
                    "{\"model_type\":\"muse_glimmer_text\",\"vocab_size\":64,\"hidden_size\":32,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":8,\"intermediate_size\":64,\"rms_norm_eps\":1e-5,\"post_norm_eps\":1e-8,\"sliding_window\":4,\"output_multiplier\":0.196116,\"final_logit_softcapping\":20.0,\"layer_types\":[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"full_attention\"],\"layer_rope_theta\":[500000.0,500000.0,500000.0,0],\"rope_parameters\":{\"rope_theta\":500000.0},\"tie_word_embeddings\":false}"))
             (m   (CausalLM cfg 'device 'cpu 'dtype 'float32))
             (gen (m 'generate '(1 5 10 15) 'max-new-tokens 6 'temperature 0.0)))
        (println "  " (m 'summary))
        (println "  Hybrid SWA/NoPE KV-cached generation:" gen "\n"))

      ;; ---- 6. NVIDIA Nemotron-H & Nemotron-3 (Hybrid Mamba-2 + Relu2 MoE + GQA) ----
      (println "[6/6] NVIDIA Nemotron-3 Nano — Hybrid Mamba-2 (M) + Relu2 MoE (E) + GQA (*)")
      (let* ((cfg (zoo-json-parse-string
                    "{\"model_type\":\"nemotron_h\",\"vocab_size\":64,\"hidden_size\":32,\"hybrid_override_pattern\":\"MEM*E\",\"mamba_num_heads\":4,\"mamba_head_dim\":8,\"n_groups\":2,\"ssm_state_size\":8,\"conv_kernel\":4,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":8,\"intermediate_size\":48,\"moe_intermediate_size\":32,\"moe_shared_expert_intermediate_size\":32,\"n_routed_experts\":4,\"num_experts_per_tok\":2,\"routed_scaling_factor\":2.5,\"rope_theta\":10000.0}"))
             (m   (NemotronHModel cfg 'device 'cpu 'dtype 'float32))
             (gen (m 'generate '(2 4 8 16) 'max-new-tokens 6 'temperature 0.0)))
        (println "  " (m 'summary))
        (println "  Hybrid SSM+KV-cached generation:" gen))

      (println "\n=== llm_zoo_demo.scm finished ===")))
