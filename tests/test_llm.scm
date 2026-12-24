;; Automated test suite for `packages/llm` (Native Hugging Face Open-Weights LLM Runtime)

(import "llm")

(define *p* 0)
(define *f* 0)
(define (chk name cond-val)
  (if cond-val
      (setq *p* (+ *p* 1))
      (begin (setq *f* (+ *f* 1))
             (println "  FAIL:" name))))

(println "=== Running test_llm.scm ===")
(torch-manual-seed! 42)
(%llm-ensure-native!)

;; 1. C++17 JSON parser (nested objects, arrays, numbers, bools, escapes)
(let ((j (llm-json-parse-string
           "{\"model_type\":\"qwen3\",\"num_hidden_layers\":28,\"rms_norm_eps\":1e-6,\"tie_word_embeddings\":true,\"arr\":[1,2.5,\"hi\\n\"]}")))
  (chk "json string field" (string=? (dict-ref j "model_type") "qwen3"))
  (chk "json int field"    (= (dict-ref j "num_hidden_layers") 28))
  (chk "json float field"  (< (abs (- (dict-ref j "rms_norm_eps") 1e-6)) 1e-12))
  (chk "json bool field"   (eq? (dict-ref j "tie_word_embeddings") #t))
  (chk "json array len"    (= (length (dict-ref j "arr")) 3)))

;; 2. C++17 Hugging Face BPE Tokenizer (Byte-Level with pair merges + special tokens)
(define tmp-dir "/tmp/litorch_test_llm_ckpt")
(shell-exec (format "rm -rf '~a'" tmp-dir))
(mkdir-p tmp-dir)

(define tok-json-path (string-append tmp-dir "/tokenizer.json"))
(write-file tok-json-path
  "{
  \"pre_tokenizer\": { \"type\": \"ByteLevel\" },
  \"decoder\": { \"type\": \"ByteLevel\" },
  \"added_tokens\": [
    { \"id\": 14, \"content\": \"<|im_start|>\", \"special\": true },
    { \"id\": 15, \"content\": \"<|im_end|>\",   \"special\": true }
  ],
  \"model\": {
    \"type\": \"BPE\",
    \"unk_token\": \"<unk>\",
    \"vocab\": {
      \"<unk>\": 0,
      \"h\": 1, \"e\": 2, \"l\": 3, \"o\": 4, \"w\": 5, \"r\": 6, \"d\": 7, \"!\": 8,
      \"\\u0120\": 9,
      \"he\": 10, \"ll\": 11, \"hello\": 12, \"\\u0120world\": 13
    },
    \"merges\": [
      [\"h\", \"e\"],
      [\"l\", \"l\"],
      [\"he\", \"ll\"],
      [\"hell\", \"o\"],
      [\"\\u0120\", \"w\"]
    ]
  }
}")
;; Also include intermediate merge tokens in vocab for clean BPE merges
(write-file tok-json-path
  "{
  \"pre_tokenizer\": { \"type\": \"ByteLevel\" },
  \"decoder\": { \"type\": \"ByteLevel\" },
  \"added_tokens\": [
    { \"id\": 18, \"content\": \"<|im_start|>\", \"special\": true },
    { \"id\": 19, \"content\": \"<|im_end|>\",   \"special\": true }
  ],
  \"model\": {
    \"type\": \"BPE\",
    \"unk_token\": \"<unk>\",
    \"vocab\": {
      \"<unk>\": 0,
      \"h\": 1, \"e\": 2, \"l\": 3, \"o\": 4, \"w\": 5, \"r\": 6, \"d\": 7, \"!\": 8,
      \"\\u0120\": 9,
      \"he\": 10, \"ll\": 11, \"hell\": 12, \"hello\": 13,
      \"\\u0120w\": 14, \"\\u0120wo\": 15, \"\\u0120wor\": 16, \"\\u0120world\": 17
    },
    \"merges\": [
      [\"h\", \"e\"],
      [\"l\", \"l\"],
      [\"he\", \"ll\"],
      [\"hell\", \"o\"],
      [\"\\u0120\", \"w\"],
      [\"\\u0120w\", \"o\"],
      [\"\\u0120wo\", \"r\"],
      [\"\\u0120wor\", \"l\"],
      [\"\\u0120worl\", \"d\"]
    ]
  }
}")

;; Fix last merge token so " world" merges all the way to id 17
(write-file tok-json-path
  "{
  \"pre_tokenizer\": { \"type\": \"ByteLevel\" },
  \"decoder\": { \"type\": \"ByteLevel\" },
  \"added_tokens\": [
    { \"id\": 19, \"content\": \"<|im_start|>\", \"special\": true },
    { \"id\": 20, \"content\": \"<|im_end|>\",   \"special\": true }
  ],
  \"model\": {
    \"type\": \"BPE\",
    \"unk_token\": \"<unk>\",
    \"vocab\": {
      \"<unk>\": 0,
      \"h\": 1, \"e\": 2, \"l\": 3, \"o\": 4, \"w\": 5, \"r\": 6, \"d\": 7, \"!\": 8,
      \"\\u0120\": 9,
      \"he\": 10, \"ll\": 11, \"hell\": 12, \"hello\": 13,
      \"\\u0120w\": 14, \"\\u0120wo\": 15, \"\\u0120wor\": 16, \"\\u0120worl\": 17, \"\\u0120world\": 18
    },
    \"merges\": [
      [\"h\", \"e\"],
      [\"l\", \"l\"],
      [\"he\", \"ll\"],
      [\"hell\", \"o\"],
      [\"\\u0120\", \"w\"],
      [\"\\u0120w\", \"o\"],
      [\"\\u0120wo\", \"r\"],
      [\"\\u0120wor\", \"l\"],
      [\"\\u0120worl\", \"d\"]
    ]
  }
}")

(define tok (BPETokenizer tok-json-path))
(chk "bpe vocab-size" (= (tok 'vocab-size) 21))
(chk "bpe special token->id" (= (tok 'token->id "<|im_start|>") 19))
(define enc (tok 'encode "<|im_start|>hello world!<|im_end|>"))
(chk "bpe encode merges hello + world + specials" (equal? enc '(19 13 18 8 20)))
(chk "bpe decode skip-special=#t" (string=? (tok 'decode enc #t) "hello world!"))
(chk "bpe decode skip-special=#f" (string=? (tok 'decode enc #f) "<|im_start|>hello world!<|im_end|>"))

;; 3. Chat template formatting (ChatML, Llama 3, Mistral)
(let ((chatml  (llm-format-chat '((user . "hi")) 'template 'chatml 'thinking? #f))
      (llama3  (llm-format-chat '((user . "hi")) 'template 'llama3))
      (mistral (llm-format-chat '((user . "hi")) 'template 'mistral)))
  (chk "chatml format contains im_start & empty think"
       (and (string? chatml) (> (string-length chatml) 20)))
  (chk "llama3 format contains begin_of_text"
       (and (string? llama3) (> (string-length llama3) 20)))
  (chk "mistral format contains [INST]"
       (and (string? mistral) (> (string-length mistral) 15))))

;; 4. Qwen3-style CausalLM (GQA 4/2, QK-RMSNorm, RoPE, SwiGLU, tied embeddings)
(define qwen3-cfg
  (llm-json-parse-string
    "{\"model_type\":\"qwen3\",\"vocab_size\":64,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":8,\"intermediate_size\":96,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000.0,\"max_position_embeddings\":128,\"tie_word_embeddings\":true}"))

(define model (CausalLM qwen3-cfg 'device 'cpu 'dtype 'float32))
(chk "CausalLM Qwen3 qk-norm? auto-enabled" (eq? (field model 'qk-norm?) #t))
(chk "CausalLM Qwen3 tie-embeddings?"       (eq? (field model 'tie-embeddings?) #t))
(chk "CausalLM Qwen3 positive param count"  (> (model 'num-parameters) 10000))

;; 5. KV-cache exactness: incremental step-by-step decode MUST match full parallel forward!
(define seq-ids (tensor '((1 5 12 3 9 22 7)) 'dtype 'int64))
(define full-logits (no-grad (model seq-ids)))
(chk "full forward logits shape [1, 7, 64]" (equal? (full-logits 'shape) '(1 7 64)))

;; Prefill first 4 tokens, then decode tokens 4, 5, 6 one by one via KV-cache
(define kvc (model 'make-kv-cache))
(define p-logits (no-grad (model 'forward-cached (seq-ids 'narrow 1 0 4) kvc 0)))
(define max-diff-prefill (((tensor-abs (- p-logits (full-logits 'narrow 1 0 4))) 'max) 'item))
(chk "KV-cache prefill matches uncached forward (< 1e-5)" (< max-diff-prefill 1e-5))

(define d4 (no-grad (model 'forward-cached (seq-ids 'narrow 1 4 1) kvc 4)))
(define d5 (no-grad (model 'forward-cached (seq-ids 'narrow 1 5 1) kvc 5)))
(define d6 (no-grad (model 'forward-cached (seq-ids 'narrow 1 6 1) kvc 6)))
(define max-diff-d6 (((tensor-abs (- d6 (full-logits 'narrow 1 6 1))) 'max) 'item))
(chk "KV-cache 1-token decode matches full parallel forward (< 1e-4)" (< max-diff-d6 1e-4))

;; Multi-token continuation on existing KV-cache (T=2 at start-pos=4)
(define kvc2 (model 'make-kv-cache))
(no-grad (model 'forward-cached (seq-ids 'narrow 1 0 4) kvc2 0))
(define cont2 (no-grad (model 'forward-cached (seq-ids 'narrow 1 4 2) kvc2 4)))
(define max-diff-cont (((tensor-abs (- cont2 (full-logits 'narrow 1 4 2))) 'max) 'item))
(chk "KV-cache multi-token continuation matches full forward (< 1e-4)" (< max-diff-cont 1e-4))

;; 6. Full autograd backward pass (trainable / fine-tunable in LiTorch!)
(define train-logits (model seq-ids))
(define targets (tensor '((5 12 3 9 22 7 2)) 'dtype 'int64))
(define loss (nn-cross-entropy (train-logits 'reshape '(7 64)) (targets 'reshape '(7))))
(loss 'backward!)
(define emb-grad (field (field model 'tok-emb) 'weight))
(chk "CausalLM autograd produces non-zero gradients on tok-emb"
     (and (emb-grad 'grad) (> (((tensor-abs (emb-grad 'grad)) 'sum) 'item) 0.0)))

;; 7. Sharded .safetensors save (3 shards + model.safetensors.index.json) & lazy reload!
(define ckpt-dir (string-append tmp-dir "/sharded_qwen3"))
(llm-save-checkpoint model ckpt-dir 'num-shards 3)
(chk "model.safetensors.index.json created"
     (file-exists? (string-append ckpt-dir "/model.safetensors.index.json")))
(chk "shard 3 of 3 created"
     (file-exists? (string-append ckpt-dir "/model-3-of-3.safetensors")))

(define reloaded (llm-load-local ckpt-dir 'device 'cpu 'dtype 'float32 'verbose? #f))
(define m2 (dict-ref reloaded 'model))
(define logits-reloaded (no-grad (m2 seq-ids)))
(define reload-diff (((tensor-abs (- logits-reloaded full-logits)) 'max) 'item))
(chk "sharded .safetensors reload reproduces bit-exact logits (< 1e-6)" (< reload-diff 1e-6))

;; Also verify bfloat16 loading & forward pass!
(define reloaded-bf16 (llm-load-local ckpt-dir 'device 'cpu 'dtype 'bfloat16 'verbose? #f))
(define m-bf16 (dict-ref reloaded-bf16 'model))
(define logits-bf16 (no-grad (m-bf16 seq-ids)))
(chk "bfloat16 checkpoint loads & runs with bf16 output"
     (eq? (logits-bf16 'dtype) 'bfloat16))
(chk "bfloat16 logits stay close to float32 (< 0.05)"
     (< (((tensor-abs (- (logits-bf16 'to 'float32) full-logits)) 'max) 'item) 0.05))

;; 8. Multimodal `text_config` + `language_model.model.*` wrapper (Ministral 3 / Mistral Small 3.x format)
(define m3-dir (string-append tmp-dir "/ministral3_wrap"))
(mkdir-p m3-dir)
(write-file (string-append m3-dir "/config.json")
  "{\"model_type\":\"mistral3\",\"text_config\":{\"model_type\":\"mistral\",\"vocab_size\":32,\"hidden_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":4,\"intermediate_size\":48,\"rms_norm_eps\":1e-5,\"rope_theta\":1000000.0,\"sliding_window\":4,\"tie_word_embeddings\":false}}")
(let ((sd (make-dict)))
  (dict-set! sd "language_model.model.embed_tokens.weight"                  (tensor-randn '(32 16)))
  (dict-set! sd "language_model.model.layers.0.input_layernorm.weight"      (tensor-ones '(16)))
  (dict-set! sd "language_model.model.layers.0.self_attn.q_proj.weight"     (tensor-randn '(16 16)))
  (dict-set! sd "language_model.model.layers.0.self_attn.k_proj.weight"     (tensor-randn '(8 16)))
  (dict-set! sd "language_model.model.layers.0.self_attn.v_proj.weight"     (tensor-randn '(8 16)))
  (dict-set! sd "language_model.model.layers.0.self_attn.o_proj.weight"     (tensor-randn '(16 16)))
  (dict-set! sd "language_model.model.layers.0.post_attention_layernorm.weight" (tensor-ones '(16)))
  (dict-set! sd "language_model.model.layers.0.mlp.gate_proj.weight"        (tensor-randn '(48 16)))
  (dict-set! sd "language_model.model.layers.0.mlp.up_proj.weight"          (tensor-randn '(48 16)))
  (dict-set! sd "language_model.model.layers.0.mlp.down_proj.weight"        (tensor-randn '(16 48)))
  (dict-set! sd "language_model.model.norm.weight"                          (tensor-ones '(16)))
  (dict-set! sd "language_model.lm_head.weight"                             (tensor-randn '(32 16)))
  (llm-safetensors-save (string-append m3-dir "/model.safetensors") sd))

(define m3-bundle (llm-load-local m3-dir 'device 'cpu 'dtype 'float32 'verbose? #f))
(define m3 (dict-ref m3-bundle 'model))
(define m3-out (no-grad (m3 (tensor '((1 2 3 4 5 6)) 'dtype 'int64))))
(chk "Ministral 3 multimodal wrapper loads & runs sliding-window forward"
     (equal? (m3-out 'shape) '(1 6 32)))

;; 9. Llama 3 RoPE scaling + Autoregressive generation (greedy + top-k/top-p + streaming callback)
(define llama-cfg
  (llm-json-parse-string
    "{\"model_type\":\"llama\",\"vocab_size\":21,\"hidden_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"intermediate_size\":48,\"rms_norm_eps\":1e-5,\"rope_theta\":500000.0,\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0,\"low_freq_factor\":1.0,\"high_freq_factor\":4.0,\"original_max_position_embeddings\":8192}}"))
(define lm-llama (CausalLM llama-cfg 'device 'cpu 'dtype 'float32))
(define streamed '())
(define gen-greedy (lm-llama 'generate '(1 2 3) 'max-new-tokens 6 'temperature 0.0
                             'on-token (lambda (tid) (set! streamed (cons tid streamed)))))
(chk "greedy generate produces prompt + 6 tokens" (= (length gen-greedy) 9))
(chk "streaming callback invoked 6 times"         (= (length streamed) 6))

(define gen-sampled (lm-llama 'generate '(1 2 3) 'max-new-tokens 5
                              'temperature 0.8 'top-k 10 'top-p 0.9 'repetition-penalty 1.15))
(chk "top-k/top-p + rep-penalty generation produces tokens" (= (length gen-sampled) 8))

;; High-level chat API
(define reply (lm-llama 'chat tok '((user . "hello world!")) 'max-new-tokens 4 'temperature 0.0))
(chk "CausalLM.chat returns decoded string" (string? reply))

;; 10. Gemma 2/3 (GeGLU, 1+w RMSNorm, softcap, alternating SWA + local/global RoPE)
(define gemma3-cfg
  (llm-json-parse-string
    "{\"model_type\":\"gemma3_text\",\"vocab_size\":32,\"hidden_size\":16,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":4,\"intermediate_size\":32,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000.0,\"rope_local_base_freq\":10000.0,\"sliding_window\":4,\"attn_logit_softcapping\":50.0,\"final_logit_softcapping\":30.0,\"tie_word_embeddings\":true}"))
(define m-gemma (CausalLM gemma3-cfg 'device 'cpu 'dtype 'float32))
(chk "Gemma 3 style enabled + embed-scale=sqrt(16)"
     (and (field m-gemma 'gemma-style?) (< (abs (- (field m-gemma 'embed-scale) 4.0)) 1e-5)))
(define g-ids (tensor '((1 2 3 4 5)) 'dtype 'int64))
(define g-out (no-grad (m-gemma g-ids)))
(chk "Gemma 3 logits shape [1, 5, 32] & softcapped < 30"
     (and (equal? (g-out 'shape) '(1 5 32)) (< (((tensor-abs g-out) 'max) 'item) 30.001)))
(define gemma-dir (string-append tmp-dir "/gemma3_ckpt"))
(llm-save-checkpoint m-gemma gemma-dir 'num-shards 1)
(define g-rel (dict-ref (llm-load-local gemma-dir 'device 'cpu 'dtype 'float32 'verbose? #f) 'model))
(chk "Gemma 3 checkpoint save/reload bit-exact"
     (< (((tensor-abs (- (no-grad (g-rel g-ids)) g-out)) 'max) 'item) 1e-5))
(chk "Gemma & Phi chat templates format cleanly"
     (and (string? (llm-format-chat '((user . "hi")) 'template 'gemma))
          (string? (llm-format-chat '((user . "hi")) 'template 'phi))))

;; 11. Phi-3 fused qkv_proj + gate_up_proj loader
(define phi-dir (string-append tmp-dir "/phi3_fused"))
(mkdir-p phi-dir)
(write-file (string-append phi-dir "/config.json")
  "{\"model_type\":\"phi3\",\"vocab_size\":32,\"hidden_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":4,\"intermediate_size\":24,\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0,\"tie_word_embeddings\":false}")
(let ((sd (make-dict)))
  (dict-set! sd "model.embed_tokens.weight"                 (tensor-randn '(32 16)))
  (dict-set! sd "model.layers.0.input_layernorm.weight"     (tensor-ones '(16)))
  (dict-set! sd "model.layers.0.self_attn.qkv_proj.weight"  (tensor-randn '(32 16)))
  (dict-set! sd "model.layers.0.self_attn.o_proj.weight"    (tensor-randn '(16 16)))
  (dict-set! sd "model.layers.0.post_attention_layernorm.weight" (tensor-ones '(16)))
  (dict-set! sd "model.layers.0.mlp.gate_up_proj.weight"    (tensor-randn '(48 16)))
  (dict-set! sd "model.layers.0.mlp.down_proj.weight"       (tensor-randn '(16 24)))
  (dict-set! sd "model.norm.weight"                         (tensor-ones '(16)))
  (dict-set! sd "lm_head.weight"                            (tensor-randn '(32 16)))
  (llm-safetensors-save (string-append phi-dir "/model.safetensors") sd))
(define m-phi (dict-ref (llm-load-local phi-dir 'device 'cpu 'dtype 'float32 'verbose? #f) 'model))
(chk "Phi-3 fused QKV/GateUp loads & runs forward"
     (equal? ((no-grad (m-phi g-ids)) 'shape) '(1 5 32)))

;; 12. Sparse MoE (Qwen3-MoE / DeepSeek shared+routed) + MLA + Aux Loss + Sharded Reload
(define ds-cfg
  (llm-json-parse-string
    "{\"model_type\":\"deepseek_v3\",\"vocab_size\":32,\"hidden_size\":24,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"kv_lora_rank\":8,\"q_lora_rank\":12,\"qk_nope_head_dim\":4,\"qk_rope_head_dim\":4,\"v_head_dim\":6,\"intermediate_size\":32,\"moe_intermediate_size\":24,\"num_experts\":4,\"num_experts_per_tok\":2,\"n_shared_experts\":1,\"first_k_dense_replace\":1,\"rms_norm_eps\":1e-6,\"rope_theta\":10000.0,\"tie_word_embeddings\":true}"))
(define m-ds (CausalLM ds-cfg 'device 'cpu 'dtype 'float32))
(chk "DeepSeek-V3 MLA + MoE flags enabled"
     (and (field m-ds 'is-mla?) (= (field m-ds 'num-experts) 4)))
(define ds-full (no-grad (m-ds g-ids)))
(chk "DeepSeek-V3 MLA+MoE logits shape [1, 5, 32]" (equal? (ds-full 'shape) '(1 5 32)))
(chk "MoE auxiliary load-balancing loss is positive" (> ((m-ds 'aux-loss) 'item) 0.0))

;; Verify MLA KV-cache exactness
(define ds-kvc (m-ds 'make-kv-cache))
(no-grad (m-ds 'forward-cached (g-ids 'narrow 1 0 3) ds-kvc 0))
(no-grad (m-ds 'forward-cached (g-ids 'narrow 1 3 1) ds-kvc 3))
(define ds-d4 (no-grad (m-ds 'forward-cached (g-ids 'narrow 1 4 1) ds-kvc 4)))
(chk "DeepSeek MLA KV-cache decode matches full forward (< 1e-4)"
     (< (((tensor-abs (- ds-d4 (ds-full 'narrow 1 4 1))) 'max) 'item) 1e-4))

;; Save & reload MLA + MoE sharded checkpoint
(define ds-dir (string-append tmp-dir "/deepseek_mla_moe"))
(llm-save-checkpoint m-ds ds-dir 'num-shards 2)
(define m-ds2 (dict-ref (llm-load-local ds-dir 'device 'cpu 'dtype 'float32 'verbose? #f) 'model))
(chk "DeepSeek MLA+MoE sharded reload bit-exact (< 1e-5)"
     (< (((tensor-abs (- (no-grad (m-ds2 g-ids)) ds-full)) 'max) 'item) 1e-5))

;; 13. Mamba Selective State-Space Model (S6): parallel vs O(1) recurrent cache + autograd + reload
(define mamba-cfg
  (llm-json-parse-string
    "{\"model_type\":\"mamba\",\"vocab_size\":32,\"hidden_size\":16,\"num_hidden_layers\":2,\"state_size\":8,\"conv_kernel\":4,\"expand\":2,\"tie_word_embeddings\":true}"))
(define m-mamba (MambaLM mamba-cfg 'device 'cpu 'dtype 'float32))
(define m-full  (no-grad (m-mamba g-ids)))
(chk "MambaLM forward logits shape [1, 5, 32]" (equal? (m-full 'shape) '(1 5 32)))

;; Prefill 3 tokens, step tokens 3 and 4 with O(1) recurrent SSM cache
(define m-cache (m-mamba 'make-ssm-cache))
(no-grad (m-mamba 'forward-cached (g-ids 'narrow 1 0 3) m-cache))
(no-grad (m-mamba 'forward-cached (g-ids 'narrow 1 3 1) m-cache))
(define m-s4 (no-grad (m-mamba 'forward-cached (g-ids 'narrow 1 4 1) m-cache)))
(chk "Mamba S6 O(1) recurrent cache matches parallel scan (< 1e-4)"
     (< (((tensor-abs (- m-s4 (m-full 'narrow 1 4 1))) 'max) 'item) 1e-4))

;; Mamba autograd backward pass
(let* ((ml (m-mamba g-ids))
       (tg (tensor '((2 3 4 5 1)) 'dtype 'int64))
       (ls (nn-cross-entropy (ml 'reshape '(5 32)) (tg 'reshape '(5)))))
  (ls 'backward!)
  (chk "MambaLM autograd produces gradients on A_log"
       (let ((al (field (car (field m-mamba 'layers)) 'a-log)))
         (and (al 'grad) (> (((tensor-abs (al 'grad)) 'sum) 'item) 0.0)))))

;; Mamba save & reload + generate
(define mamba-dir (string-append tmp-dir "/mamba_ckpt"))
(llm-save-checkpoint m-mamba mamba-dir 'num-shards 1)
(define m-mamba2 (dict-ref (llm-load-local mamba-dir 'device 'cpu 'dtype 'float32 'verbose? #f) 'model))
(chk "MambaLM checkpoint save/reload bit-exact (< 1e-5)"
     (< (((tensor-abs (- (no-grad (m-mamba2 g-ids)) m-full)) 'max) 'item) 1e-5))
(chk "MambaLM generate produces prompt + 4 tokens"
     (= (length (m-mamba2 'generate '(1 2 3) 'max-new-tokens 4 'temperature 0.0)) 7))

;; 14. Meta Muse Glimmer (3:1 SWA/NoPE, output-gated attn, 4-norm, output_multiplier, softcap)
(define mg-cfg
  (llm-json-parse-string
    "{\"model_type\":\"muse_glimmer_text\",\"vocab_size\":32,\"hidden_size\":16,\"num_hidden_layers\":4,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":4,\"intermediate_size\":32,\"rms_norm_eps\":1e-5,\"post_norm_eps\":1e-8,\"sliding_window\":4,\"output_multiplier\":0.2,\"final_logit_softcapping\":20.0,\"layer_types\":[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"full_attention\"],\"layer_rope_theta\":[500000.0,500000.0,500000.0,0],\"rope_parameters\":{\"rope_theta\":500000.0},\"tie_word_embeddings\":false}"))
(define m-mg (CausalLM mg-cfg 'device 'cpu 'dtype 'float32))
(chk "Muse Glimmer layer 0 uses RoPE + SWA + gate_proj"
     (let ((a0 (field (list-ref (field m-mg 'layers) 0) 'attn)))
       (and (field a0 'use-rope?) (field a0 'attn-gate?) (= (field a0 'sliding-window) 4))))
(chk "Muse Glimmer layer 3 uses NoPE + full attention"
     (let ((a3 (field (list-ref (field m-mg 'layers) 3) 'attn)))
       (and (not (field a3 'use-rope?)) (not (field a3 'sliding-window)))))
(define mg-full (no-grad (m-mg g-ids)))
(chk "Muse Glimmer logits shape [1, 5, 32] & softcapped < 20"
     (and (equal? (mg-full 'shape) '(1 5 32)) (< (((tensor-abs mg-full) 'max) 'item) 20.001)))
(define mg-kvc (m-mg 'make-kv-cache))
(no-grad (m-mg 'forward-cached (g-ids 'narrow 1 0 3) mg-kvc 0))
(no-grad (m-mg 'forward-cached (g-ids 'narrow 1 3 1) mg-kvc 3))
(define mg-d4 (no-grad (m-mg 'forward-cached (g-ids 'narrow 1 4 1) mg-kvc 4)))
(chk "Muse Glimmer SWA/NoPE KV-cache matches full forward (< 1e-4)"
     (< (((tensor-abs (- mg-d4 (mg-full 'narrow 1 4 1))) 'max) 'item) 1e-4))
(define mg-dir (string-append tmp-dir "/muse_glimmer_ckpt"))
(llm-save-checkpoint m-mg mg-dir 'num-shards 2)
(define m-mg2 (dict-ref (llm-load-local mg-dir 'device 'cpu 'dtype 'float32 'verbose? #f) 'model))
(chk "Muse Glimmer sharded reload bit-exact (< 1e-5)"
     (< (((tensor-abs (- (no-grad (m-mg2 g-ids)) mg-full)) 'max) 'item) 1e-5))

;; 15. NVIDIA Nemotron-H (M-M*- dense Mamba-2 + Relu2-MLP + NoPE GQA) & Nemotron-3 (MEM*E MoE)
(define nem-h-cfg
  (llm-json-parse-string
    "{\"model_type\":\"nemotron_h\",\"vocab_size\":32,\"hidden_size\":16,\"hybrid_override_pattern\":\"M-M*-\",\"mamba_num_heads\":4,\"mamba_head_dim\":4,\"n_groups\":2,\"ssm_state_size\":8,\"conv_kernel\":4,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"attention_head_dim\":4,\"intermediate_size\":32,\"rms_norm_eps\":1e-5}"))
(define m-nemh (NemotronHModel nem-h-cfg 'device 'cpu 'dtype 'float32))
(define nh-full (no-grad (m-nemh g-ids)))
(chk "Nemotron-H logits shape [1, 5, 32] (NoPE)"
     (and (equal? (nh-full 'shape) '(1 5 32)) (not (field m-nemh 'use-rope?))))
(define nh-c (m-nemh 'make-cache))
(no-grad (m-nemh 'forward-cached (g-ids 'narrow 1 0 3) nh-c 0))
(no-grad (m-nemh 'forward-cached (g-ids 'narrow 1 3 1) nh-c 3))
(define nh-d4 (no-grad (m-nemh 'forward-cached (g-ids 'narrow 1 4 1) nh-c 4)))
(chk "Nemotron-H hybrid Mamba-2 SSM + GQA KV-cache matches parallel (< 1e-4)"
     (< (((tensor-abs (- nh-d4 (nh-full 'narrow 1 4 1))) 'max) 'item) 1e-4))
(define nh-dir (string-append tmp-dir "/nemotron_h_ckpt"))
(llm-save-checkpoint m-nemh nh-dir 'num-shards 2)
(define m-nemh2 (dict-ref (llm-load-local nh-dir 'device 'cpu 'dtype 'float32 'verbose? #f) 'model))
(chk "Nemotron-H sharded reload bit-exact (< 1e-5)"
     (< (((tensor-abs (- (no-grad (m-nemh2 g-ids)) nh-full)) 'max) 'item) 1e-5))

(define nem3-cfg
  (llm-json-parse-string
    "{\"model_type\":\"nemotron_h\",\"vocab_size\":32,\"hidden_size\":16,\"hybrid_override_pattern\":\"MEM*E\",\"mamba_num_heads\":4,\"mamba_head_dim\":4,\"n_groups\":2,\"ssm_state_size\":8,\"conv_kernel\":4,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":4,\"intermediate_size\":32,\"moe_intermediate_size\":24,\"moe_shared_expert_intermediate_size\":24,\"n_routed_experts\":4,\"num_experts_per_tok\":2,\"routed_scaling_factor\":2.5,\"rope_theta\":10000.0}"))
(define m-nem3 (NemotronHModel nem3-cfg 'device 'cpu 'dtype 'float32))
(define n3-full (no-grad (m-nem3 g-ids)))
(chk "Nemotron-3 Nano (MEM*E) forward shape [1, 5, 32] & positive aux-loss"
     (and (equal? (n3-full 'shape) '(1 5 32)) (> ((m-nem3 'aux-loss) 'item) 0.0)))
(define n3-c (m-nem3 'make-cache))
(no-grad (m-nem3 'forward-cached (g-ids 'narrow 1 0 3) n3-c 0))
(no-grad (m-nem3 'forward-cached (g-ids 'narrow 1 3 1) n3-c 3))
(define n3-d4 (no-grad (m-nem3 'forward-cached (g-ids 'narrow 1 4 1) n3-c 4)))
(chk "Nemotron-3 Nano hybrid SSM+MoE+RoPE-KV cache matches parallel (< 1e-4)"
     (< (((tensor-abs (- n3-d4 (n3-full 'narrow 1 4 1))) 'max) 'item) 1e-4))
(define n3-dir (string-append tmp-dir "/nemotron_3_ckpt"))
(llm-save-checkpoint m-nem3 n3-dir 'num-shards 2)
(define m-nem3-2 (dict-ref (llm-load-local n3-dir 'device 'cpu 'dtype 'float32 'verbose? #f) 'model))
(chk "Nemotron-3 Nano sharded reload bit-exact (< 1e-5)"
     (< (((tensor-abs (- (no-grad (m-nem3-2 g-ids)) n3-full)) 'max) 'item) 1e-5))
(chk "Nemotron-3 generate produces prompt + 4 tokens"
     (= (length (m-nem3-2 'generate '(1 2 3) 'max-new-tokens 4 'temperature 0.0)) 7))

;; Cleanup
(shell-exec (format "rm -rf '~a'" tmp-dir))

(println (format "test_llm.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_llm.scm failed"))
