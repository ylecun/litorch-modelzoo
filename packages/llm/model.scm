;; ============================================================================
;; packages/llm/model.scm — Modern Decoder-Only LLMs, MoE, MLA & Mamba SSM
;; ============================================================================
;;
;; Implements a unified open-weights language model runtime as `lib/nnlib` `Module`s:
;;   - Dense Transformers : Llama 3, Qwen2/2.5, Qwen3, Mistral/Ministral 3, SmolLM2,
;;                          Gemma 2 / Gemma 3 (GeGLU, 1+w RMSNorm, softcap, alternating SWA),
;;                          Phi-3 / Phi-4 (LongRoPE, fused QKV/GateUp loader)
;;   - Sparse MoE         : `SparseMoEMLP` (Qwen3-MoE, Mixtral, DeepSeek-V3, GPT-OSS)
;;                          with top-k routing, optional shared experts & aux balance loss
;;   - DeepSeek MLA       : `MLAAttention` (Multi-Head Latent Attention with compressed KV/Q
;;                          latent projections & decoupled RoPE)
;;   - State-Space Models : `MambaBlock` & `MambaLM` (Selective Scan S6 with O(1) recurrent cache)

;; Backwards-compatible aliases to shared `modelzoo` lazy primitives
(define LLMRMSNorm   ZooRMSNorm)
(define LLMLinear    ZooLinear)
(define LLMEmbedding ZooEmbedding)
(define RoPECache    ZooRoPECache)

(define %llm-rotate-half zoo-rotate-half)
(define %llm-apply-rope  zoo-apply-rope)

;; -------------------- 1. Attention Helpers & GQA --------------------

(define (%llm-repeat-kv x n-rep)
  (if (= n-rep 1)
      x
      (let* ((B  (x 'size 0))
             (kv (x 'size 1))
             (S  (x 'size 2))
             (D  (x 'size 3)))
        ((((x 'unsqueeze 2) 'expand (list B kv n-rep S D)) 'contiguous)
         'reshape (list B (* kv n-rep) S D)))))

(define (%llm-make-causal-mask T S start-pos sliding-window dev dtype)
  (let* ((rows   (tensor-arange start-pos (+ start-pos T) 'dtype 'int64 'device dev))
         (cols   (tensor-arange 0 S 'dtype 'int64 'device dev))
         (r2     (rows 'reshape (list T 1)))
         (c2     (cols 'reshape (list 1 S)))
         (allow  (tensor-le c2 r2))
         (allow2 (if (and sliding-window (> sliding-window 0))
                     (tensor-logical-and allow (tensor-gt c2 (- r2 sliding-window)))
                     allow))
         (zeros  (tensor-zeros (list T S) 'dtype dtype 'device dev))
         (neginf (tensor-full (list T S) -1e9 'dtype dtype 'device dev)))
    ((tensor-where allow2 zeros neginf) 'reshape (list 1 1 T S))))

(define (%llm-softcap-attention q k v start-pos sliding-window softcap scale)
  ;; Explicit SDPA path supporting Gemma 2 attention logit softcapping: cap * tanh(scores / cap)
  (let* ((T      (q 'size 2))
         (S      (k 'size 2))
         (scores (* (tensor-matmul q (k 'transpose -2 -1)) scale))
         (capped (if (and softcap (> softcap 0.0))
                     (* (nn-tanh (/ scores softcap)) softcap)
                     scores))
         (mask   (if (or (> T 1) (and sliding-window (> sliding-window 0)))
                     (%llm-make-causal-mask T S start-pos sliding-window (q 'device) (q 'dtype))
                     #f))
         (masked (if mask (+ capped mask) capped))
         (probs  ((nn-softmax (masked 'to 'float32) -1) 'to (q 'dtype))))
    (tensor-matmul probs v)))

(define-class GQAAttention (Module)
  "Grouped-Query Self-Attention with optional RoPE (or NoPE for Muse Glimmer / Nemotron-H),
optional QK-RMSNorm (Qwen3 / Gemma 3), optional QKV bias (Qwen2), optional output gate
(`gate_proj` for Muse Glimmer), optional sliding window, optional logit softcapping, and KV-cache."
  (fields hidden-size n-heads n-kv-heads head-dim qkv-bias? qk-norm? use-rope? attn-gate?
          sliding-window attn-softcap attn-scale
          q-proj k-proj v-proj o-proj gate-proj q-norm k-norm)
  (constructor (hsize nh nkv hdim . opts)
    (assert (= (modulo nh nkv) 0) "GQAAttention: num-heads must be divisible by num-kv-heads")
    (let* ((cfg    (%nn-parse-opts opts '((qkv-bias? . #f) (qk-norm? . #f) (use-rope? . #t)
                                          (attn-gate? . #f) (rms-eps . 1e-6)
                                          (gemma-norm? . #f) (sliding-window . #f)
                                          (attn-softcap . #f) (attn-scale . #f)
                                          (device . cpu) (dtype . float32) (lazy? . #f))))
           (dev    (dict-ref cfg 'device 'cpu))
           (dt     (dict-ref cfg 'dtype 'float32))
           (lazy?  (dict-ref cfg 'lazy? #f))
           (qbias  (dict-ref cfg 'qkv-bias? #f))
           (qkn    (dict-ref cfg 'qk-norm? #f))
           (urope? (dict-ref cfg 'use-rope? #t))
           (agate? (dict-ref cfg 'attn-gate? #f))
           (eps    (dict-ref cfg 'rms-eps 1e-6))
           (gnorm? (dict-ref cfg 'gemma-norm? #f))
           (sw     (dict-ref cfg 'sliding-window #f))
           (scap   (dict-ref cfg 'attn-softcap #f))
           (asc    (or (dict-ref cfg 'attn-scale #f) (/ 1.0 (sqrt (* 1.0 hdim))))))
      (setq hidden-size    hsize
            n-heads        nh
            n-kv-heads     nkv
            head-dim       hdim
            qkv-bias?      qbias
            qk-norm?       qkn
            use-rope?      urope?
            attn-gate?     agate?
            sliding-window sw
            attn-softcap   scap
            attn-scale     (* 1.0 asc)
            device         dev
            q-proj    (LLMLinear hsize (* nh hdim)  'bias qbias 'device dev 'dtype dt 'lazy? lazy?)
            k-proj    (LLMLinear hsize (* nkv hdim) 'bias qbias 'device dev 'dtype dt 'lazy? lazy?)
            v-proj    (LLMLinear hsize (* nkv hdim) 'bias qbias 'device dev 'dtype dt 'lazy? lazy?)
            o-proj    (LLMLinear (* nh hdim) hsize  'bias #f    'device dev 'dtype dt 'lazy? lazy?)
            gate-proj (if agate? (LLMLinear hsize (* nh hdim) 'bias #f 'device dev 'dtype dt 'lazy? lazy?) #f)
            q-norm    (if qkn (LLMRMSNorm hdim 'eps eps 'add-unit-offset? gnorm? 'device dev 'dtype dt 'lazy? lazy?) #f)
            k-norm    (if qkn (LLMRMSNorm hdim 'eps eps 'add-unit-offset? gnorm? 'device dev 'dtype dt 'lazy? lazy?) #f))))
  (method (submodules)
    (let ((base (list q-proj k-proj v-proj o-proj)))
      (when gate-proj (set! base (append base (list gate-proj))))
      (when qk-norm?  (set! base (append base (list q-norm k-norm))))
      base))
  (method (forward x cos-t sin-t . rest)
    (let* ((kv-cache  (if (>= (length rest) 1) (car rest) #f))
           (start-pos (if (>= (length rest) 2) (cadr rest) 0))
           (B (x 'size 0))
           (T (x 'size 1))
           (q-raw ((q-proj x) 'reshape (list B T n-heads head-dim)))
           (k-raw ((k-proj x) 'reshape (list B T n-kv-heads head-dim)))
           (v     (((v-proj x) 'reshape (list B T n-kv-heads head-dim)) 'transpose 1 2))
           (q-n   (if q-norm (q-norm q-raw) q-raw))
           (k-n   (if k-norm (k-norm k-raw) k-raw))
           (q-t   (q-n 'transpose 1 2))
           (k-t   (k-n 'transpose 1 2))
           (q     (if (and use-rope? cos-t sin-t) (%llm-apply-rope q-t cos-t sin-t) q-t))
           (k     (if (and use-rope? cos-t sin-t) (%llm-apply-rope k-t cos-t sin-t) k-t)))
      (when kv-cache
        (let ((prev-k (car kv-cache))
              (prev-v (cdr kv-cache)))
          (when prev-k
            (setq k (tensor-cat (list prev-k k) 2)
                  v (tensor-cat (list prev-v v) 2)))
          (set-car! kv-cache k)
          (set-cdr! kv-cache v)))
      (let* ((S      (k 'size 2))
             (n-rep  (quotient n-heads n-kv-heads))
             (k-full (%llm-repeat-kv k n-rep))
             (v-full (%llm-repeat-kv v n-rep))
             (y (cond
                  ((and attn-softcap (> attn-softcap 0.0))
                   (%llm-softcap-attention q k-full v-full start-pos sliding-window attn-softcap attn-scale))
                  ((and (> T 1) (= start-pos 0) (not sliding-window))
                   (nn-scaled-dot-product-attention q k-full v-full #f #t))
                  ((and (= T 1) (or (not sliding-window) (<= S sliding-window)))
                   (nn-scaled-dot-product-attention q k-full v-full #f #f))
                  (else
                   (let ((mask (%llm-make-causal-mask T S start-pos sliding-window (q 'device) (q 'dtype))))
                     (nn-scaled-dot-product-attention q k-full v-full mask #f)))))
             (merged (((y 'transpose 1 2) 'contiguous) 'reshape (list B T (* n-heads head-dim))))
             (gated  (if gate-proj (* merged (nn-sigmoid (gate-proj x))) merged)))
        (o-proj gated)))))

;; -------------------- 2. DeepSeek Multi-Head Latent Attention (MLA) --------------------

(define-class MLAAttention (Module)
  "DeepSeek-V2 / DeepSeek-V3 Multi-Head Latent Attention (MLA):
Compresses KV into a low-rank latent `c_kv` (`kv-lora-rank`) with decoupled RoPE (`qk-rope-head-dim`),
reducing KV-cache memory by 8-16x while supporting full autograd and incremental caching."
  (fields hidden-size n-heads q-lora-rank kv-lora-rank qk-nope-dim qk-rope-dim v-head-dim
          q-proj q-a-proj q-a-norm q-b-proj
          kv-a-proj kv-a-norm kv-b-proj o-proj)
  (constructor (hsize nh kv-rank nope-d rope-d v-d . opts)
    (let* ((cfg    (%nn-parse-opts opts '((q-lora-rank . #f) (rms-eps . 1e-6)
                                          (device . cpu) (dtype . float32) (lazy? . #f))))
           (q-rank (dict-ref cfg 'q-lora-rank #f))
           (eps    (dict-ref cfg 'rms-eps 1e-6))
           (dev    (dict-ref cfg 'device 'cpu))
           (dt     (dict-ref cfg 'dtype 'float32))
           (lazy?  (dict-ref cfg 'lazy? #f))
           (q-hdim (+ nope-d rope-d)))
      (setq hidden-size  hsize
            n-heads      nh
            q-lora-rank  q-rank
            kv-lora-rank kv-rank
            qk-nope-dim  nope-d
            qk-rope-dim  rope-d
            v-head-dim   v-d
            device       dev
            q-proj    (if q-rank #f (LLMLinear hsize (* nh q-hdim) 'bias #f 'device dev 'dtype dt 'lazy? lazy?))
            q-a-proj  (if q-rank (LLMLinear hsize q-rank 'bias #f 'device dev 'dtype dt 'lazy? lazy?) #f)
            q-a-norm  (if q-rank (LLMRMSNorm q-rank 'eps eps 'device dev 'dtype dt 'lazy? lazy?) #f)
            q-b-proj  (if q-rank (LLMLinear q-rank (* nh q-hdim) 'bias #f 'device dev 'dtype dt 'lazy? lazy?) #f)
            kv-a-proj (LLMLinear hsize (+ kv-rank rope-d) 'bias #f 'device dev 'dtype dt 'lazy? lazy?)
            kv-a-norm (LLMRMSNorm kv-rank 'eps eps 'device dev 'dtype dt 'lazy? lazy?)
            kv-b-proj (LLMLinear kv-rank (* nh (+ nope-d v-d)) 'bias #f 'device dev 'dtype dt 'lazy? lazy?)
            o-proj    (LLMLinear (* nh v-d) hsize 'bias #f 'device dev 'dtype dt 'lazy? lazy?))))
  (method (submodules)
    (let ((base (list kv-a-proj kv-a-norm kv-b-proj o-proj)))
      (if q-lora-rank
          (append (list q-a-proj q-a-norm q-b-proj) base)
          (cons q-proj base))))
  (method (forward x cos-t sin-t . rest)
    (let* ((kv-cache  (if (>= (length rest) 1) (car rest) #f))
           (start-pos (if (>= (length rest) 2) (cadr rest) 0))
           (B      (x 'size 0))
           (T      (x 'size 1))
           (q-hdim (+ qk-nope-dim qk-rope-dim))
           (q-flat (if q-lora-rank (q-b-proj (q-a-norm (q-a-proj x))) (q-proj x)))
           (q-all  ((q-flat 'reshape (list B T n-heads q-hdim)) 'transpose 1 2))
           (q-nope (q-all 'narrow -1 0 qk-nope-dim))
           (q-rope (%llm-apply-rope (q-all 'narrow -1 qk-nope-dim qk-rope-dim) cos-t sin-t))
           (q      (tensor-cat (list q-nope q-rope) -1))
           ;; Compressed KV latent + shared RoPE key
           (kv-a   (kv-a-proj x))
           (c-kv   (kv-a-norm (kv-a 'narrow -1 0 kv-lora-rank)))
           (k-pe-0 (((kv-a 'narrow -1 kv-lora-rank qk-rope-dim) 'reshape (list B T 1 qk-rope-dim)) 'transpose 1 2))
           (k-pe   (%llm-apply-rope k-pe-0 cos-t sin-t))
           (kv-b   (((kv-b-proj c-kv) 'reshape (list B T n-heads (+ qk-nope-dim v-head-dim))) 'transpose 1 2))
           (k-nope (kv-b 'narrow -1 0 qk-nope-dim))
           (v      (kv-b 'narrow -1 qk-nope-dim v-head-dim))
           (k      (tensor-cat (list k-nope (k-pe 'expand (list B n-heads T qk-rope-dim))) -1)))
      (when kv-cache
        (let ((prev-k (car kv-cache))
              (prev-v (cdr kv-cache)))
          (when prev-k
            (setq k (tensor-cat (list prev-k k) 2)
                  v (tensor-cat (list prev-v v) 2)))
          (set-car! kv-cache k)
          (set-cdr! kv-cache v)))
      (let* ((S (k 'size 2))
             (y (cond
                  ((and (> T 1) (= start-pos 0))
                   (nn-scaled-dot-product-attention q k v #f #t))
                  ((= T 1)
                   (nn-scaled-dot-product-attention q k v #f #f))
                  (else
                   (let ((mask (%llm-make-causal-mask T S start-pos #f (q 'device) (q 'dtype))))
                     (nn-scaled-dot-product-attention q k v mask #f)))))
             (merged (((y 'transpose 1 2) 'contiguous) 'reshape (list B T (* n-heads v-head-dim)))))
        (o-proj merged)))))

;; -------------------- 3. Dense SwiGLU / GeGLU & Sparse MoE MLP --------------------

(define-class LLMSwiGLU (Module)
  "Gated MLP: `down(act(gate(x)) * up(x))` with `'act 'silu` (SwiGLU, default) or `'gelu` (GeGLU for Gemma 2/3)."
  (fields hidden-size intermediate-size act-kind w-gate w-up w-down)
  (constructor (hsize inter . opts)
    (let* ((cfg   (%nn-parse-opts opts '((act . silu) (device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref cfg 'device 'cpu))
           (dt    (dict-ref cfg 'dtype 'float32))
           (lazy? (dict-ref cfg 'lazy? #f)))
      (setq hidden-size       hsize
            intermediate-size inter
            act-kind          (dict-ref cfg 'act 'silu)
            device            dev
            w-gate (LLMLinear hsize inter 'bias #f 'device dev 'dtype dt 'lazy? lazy?)
            w-up   (LLMLinear hsize inter 'bias #f 'device dev 'dtype dt 'lazy? lazy?)
            w-down (LLMLinear inter hsize 'bias #f 'device dev 'dtype dt 'lazy? lazy?))))
  (method (submodules) (list w-gate w-up w-down))
  (method (forward x)
    (let ((g (if (eq? act-kind 'gelu) (nn-gelu (w-gate x)) (nn-silu (w-gate x)))))
      (w-down (* g (w-up x))))))

(define-class SparseMoEMLP (Module)
  "Sparse Mixture-of-Experts FFN (Qwen3-MoE, Mixtral, DeepSeek-V3, GPT-OSS).
Routes each token to `top-k` of `num-experts` SwiGLU experts via a learned router,
supports optional always-active `shared-expert`, and records Switch-Transformer
auxiliary load-balancing loss in field `last-aux-loss`."
  (fields hidden-size moe-intermediate num-experts top-k norm-topk-prob?
          router experts shared-expert (last-aux-loss #f))
  (constructor (hsize moe-inter n-exp k . opts)
    (let* ((cfg    (%nn-parse-opts opts '((shared-intermediate . #f) (norm-topk-prob? . #t)
                                          (act . silu) (device . cpu) (dtype . float32) (lazy? . #f))))
           (dev    (dict-ref cfg 'device 'cpu))
           (dt     (dict-ref cfg 'dtype 'float32))
           (lazy?  (dict-ref cfg 'lazy? #f))
           (act    (dict-ref cfg 'act 'silu))
           (sh-int (dict-ref cfg 'shared-intermediate #f)))
      (setq hidden-size      hsize
            moe-intermediate moe-inter
            num-experts      n-exp
            top-k            k
            norm-topk-prob?  (dict-ref cfg 'norm-topk-prob? #t)
            device           dev
            router  (LLMLinear hsize n-exp 'bias #f 'device dev 'dtype dt 'lazy? lazy?)
            experts (let lp ((i 0) (acc '()))
                      (if (>= i n-exp)
                          (reverse acc)
                          (lp (+ i 1) (cons (LLMSwiGLU hsize moe-inter 'act act 'device dev 'dtype dt 'lazy? lazy?) acc))))
            shared-expert (if (and sh-int (> sh-int 0))
                              (LLMSwiGLU hsize sh-int 'act act 'device dev 'dtype dt 'lazy? lazy?)
                              #f))))
  (method (submodules)
    (let ((base (cons router experts)))
      (if shared-expert (append base (list shared-expert)) base)))
  (method (forward x)
    ;; x: [B, T, H]
    (let* ((B   (x 'size 0))
           (T   (x 'size 1))
           (H   (x 'size 2))
           (N   (* B T))
           (xf  (x 'reshape (list N H)))
           (r-logits (router xf))                          ; [N, E]
           (r-probs  ((nn-softmax (r-logits 'to 'float32) -1) 'to (x 'dtype)))
           (tk       (r-probs 'topk top-k -1))
           (tk-w0    (car tk))                             ; [N, K]
           (tk-idx   (cadr tk))                            ; [N, K] int64
           (tk-w     (if norm-topk-prob?
                         (/ tk-w0 (+ (tk-w0 'sum -1 #t) 1e-9))
                         tk-w0))
           ;; Compute auxiliary load-balancing loss (E * sum(f_i * P_i))
           (mean-p   ((r-probs 'to 'float32) 'mean 0))     ; [E]
           (out-acc  (tensor-zeros (list N H) 'dtype (x 'dtype) 'device (x 'device)))
           (frac-acc '()))
      ;; Dispatch each expert cleanly (fully autograd-compatible, handles sparse activation)
      (let lp ((e 0) (es experts))
        (when (pair? es)
          (let* ((exp-mod (car es))
                 ;; Mask [N, K] where selected expert == e
                 (mask-k  (tensor-eq tk-idx e))            ; [N, K] bool
                 (w-e     ((* tk-w (mask-k 'to (x 'dtype))) 'sum -1 #t)) ; [N, 1]
                 (hit     ((mask-k 'to 'float32) 'sum)))
            (set! frac-acc (cons (/ (hit 'item) (* 1.0 (max 1 (* N top-k)))) frac-acc))
            (when (> (hit 'item) 0.0)
              (setq out-acc (+ out-acc (* (exp-mod xf) w-e)))))
          (lp (+ e 1) (cdr es))))
      (let ((f-t (tensor (reverse frac-acc) 'dtype 'float32 'device (x 'device))))
        (setq last-aux-loss (* (* 1.0 num-experts) ((* f-t mean-p) 'sum))))
      (let ((routed (out-acc 'reshape (list B T H))))
        (if shared-expert
            (+ routed (shared-expert x))
            routed)))))

;; -------------------- 4. Unified Decoder Block (Dense / Gemma / MoE / MLA) --------------------

(define-class LLMDecoderBlock (Module)
  "Unified Transformer Decoder Block supporting:
- Standard Pre-RMSNorm + GQA + SwiGLU (Llama 3, Qwen2/2.5, Qwen3, Mistral, Phi-3/4)
- Gemma 2/3 Pre+Post-Norms (`pre_feedforward_layernorm` / `post_feedforward_layernorm`) + GeGLU + softcap
- Sparse MoE FFN (`SparseMoEMLP`) for Qwen3-MoE / Mixtral / DeepSeek-V3 / GPT-OSS
- DeepSeek Multi-Head Latent Attention (`MLAAttention`)"
  (fields ln1 attn post-attn-ln ln2 mlp post-ffn-ln gemma-post-norm? is-moe? is-mla? use-local-rope?)
  (constructor (hsize nh nkv hdim inter . opts)
    (let* ((cfg    (%nn-parse-opts opts '((rms-eps . 1e-6) (post-norm-eps . #f)
                                          (qkv-bias? . #f) (qk-norm? . #f)
                                          (use-rope? . #t) (attn-gate? . #f)
                                          (sliding-window . #f) (gemma-norm? . #f) (gemma-post-norm? . #f)
                                          (attn-softcap . #f) (attn-scale . #f) (mlp-act . silu)
                                          (use-local-rope? . #f)
                                          (num-experts . 0) (num-experts-per-tok . 2)
                                          (moe-intermediate . #f) (shared-intermediate . #f)
                                          (kv-lora-rank . #f) (q-lora-rank . #f)
                                          (qk-nope-dim . 0) (qk-rope-dim . 0) (v-head-dim . 0)
                                          (device . cpu) (dtype . float32) (lazy? . #f))))
           (dev    (dict-ref cfg 'device 'cpu))
           (dt     (dict-ref cfg 'dtype 'float32))
           (lazy?  (dict-ref cfg 'lazy? #f))
           (eps    (dict-ref cfg 'rms-eps 1e-6))
           (peps   (or (dict-ref cfg 'post-norm-eps #f) eps))
           (gnorm? (dict-ref cfg 'gemma-norm? #f))
           (gpost? (dict-ref cfg 'gemma-post-norm? #f))
           (n-exp  (dict-ref cfg 'num-experts 0))
           (kv-lr  (dict-ref cfg 'kv-lora-rank #f))
           (act    (dict-ref cfg 'mlp-act 'silu)))
      (setq device           dev
            gemma-post-norm? gpost?
            is-moe?          (> n-exp 0)
            is-mla?          (and kv-lr (> kv-lr 0))
            use-local-rope?  (dict-ref cfg 'use-local-rope? #f)
            ln1  (LLMRMSNorm hsize 'eps eps 'add-unit-offset? gnorm? 'device dev 'dtype dt 'lazy? lazy?)
            attn (if (and kv-lr (> kv-lr 0))
                     (MLAAttention hsize nh kv-lr
                                   (dict-ref cfg 'qk-nope-dim (quotient hdim 2))
                                   (dict-ref cfg 'qk-rope-dim (quotient hdim 2))
                                   (let ((vd (dict-ref cfg 'v-head-dim 0))) (if (> vd 0) vd hdim))
                                   'q-lora-rank (dict-ref cfg 'q-lora-rank #f)
                                   'rms-eps eps 'device dev 'dtype dt 'lazy? lazy?)
                     (GQAAttention hsize nh nkv hdim
                                   'qkv-bias?  (dict-ref cfg 'qkv-bias? #f)
                                   'qk-norm?   (dict-ref cfg 'qk-norm? #f)
                                   'use-rope?  (dict-ref cfg 'use-rope? #t)
                                   'attn-gate? (dict-ref cfg 'attn-gate? #f)
                                   'gemma-norm? gnorm?
                                   'rms-eps   eps
                                   'sliding-window (dict-ref cfg 'sliding-window #f)
                                   'attn-softcap   (dict-ref cfg 'attn-softcap #f)
                                   'attn-scale     (dict-ref cfg 'attn-scale #f)
                                   'device dev 'dtype dt 'lazy? lazy?))
            post-attn-ln (if gpost?
                             (LLMRMSNorm hsize 'eps peps 'add-unit-offset? gnorm? 'device dev 'dtype dt 'lazy? lazy?)
                             #f)
            ln2  (LLMRMSNorm hsize 'eps eps 'add-unit-offset? gnorm? 'device dev 'dtype dt 'lazy? lazy?)
            mlp  (if (> n-exp 0)
                     (SparseMoEMLP hsize
                                   (or (dict-ref cfg 'moe-intermediate #f) inter)
                                   n-exp
                                   (dict-ref cfg 'num-experts-per-tok 2)
                                   'shared-intermediate (dict-ref cfg 'shared-intermediate #f)
                                   'act act 'device dev 'dtype dt 'lazy? lazy?)
                     (LLMSwiGLU hsize inter 'act act 'device dev 'dtype dt 'lazy? lazy?))
            post-ffn-ln (if gpost?
                            (LLMRMSNorm hsize 'eps peps 'add-unit-offset? gnorm? 'device dev 'dtype dt 'lazy? lazy?)
                            #f))))
  (method (submodules)
    (let ((xs (list ln1 attn ln2 mlp)))
      (when post-attn-ln (set! xs (append xs (list post-attn-ln))))
      (when post-ffn-ln  (set! xs (append xs (list post-ffn-ln))))
      xs))
  (method (forward x cos-t sin-t . rest)
    (let* ((kv-cache  (if (>= (length rest) 1) (car rest) #f))
           (start-pos (if (>= (length rest) 2) (cadr rest) 0))
           (a-out     (attn (ln1 x) cos-t sin-t kv-cache start-pos))
           (a-normed  (if post-attn-ln (post-attn-ln a-out) a-out))
           (h         (+ x a-normed))
           (m-out     (mlp (ln2 h)))
           (m-normed  (if post-ffn-ln (post-ffn-ln m-out) m-out)))
      (+ h m-normed))))

;; -------------------- 5. Sampling Helpers --------------------

(define (%llm-sample-next-token logits-1d temperature top-k top-p rep-penalty seen-ids)
  (let* ((l32 ((logits-1d 'detach) 'to 'float32 'cpu)))
    (when (and (> rep-penalty 1.0) (pair? seen-ids))
      (let ((uniq '()))
        (for-each (lambda (id) (unless (member id uniq) (set! uniq (cons id uniq)))) seen-ids)
        (for-each
          (lambda (id)
            (let ((v ((l32 'ref id) 'item)))
              (l32 'set! id (if (< v 0.0) (* v rep-penalty) (/ v rep-penalty)))))
          uniq)))
    (if (<= temperature 1e-5)
        ((l32 'argmax) 'item)
        (let* ((scaled (/ l32 (* 1.0 temperature)))
               (V      (scaled 'size 0))
               (k      (if (and top-k (> top-k 0) (< top-k V)) top-k V))
               (tk     (scaled 'topk k))
               (vals   (car tk))
               (idxs   (cadr tk))
               (probs  (nn-softmax vals 0))
               (p-list (probs '->list))
               (i-list (idxs '->list)))
          (let* ((filtered
                  (if (and top-p (> top-p 0.0) (< top-p 1.0))
                      (let lp ((ps p-list) (is i-list) (cum 0.0) (ap '()) (ai '()))
                        (if (null? ps)
                            (cons (reverse ap) (reverse ai))
                            (let ((p (car ps)) (id (car is)))
                              (if (and (> cum top-p) (pair? ap))
                                  (cons (reverse ap) (reverse ai))
                                  (lp (cdr ps) (cdr is) (+ cum p) (cons p ap) (cons id ai))))))
                      (cons p-list i-list)))
                 (fps   (car filtered))
                 (fis   (cdr filtered))
                 (total (fold-left + 0.0 fps))
                 (u     (* ((tensor-rand '(1)) 'item) total)))
            (let lp ((ps fps) (is fis) (acc 0.0))
              (cond ((null? (cdr ps)) (car is))
                    ((<= u (+ acc (car ps))) (car is))
                    (else (lp (cdr ps) (cdr is) (+ acc (car ps)))))))))))

;; -------------------- 6. Full CausalLM Class --------------------

(define-class CausalLM (Module)
  "Unified decoder-only Causal Language Model supporting:
Llama 3, Qwen2/2.5, Qwen3, Qwen3-MoE, Mistral/Ministral 3, SmolLM2,
Gemma 2/3, Phi-3/4, DeepSeek-V2/V3 (MLA + MoE), and GPT-OSS MoE."
  (fields config arch vocab-size hidden-size num-layers num-heads num-kv-heads
          head-dim intermediate-size rms-eps rope-theta max-seq-len
          tie-embeddings? qkv-bias? qk-norm? sliding-window dtype
          gemma-style? embed-scale output-multiplier final-logit-softcap num-experts is-mla?
          tok-emb layers ln-f lm-head rope rope-local)
  (constructor (cfg-dict . opts)
    (let* ((ocfg   (%nn-parse-opts opts '((device . cpu) (dtype . float32) (max-seq-len . #f) (lazy? . #f))))
           (dev    (dict-ref ocfg 'device 'cpu))
           (dt     (dict-ref ocfg 'dtype 'float32))
           (lazy?  (dict-ref ocfg 'lazy? #f))
           (mtype  (dict-ref cfg-dict "model_type" "llama"))
           (gemma? (or (string=? mtype "gemma") (string=? mtype "gemma2")
                       (string=? mtype "gemma3") (string=? mtype "gemma3_text")))
           (gemma23? (or (string=? mtype "gemma2") (string=? mtype "gemma3") (string=? mtype "gemma3_text")))
           (gemma3? (or (string=? mtype "gemma3") (string=? mtype "gemma3_text")))
           (muse?  (or (string=? mtype "muse_glimmer") (string=? mtype "muse_glimmer_text")))
           (post-n? (or gemma23? muse? (dict-ref cfg-dict "post_norm" #f)))
           (agate? (or muse? (dict-ref cfg-dict "attn_gate" #f)))
           (ltypes (dict-ref cfg-dict "layer_types" #f))
           (lrope  (dict-ref cfg-dict "layer_rope_theta" #f))
           (vs     (dict-ref cfg-dict "vocab_size" 32000))
           (hs     (dict-ref cfg-dict "hidden_size" 512))
           (nl     (dict-ref cfg-dict "num_hidden_layers" 4))
           (nh     (dict-ref cfg-dict "num_attention_heads" 8))
           (nkv    (dict-ref cfg-dict "num_key_value_heads" nh))
           (hdim   (dict-ref cfg-dict "head_dim" (quotient hs nh)))
           (inter  (dict-ref cfg-dict "intermediate_size" (* 4 hs)))
           (eps    (* 1.0 (dict-ref cfg-dict "rms_norm_eps" 1e-6)))
           (peps   (let ((pe (dict-ref cfg-dict "post_norm_eps" #f))) (if pe (* 1.0 pe) eps)))
           (rscal  (or (dict-ref cfg-dict "rope_parameters" #f)
                       (dict-ref cfg-dict "rope_scaling" #f)))
           (rth    (* 1.0 (or (dict-ref cfg-dict "rope_theta" #f)
                              (and (dict? rscal) (dict-ref rscal "rope_theta" #f))
                              10000.0)))
           (rth-loc (let ((lt (dict-ref cfg-dict "rope_local_base_freq" #f)))
                      (if lt (* 1.0 lt) #f)))
           (tie?   (dict-ref cfg-dict "tie_word_embeddings" (if gemma? #t #f)))
           (qbias  (dict-ref cfg-dict "attention_bias" (string=? mtype "qwen2")))
           (qkn?   (or (dict-ref cfg-dict "qk_norm" #f) (string=? mtype "qwen3")
                       (string=? mtype "qwen3_moe") gemma3?))
           (sw     (let ((w (dict-ref cfg-dict "sliding_window" #f)))
                     (if (and (integer? w) (> w 0)) w #f)))
           (mpos   (or (dict-ref ocfg 'max-seq-len #f)
                       (min 8192 (dict-ref cfg-dict "max_position_embeddings" 4096))))
           (ascap  (dict-ref cfg-dict "attn_logit_softcapping" #f))
           (fscap  (dict-ref cfg-dict "final_logit_softcapping" #f))
           (omult  (* 1.0 (dict-ref cfg-dict "output_multiplier" 1.0)))
           (q-ps   (dict-ref cfg-dict "query_pre_attn_scalar" #f))
           (ascale (if q-ps (/ 1.0 (sqrt (* 1.0 q-ps))) #f))
           (act    (if gemma? 'gelu 'silu))
           (escale (if gemma? (sqrt (* 1.0 hs)) 1.0))
           ;; MoE fields
           (n-exp  (or (dict-ref cfg-dict "num_experts" #f)
                       (dict-ref cfg-dict "num_local_experts" #f)
                       (dict-ref cfg-dict "n_routed_experts" 0)))
           (exp-k  (or (dict-ref cfg-dict "num_experts_per_tok" #f)
                       (dict-ref cfg-dict "top_k" 2)))
           (moe-in (dict-ref cfg-dict "moe_intermediate_size" inter))
           (sh-n   (dict-ref cfg-dict "n_shared_experts" 0))
           (sh-in  (if (> sh-n 0) (* sh-n moe-in) #f))
           (dense-first (dict-ref cfg-dict "first_k_dense_replace" 0))
           ;; DeepSeek MLA fields
           (kv-lr  (dict-ref cfg-dict "kv_lora_rank" #f))
           (q-lr   (dict-ref cfg-dict "q_lora_rank" #f))
           (nope-d (dict-ref cfg-dict "qk_nope_head_dim" 0))
           (rope-d (dict-ref cfg-dict "qk_rope_head_dim" 0))
           (v-hd   (dict-ref cfg-dict "v_head_dim" 0))
           (rope-dim (if (and kv-lr (> rope-d 0)) rope-d hdim)))
      (setq config              cfg-dict
            arch                mtype
            vocab-size          vs
            hidden-size         hs
            num-layers          nl
            num-heads           nh
            num-kv-heads        nkv
            head-dim            hdim
            intermediate-size   inter
            rms-eps             eps
            rope-theta          rth
            max-seq-len         mpos
            tie-embeddings?     (not (not tie?))
            qkv-bias?           (not (not qbias))
            qk-norm?            (not (not qkn?))
            sliding-window      sw
            gemma-style?        gemma?
            embed-scale         escale
            output-multiplier   omult
            final-logit-softcap fscap
            num-experts         n-exp
            is-mla?             (and kv-lr (> kv-lr 0))
            device              dev
            dtype               dt
            tok-emb (LLMEmbedding vs hs 'device dev 'dtype dt 'lazy? lazy?)
            layers  (let lp ((i 0) (acc '()))
                      (if (>= i nl)
                          (reverse acc)
                          (let* ((lt-i         (and (pair? ltypes) (< i (length ltypes)) (list-ref ltypes i)))
                                 (lr-i         (and (pair? lrope)  (< i (length lrope))  (list-ref lrope i)))
                                 (local-layer? (cond
                                                 ((string? lt-i) (string=? lt-i "sliding_attention"))
                                                 ((string=? mtype "gemma2") (= (modulo i 2) 0))
                                                 (gemma3? (not (= (modulo (+ i 1) 6) 0)))
                                                 (else #f)))
                                 (layer-sw     (cond
                                                 ((string? lt-i) (if local-layer? sw #f))
                                                 (gemma23? (if local-layer? sw #f))
                                                 (else sw)))
                                 (layer-rope?  (if (number? lr-i) (> (* 1.0 lr-i) 0.0) #t))
                                 (layer-nexp   (if (and (> n-exp 0) (>= i dense-first)) n-exp 0)))
                            (lp (+ i 1)
                                (cons (LLMDecoderBlock hs nh nkv hdim inter
                                                       'rms-eps eps
                                                       'post-norm-eps peps
                                                       'qkv-bias? qkv-bias?
                                                       'qk-norm?  qk-norm?
                                                       'use-rope? layer-rope?
                                                       'attn-gate? agate?
                                                       'gemma-norm? gemma?
                                                       'gemma-post-norm? post-n?
                                                       'sliding-window layer-sw
                                                       'attn-softcap ascap
                                                       'attn-scale ascale
                                                       'mlp-act act
                                                       'use-local-rope? (and rth-loc local-layer?)
                                                       'num-experts layer-nexp
                                                       'num-experts-per-tok exp-k
                                                       'moe-intermediate moe-in
                                                       'shared-intermediate sh-in
                                                       'kv-lora-rank kv-lr
                                                       'q-lora-rank q-lr
                                                       'qk-nope-dim nope-d
                                                       'qk-rope-dim rope-d
                                                       'v-head-dim v-hd
                                                       'device dev 'dtype dt 'lazy? lazy?)
                                      acc)))))
            ln-f       (LLMRMSNorm hs 'eps eps 'add-unit-offset? gemma? 'device dev 'dtype dt 'lazy? lazy?)
            lm-head    (if tie-embeddings?
                           #f
                           (LLMLinear hs vs 'bias #f 'device dev 'dtype dt 'lazy? lazy?))
            rope       (RoPECache mpos rope-dim rth 'device dev 'dtype dt 'rope-scaling rscal)
            rope-local (if rth-loc
                           (RoPECache mpos rope-dim rth-loc 'device dev 'dtype dt)
                           #f))))

  (method (submodules)
    (let ((base (cons tok-emb (append layers (list ln-f)))))
      (if lm-head (append base (list lm-head)) base)))

  (method (make-kv-cache)
    (let lp ((i 0) (acc '()))
      (if (>= i num-layers) acc (lp (+ i 1) (cons (cons #f #f) acc)))))

  (method (aux-loss)
    "Return summed MoE auxiliary load-balancing loss across all MoE layers (or 0.0 if dense)."
    (let lp ((ls layers) (acc #f))
      (if (null? ls)
          (or acc (tensor-zeros '(1) 'dtype 'float32 'device device))
          (let* ((blk (car ls))
                 (m   (field blk 'mlp))
                 (al  (and (field blk 'is-moe?) (field m 'last-aux-loss))))
            (lp (cdr ls) (if al (if acc (+ acc al) al) acc))))))

  (method (forward-embeds h kv-caches start-pos)
    "Run decoder stack starting from pre-computed input embeddings `h` (`[B, T, H]`).
Used directly by VLMs (LLaVA, Qwen2.5-VL, PaliGemma, InternVL) to splice visual tokens!"
    (let* ((T      (h 'size 1))
           (cs-g   (rope 'slice start-pos T))
           (cs-loc (if rope-local (rope-local 'slice start-pos T) cs-g)))
      (let lp ((ls layers) (cs-list (or kv-caches '())))
        (when (pair? ls)
          (let* ((blk (car ls))
                 (kvc (if (pair? cs-list) (car cs-list) #f))
                 (cs  (if (field blk 'use-local-rope?) cs-loc cs-g)))
            (setq h (blk h (car cs) (cdr cs) kvc start-pos))
            (lp (cdr ls) (if (pair? cs-list) (cdr cs-list) '())))))
      (setq h (ln-f h))
      (let* ((logits0 (if lm-head
                          (lm-head h)
                          (nn-linear h (field tok-emb 'weight))))
             (logits  (if (= output-multiplier 1.0) logits0 (* logits0 output-multiplier))))
        (if (and final-logit-softcap (> final-logit-softcap 0.0))
            (* (nn-tanh (/ logits final-logit-softcap)) final-logit-softcap)
            logits))))

  (method (forward-cached input-ids kv-caches start-pos)
    (let* ((h0 (tok-emb input-ids))
           (h  (if (= embed-scale 1.0) h0 (* h0 embed-scale))))
      (self 'forward-embeds h kv-caches start-pos)))

  (method (forward input-ids)
    (self 'forward-cached input-ids #f 0))

  (method (generate prompt-ids . opts)
    (let* ((cfg    (%nn-parse-opts opts '((max-new-tokens . 64) (temperature . 0.7)
                                          (top-k . 40) (top-p . 0.9) (repetition-penalty . 1.0)
                                          (eos-ids . ()) (on-token . #f))))
           (max-nt (dict-ref cfg 'max-new-tokens 64))
           (temp   (* 1.0 (dict-ref cfg 'temperature 0.7)))
           (topk   (dict-ref cfg 'top-k 40))
           (topp   (* 1.0 (dict-ref cfg 'top-p 0.9)))
           (rpen   (* 1.0 (dict-ref cfg 'repetition-penalty 1.0)))
           (eoses  (dict-ref cfg 'eos-ids '()))
           (on-tok (dict-ref cfg 'on-token #f))
           (p-list (if (tensor? prompt-ids) ((prompt-ids 'flatten) '->list) prompt-ids))
           (n-p    (length p-list))
           (kvc    (self 'make-kv-cache)))
      (assert (> n-p 0) "CausalLM.generate: prompt-ids must be non-empty")
      (no-grad
        (let* ((p-t    ((tensor p-list 'dtype 'int64 'device device) 'reshape (list 1 n-p)))
               (logits (self 'forward-cached p-t kvc 0))
               (last-l ((logits 'select 0 0) 'select 0 (- n-p 1)))
               (next   (%llm-sample-next-token last-l temp topk topp rpen p-list))
               (gen    '())
               (all    p-list))
          (let lp ((step 0) (pos n-p) (tok next))
            (cond
              ((or (>= step max-nt) (member tok eoses))
               (append p-list (reverse gen)))
              (else
               (set! gen (cons tok gen))
               (set! all (cons tok all))
               (when (procedure? on-tok) (on-tok tok))
               (if (>= (+ step 1) max-nt)
                   (append p-list (reverse gen))
                   (let* ((in-t ((tensor (list tok) 'dtype 'int64 'device device) 'reshape '(1 1)))
                          (lg   (self 'forward-cached in-t kvc pos))
                          (l1   ((lg 'select 0 0) 'select 0 0))
                          (nxt  (%llm-sample-next-token l1 temp topk topp rpen all)))
                     (lp (+ step 1) (+ pos 1) nxt))))))))))

  (method (chat tokenizer messages . opts)
    (let* ((cfg     (%nn-parse-opts opts '((template . #f) (thinking? . #t) (stream? . #f)
                                           (max-new-tokens . 128) (temperature . 0.7)
                                           (top-k . 40) (top-p . 0.9) (repetition-penalty . 1.0))))
           (tmpl    (or (dict-ref cfg 'template #f)
                        (cond ((string=? arch "llama") 'llama3)
                              ((or (string=? arch "mistral") (string=? arch "mistral3") (string=? arch "ministral3")) 'mistral)
                              (gemma-style? 'gemma)
                              ((or (string=? arch "phi3") (string=? arch "phi")) 'phi)
                              (else 'chatml))))
           (prompt  (llm-format-chat messages 'template tmpl 'thinking? (dict-ref cfg 'thinking? #t)))
           (p-ids   (tokenizer 'encode prompt))
           (n-p     (length p-ids))
           (stream? (dict-ref cfg 'stream? #f))
           (eoses   (tokenizer 'eos-ids))
           (out-ids (self 'generate p-ids
                          'max-new-tokens (dict-ref cfg 'max-new-tokens 128)
                          'temperature    (dict-ref cfg 'temperature 0.7)
                          'top-k          (dict-ref cfg 'top-k 40)
                          'top-p          (dict-ref cfg 'top-p 0.9)
                          'repetition-penalty (dict-ref cfg 'repetition-penalty 1.0)
                          'eos-ids        eoses
                          'on-token       (if stream?
                                              (lambda (tid) (display (tokenizer 'decode (list tid) #f)))
                                              #f))))
      (when stream? (newline))
      (let lp ((xs out-ids) (skip n-p))
        (if (or (<= skip 0) (null? xs))
            (tokenizer 'decode xs #t)
            (lp (cdr xs) (- skip 1))))))

  (method (summary)
    (format "CausalLM(arch=~a, layers=~a, hidden=~a, heads=~a/~a, experts=~a, mla=~a, vocab=~a, dtype=~a, device=~a, params=~a)"
            arch num-layers hidden-size num-heads num-kv-heads num-experts is-mla?
            vocab-size dtype device (self 'num-parameters))))

;; -------------------- 7. Mamba Selective State-Space Model (S6) --------------------

(define-class MambaBlock (Module)
  "Mamba Selective State-Space Block (Gu & Dao, 2023):
  in_proj -> (x, z) -> causal DWConv1d -> SiLU -> x_proj -> (dt, B, C) -> dt_proj
  -> selective scan h_t = exp(dt*A)*h_{t-1} + dt*B*x_t; y_t = C*h_t + D*x_t
  -> y * silu(z) -> out_proj.
Supports both full-sequence autograd forward AND O(1) recurrent state caching `(conv-state . ssm-state)`!"
  (fields d-model d-inner d-state d-conv dt-rank dtype
          norm in-proj conv1d x-proj dt-proj out-proj a-log d-skip)
  (constructor (dm . opts)
    (let* ((cfg   (%nn-parse-opts opts '((expand . 2) (d-state . 16) (d-conv . 4) (dt-rank . #f)
                                         (rms-eps . 1e-5) (device . cpu) (dtype . float32) (lazy? . #f))))
           (di    (* dm (dict-ref cfg 'expand 2)))
           (ds    (dict-ref cfg 'd-state 16))
           (dc    (dict-ref cfg 'd-conv 4))
           (dtr   (or (dict-ref cfg 'dt-rank #f) (max 1 (quotient (+ dm 15) 16))))
           (eps   (dict-ref cfg 'rms-eps 1e-5))
           (dev   (dict-ref cfg 'device 'cpu))
           (dt    (dict-ref cfg 'dtype 'float32))
           (lazy? (dict-ref cfg 'lazy? #f)))
      (setq d-model dm
            d-inner di
            d-state ds
            d-conv  dc
            dt-rank dtr
            device  dev
            dtype   dt
            norm    (LLMRMSNorm dm 'eps eps 'device dev 'dtype dt 'lazy? lazy?)
            in-proj (LLMLinear dm (* 2 di) 'bias #f 'device dev 'dtype dt 'lazy? lazy?)
            conv1d  (ZooConv1d di di dc 1 (- dc 1) 'groups di 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            x-proj  (LLMLinear di (+ dtr (* 2 ds)) 'bias #f 'device dev 'dtype dt 'lazy? lazy?)
            dt-proj (LLMLinear dtr di 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            out-proj (LLMLinear di dm 'bias #f 'device dev 'dtype dt 'lazy? lazy?))
      (unless lazy?
        (self 'reset-ssm-params!))))
  (method (reset-ssm-params!)
    (let* ((ar (tensor-arange 1 (+ d-state 1) 'dtype 'float32 'device device))
           (al ((log ar) 'reshape (list 1 d-state))))
      (setq a-log  ((((al 'expand (list d-inner d-state)) 'contiguous) 'to dtype) 'requires-grad! #t)
            d-skip (tensor-ones (list d-inner) 'dtype dtype 'device device 'requires-grad #t)))
    self)
  (method (set-a-log! t)  (setq a-log t) self)
  (method (set-d-skip! t) (setq d-skip t) self)
  (method (move-own-parameters! dev)
    (when (tensor? a-log)  (setq a-log  (%nn-leaf-tensor a-log dev)))
    (when (tensor? d-skip) (setq d-skip (%nn-leaf-tensor d-skip dev)))
    self)
  (method (own-parameters)
    (let ((ps '()))
      (when (tensor? a-log)  (set! ps (cons a-log ps)))
      (when (tensor? d-skip) (set! ps (cons d-skip ps)))
      (reverse ps)))
  (method (submodules) (list norm in-proj conv1d x-proj dt-proj out-proj))
  (method (forward x . rest)
    ;; x: [B, T, D], optional ssm-cache: `(conv-state . h-state)` mutated in place
    (let* ((cache  (if (pair? rest) (car rest) #f))
           (B      (x 'size 0))
           (T      (x 'size 1))
           (xn     (norm x))
           (xz     (in-proj xn))                            ; [B, T, 2*d_inner]
           (x-in   (xz 'narrow -1 0 d-inner))               ; [B, T, d_inner]
           (z      (xz 'narrow -1 d-inner d-inner))         ; [B, T, d_inner]
           (x-ct   (x-in 'transpose 1 2))                   ; [B, d_inner, T]
           ;; Causal Conv1d with optional streaming conv-state of shape [B, d_inner, d_conv - 1]
           (x-conv
             (if (and cache (car cache))
                 (let* ((prev-c (car cache))
                        (cat-c  (tensor-cat (list prev-c x-ct) 2)) ; [B, d_inner, dc-1+T]
                        (new-cs (cat-c 'narrow 2 T (- d-conv 1)))
                        ;; Use pad=0 conv directly on prepended window!
                        (y-c    (nn-conv1d cat-c (field conv1d 'weight) (field conv1d 'bias) 1 0 1 d-inner)))
                   (set-car! cache new-cs)
                   (nn-silu (y-c 'transpose 1 2)))
                 (let* ((y-raw (conv1d x-ct))               ; [B, d_inner, T + d_conv - 1]
                        (y-c   (y-raw 'narrow 2 0 T)))
                   (when cache
                     (let* ((need (- d-conv 1))
                            (cs   (if (>= T need)
                                      (x-ct 'narrow 2 (- T need) need)
                                      (tensor-cat (list (tensor-zeros (list B d-inner (- need T))
                                                                      'dtype (x 'dtype) 'device (x 'device))
                                                        x-ct)
                                                  2))))
                       (set-car! cache cs)))
                   (nn-silu (y-c 'transpose 1 2)))))
           ;; Project to input-dependent (dt, B, C)
           (x-dbl  (x-proj x-conv))                         ; [B, T, dt_rank + 2*d_state]
           (dt-r   (x-dbl 'narrow -1 0 dt-rank))
           (B-t    (x-dbl 'narrow -1 dt-rank d-state))      ; [B, T, N]
           (C-t    (x-dbl 'narrow -1 (+ dt-rank d-state) d-state)) ; [B, T, N]
           (delta  (nn-softplus (dt-proj dt-r)))            ; [B, T, d_inner]
           (A      (- (exp (a-log 'to 'float32))))          ; [d_inner, N]
           (h      (if (and cache (cdr cache))
                       (cdr cache)
                       (tensor-zeros (list B d-inner d-state) 'dtype 'float32 'device (x 'device))))
           (x32    (x-conv 'to 'float32))
           (d32    (delta 'to 'float32))
           (B32    (B-t 'to 'float32))
           (C32    (C-t 'to 'float32))
           (D32    (d-skip 'to 'float32))
           (ys     '()))
      ;; Selective scan recurrence over T steps
      (let lp ((t 0) (st h))
        (if (>= t T)
            (begin
              (when cache (set-cdr! cache st))
              (let* ((y-seq  ((tensor-stack (reverse ys) 1) 'to (x 'dtype)))
                     (gated  (* y-seq (nn-silu z))))
                (+ x (out-proj gated))))
            (let* ((xt   (x32 'select 1 t))                 ; [B, d_inner]
                   (dt-t (d32 'select 1 t))                 ; [B, d_inner]
                   (bt   (B32 'select 1 t))                 ; [B, N]
                   (ct   (C32 'select 1 t))                 ; [B, N]
                   (dA   (exp (* (dt-t 'unsqueeze -1) (A 'unsqueeze 0))))         ; [B, d_inner, N]
                   (dBx  (* (* (dt-t 'unsqueeze -1) (bt 'unsqueeze 1)) (xt 'unsqueeze -1))) ; [B, d_inner, N]
                   (nst  (+ (* dA st) dBx))                 ; [B, d_inner, N]
                   (yt   (+ ((* nst (ct 'unsqueeze 1)) 'sum -1) (* xt D32))))     ; [B, d_inner]
              (set! ys (cons yt ys))
              (lp (+ t 1) nst)))))))

(define-class MambaLM (Module)
  "Full Mamba Selective State-Space Language Model (`state-spaces/mamba-*-hf`)
with O(1)-memory recurrent decoding, autograd training, and `generate`/`chat` API."
  (fields config vocab-size hidden-size num-layers d-state d-conv expand dtype
          tie-embeddings? tok-emb layers ln-f lm-head)
  (constructor (cfg-dict . opts)
    (let* ((ocfg  (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref ocfg 'device 'cpu))
           (dt    (dict-ref ocfg 'dtype 'float32))
           (lazy? (dict-ref ocfg 'lazy? #f))
           (vs    (dict-ref cfg-dict "vocab_size" 50280))
           (hs    (dict-ref cfg-dict "hidden_size" 256))
           (nl    (dict-ref cfg-dict "num_hidden_layers" 4))
           (ds    (dict-ref cfg-dict "state_size" 16))
           (dc    (dict-ref cfg-dict "conv_kernel" 4))
           (ex    (dict-ref cfg-dict "expand" 2))
           (dtr   (dict-ref cfg-dict "time_step_rank" #f))
           (eps   (* 1.0 (dict-ref cfg-dict "layer_norm_epsilon" 1e-5)))
           (tie?  (dict-ref cfg-dict "tie_word_embeddings" #t)))
      (setq config          cfg-dict
            vocab-size      vs
            hidden-size     hs
            num-layers      nl
            d-state         ds
            d-conv          dc
            expand          ex
            tie-embeddings? (not (not tie?))
            device          dev
            dtype           dt
            tok-emb (LLMEmbedding vs hs 'device dev 'dtype dt 'lazy? lazy?)
            layers  (let lp ((i 0) (acc '()))
                      (if (>= i nl)
                          (reverse acc)
                          (lp (+ i 1)
                              (cons (MambaBlock hs 'expand ex 'd-state ds 'd-conv dc 'dt-rank dtr
                                                'rms-eps eps 'device dev 'dtype dt 'lazy? lazy?)
                                    acc))))
            ln-f    (LLMRMSNorm hs 'eps eps 'device dev 'dtype dt 'lazy? lazy?)
            lm-head (if tie-embeddings?
                        #f
                        (LLMLinear hs vs 'bias #f 'device dev 'dtype dt 'lazy? lazy?)))))
  (method (submodules)
    (let ((base (cons tok-emb (append layers (list ln-f)))))
      (if lm-head (append base (list lm-head)) base)))
  (method (make-ssm-cache)
    (let lp ((i 0) (acc '()))
      (if (>= i num-layers) acc (lp (+ i 1) (cons (cons #f #f) acc)))))
  (method (forward-cached input-ids ssm-caches)
    (let ((h (tok-emb input-ids)))
      (let lp ((ls layers) (cs (or ssm-caches '())))
        (when (pair? ls)
          (setq h ((car ls) h (if (pair? cs) (car cs) #f)))
          (lp (cdr ls) (if (pair? cs) (cdr cs) '()))))
      (setq h (ln-f h))
      (if lm-head (lm-head h) (nn-linear h (field tok-emb 'weight)))))
  (method (forward input-ids)
    (self 'forward-cached input-ids #f))
  (method (generate prompt-ids . opts)
    (let* ((cfg    (%nn-parse-opts opts '((max-new-tokens . 64) (temperature . 0.7)
                                          (top-k . 40) (top-p . 0.9) (repetition-penalty . 1.0)
                                          (eos-ids . ()) (on-token . #f))))
           (max-nt (dict-ref cfg 'max-new-tokens 64))
           (temp   (* 1.0 (dict-ref cfg 'temperature 0.7)))
           (topk   (dict-ref cfg 'top-k 40))
           (topp   (* 1.0 (dict-ref cfg 'top-p 0.9)))
           (rpen   (* 1.0 (dict-ref cfg 'repetition-penalty 1.0)))
           (eoses  (dict-ref cfg 'eos-ids '()))
           (on-tok (dict-ref cfg 'on-token #f))
           (p-list (if (tensor? prompt-ids) ((prompt-ids 'flatten) '->list) prompt-ids))
           (n-p    (length p-list))
           (cache  (self 'make-ssm-cache)))
      (no-grad
        (let* ((p-t    ((tensor p-list 'dtype 'int64 'device device) 'reshape (list 1 n-p)))
               (logits (self 'forward-cached p-t cache))
               (last-l ((logits 'select 0 0) 'select 0 (- n-p 1)))
               (next   (%llm-sample-next-token last-l temp topk topp rpen p-list))
               (gen    '())
               (all    p-list))
          (let lp ((step 0) (tok next))
            (cond
              ((or (>= step max-nt) (member tok eoses))
               (append p-list (reverse gen)))
              (else
               (set! gen (cons tok gen))
               (set! all (cons tok all))
               (when (procedure? on-tok) (on-tok tok))
               (if (>= (+ step 1) max-nt)
                   (append p-list (reverse gen))
                   (let* ((in-t ((tensor (list tok) 'dtype 'int64 'device device) 'reshape '(1 1)))
                          (lg   (self 'forward-cached in-t cache))
                          (l1   ((lg 'select 0 0) 'select 0 0))
                          (nxt  (%llm-sample-next-token l1 temp topk topp rpen all)))
                     (lp (+ step 1) nxt))))))))))
  (method (summary)
    (format "MambaLM(layers=~a, hidden=~a, d_state=~a, d_conv=~a, vocab=~a, dtype=~a, device=~a, params=~a)"
            num-layers hidden-size d-state d-conv vocab-size dtype device (self 'num-parameters))))
