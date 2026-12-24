;; ============================================================================
;; packages/llm/nemotron.scm — NVIDIA Nemotron-H & Nemotron-3 Hybrid Architecture
;; ============================================================================
;;
;; Implements NVIDIA's `model_type: "nemotron_h"` hybrid Mamba-2 / Attention /
;; Squared-ReLU MLP / Sparse MoE architecture driven by `hybrid_override_pattern`:
;;   - `'M'` : `Mamba2Mixer` (multi-head SSD Mamba-2 with causal depthwise Conv1d,
;;             grouped B/C projections, gated RMSNorm, and O(1) recurrent cache)
;;   - `'*'` : `GQAAttention` (standard GQA with optional RoPE or NoPE + KV-cache)
;;   - `'-'` : `Relu2MLP` (`down_proj(relu(up_proj(x))^2)`)
;;   - `'E'` : `NemotronMoEMixer` (top-k sigmoid/softmax router with `e_score_correction_bias`,
;;             `routed_scaling_factor`, `relu2` routed experts + `relu2` shared expert)
;;
;; Covers:
;;   - `nvidia/Nemotron-H-4B-Instruct-128K` / `nvidia/Nemotron-H-8B-Base-8K` (`M-M-M-M*-...`)
;;   - `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (`MEMEM*EMEMEM*...`)

(define-class Relu2MLP (Module)
  "NVIDIA Nemotron-H Squared-ReLU MLP: `down_proj(relu(up_proj(x))^2)`."
  (fields hidden-size intermediate-size up-proj down-proj)
  (constructor (hsize inter . opts)
    (let* ((cfg (%nn-parse-opts opts '((bias . #f) (device . cpu) (dtype . float32) (lazy? . #f))))
           (b   (dict-ref cfg 'bias #f))
           (dev (dict-ref cfg 'device 'cpu))
           (dt  (dict-ref cfg 'dtype 'float32))
           (lz  (dict-ref cfg 'lazy? #f)))
      (setq hidden-size hsize intermediate-size inter device dev
            up-proj   (LLMLinear hsize inter 'bias b 'device dev 'dtype dt 'lazy? lz)
            down-proj (LLMLinear inter hsize 'bias b 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (list up-proj down-proj))
  (method (forward x)
    (let ((h (nn-relu (up-proj x))))
      (down-proj (* h h)))))

(define-class NemotronMoEMixer (Module)
  "NVIDIA Nemotron-3 Sparse MoE block with Squared-ReLU (`relu2`) experts,
optional `e_score_correction_bias` routing, `routed_scaling_factor`, and shared expert."
  (fields hidden-size moe-intermediate num-experts top-k norm-topk-prob? routed-scale
          router e-score-bias experts shared-expert (last-aux-loss #f))
  (constructor (hsize moe-inter n-exp k . opts)
    (let* ((cfg    (%nn-parse-opts opts '((shared-intermediate . #f) (norm-topk-prob? . #t)
                                          (routed-scale . 1.0) (device . cpu) (dtype . float32) (lazy? . #f))))
           (dev    (dict-ref cfg 'device 'cpu))
           (dt     (dict-ref cfg 'dtype 'float32))
           (lz     (dict-ref cfg 'lazy? #f))
           (sh-int (dict-ref cfg 'shared-intermediate #f)))
      (setq hidden-size      hsize
            moe-intermediate moe-inter
            num-experts      n-exp
            top-k            k
            norm-topk-prob?  (dict-ref cfg 'norm-topk-prob? #t)
            routed-scale     (* 1.0 (dict-ref cfg 'routed-scale 1.0))
            device           dev
            router           (LLMLinear hsize n-exp 'bias #f 'device dev 'dtype dt 'lazy? lz)
            e-score-bias     (if lz #f (tensor-zeros (list n-exp) 'dtype 'float32 'device dev))
            experts          (let lp ((i 0) (acc '()))
                               (if (>= i n-exp) (reverse acc)
                                   (lp (+ i 1) (cons (Relu2MLP hsize moe-inter 'device dev 'dtype dt 'lazy? lz) acc))))
            shared-expert    (if (and sh-int (> sh-int 0))
                                 (Relu2MLP hsize sh-int 'device dev 'dtype dt 'lazy? lz)
                                 #f))))
  (method (set-e-score-bias! t) (setq e-score-bias t) self)
  (method (submodules)
    (let ((base (cons router experts)))
      (if shared-expert (append base (list shared-expert)) base)))
  (method (forward x)
    (let* ((B        (x 'size 0))
           (T        (x 'size 1))
           (H        (x 'size 2))
           (N        (* B T))
           (xf       (x 'reshape (list N H)))
           (r-logits ((router xf) 'to 'float32))
           (scores   (nn-sigmoid r-logits))
           (sel-sc   (if (tensor? e-score-bias) (+ scores (e-score-bias 'to 'float32 (scores 'device))) scores))
           (tk       (sel-sc 'topk top-k -1))
           (tk-idx   (cadr tk))                             ; [N, K]
           (tk-w0    (if (tensor? e-score-bias)
                         (scores 'gather -1 tk-idx)
                         (car tk)))
           (tk-w     ((if norm-topk-prob?
                          (/ tk-w0 (+ (tk-w0 'sum -1 #t) 1e-9))
                          tk-w0)
                      'mul routed-scale))
           (tk-w-dt  (tk-w 'to (x 'dtype)))
           (mean-p   (scores 'mean 0))
           (out-acc  (tensor-zeros (list N H) 'dtype (x 'dtype) 'device (x 'device)))
           (frac-acc '()))
      (let lp ((e 0) (es experts))
        (when (pair? es)
          (let* ((exp-mod (car es))
                 (mask-k  (tensor-eq tk-idx e))
                 (w-e     ((* tk-w-dt (mask-k 'to (x 'dtype))) 'sum -1 #t))
                 (hit     ((mask-k 'to 'float32) 'sum)))
            (set! frac-acc (cons (/ (hit 'item) (* 1.0 (max 1 (* N top-k)))) frac-acc))
            (when (> (hit 'item) 0.0)
              (setq out-acc (+ out-acc (* (exp-mod xf) w-e)))))
          (lp (+ e 1) (cdr es))))
      (let ((f-t (tensor (reverse frac-acc) 'dtype 'float32 'device (x 'device))))
        (setq last-aux-loss (* (* 1.0 num-experts) ((* f-t mean-p) 'sum))))
      (let ((routed (out-acc 'reshape (list B T H))))
        (if shared-expert (+ routed (shared-expert x)) routed)))))

(define-class Mamba2Mixer (Module)
  "Mamba-2 (SSD) Multi-Head Selective State-Space Mixer used in NVIDIA Nemotron-H & Nemotron-3.
Architecture (`modeling_nemotron_h.py`):
  in_proj(H -> z[d_inner] + x[d_inner] + B[G*N] + C[G*N] + dt[n_heads])
  -> causal depthwise Conv1d(xBC) -> SiLU -> split (x, B, C)
  -> multi-head SSD selective scan with scalar-per-head A_log & D skip
  -> gated RMSNorm(y * silu(z)) -> out_proj.
Supports full-sequence autograd AND O(1) recurrent streaming cache `(conv-state . h-state)`."
  (fields hidden-size n-heads head-dim d-inner n-groups state-size conv-kernel conv-dim dtype
          in-proj conv1d norm out-proj a-log d-skip dt-bias)
  (constructor (hsize nh hdim ng ssz dconv . opts)
    (let* ((cfg (%nn-parse-opts opts '((rms-eps . 1e-5) (conv-bias? . #t) (proj-bias? . #f)
                                       (device . cpu) (dtype . float32) (lazy? . #f))))
           (eps (dict-ref cfg 'rms-eps 1e-5))
           (cb  (dict-ref cfg 'conv-bias? #t))
           (pb  (dict-ref cfg 'proj-bias? #f))
           (dev (dict-ref cfg 'device 'cpu))
           (dt  (dict-ref cfg 'dtype 'float32))
           (lz  (dict-ref cfg 'lazy? #f))
           (di  (* nh hdim))
           (cd  (+ di (* 2 ng ssz)))
           (in-out (+ di cd nh)))
      (assert (= (modulo nh ng) 0) "Mamba2Mixer: mamba_num_heads must be divisible by n_groups")
      (setq hidden-size hsize
            n-heads     nh
            head-dim    hdim
            d-inner     di
            n-groups    ng
            state-size  ssz
            conv-kernel dconv
            conv-dim    cd
            device      dev
            dtype       dt
            in-proj  (LLMLinear hsize in-out 'bias pb 'device dev 'dtype dt 'lazy? lz)
            conv1d   (ZooConv1d cd cd dconv 1 (- dconv 1) 'groups cd 'bias cb 'device dev 'dtype dt 'lazy? lz)
            norm     (LLMRMSNorm di 'eps eps 'device dev 'dtype dt 'lazy? lz)
            out-proj (LLMLinear di hsize 'bias pb 'device dev 'dtype dt 'lazy? lz))
      (unless lz (self 'reset-mamba2-params!))))
  (method (reset-mamba2-params!)
    (setq a-log   (tensor-zeros (list n-heads) 'dtype 'float32 'device device 'requires-grad #t)
          d-skip  (tensor-ones  (list n-heads) 'dtype 'float32 'device device 'requires-grad #t)
          dt-bias (tensor-zeros (list n-heads) 'dtype 'float32 'device device 'requires-grad #t))
    self)
  (method (set-a-log! t)   (setq a-log t) self)
  (method (set-d-skip! t)  (setq d-skip t) self)
  (method (set-dt-bias! t) (setq dt-bias t) self)
  (method (move-own-parameters! dev)
    (when (tensor? a-log)   (setq a-log   (%nn-leaf-tensor a-log dev)))
    (when (tensor? d-skip)  (setq d-skip  (%nn-leaf-tensor d-skip dev)))
    (when (tensor? dt-bias) (setq dt-bias (%nn-leaf-tensor dt-bias dev)))
    self)
  (method (own-parameters)
    (let ((ps '()))
      (when (tensor? a-log)   (set! ps (cons a-log ps)))
      (when (tensor? d-skip)  (set! ps (cons d-skip ps)))
      (when (tensor? dt-bias) (set! ps (cons dt-bias ps)))
      (reverse ps)))
  (method (submodules) (list in-proj conv1d norm out-proj))
  (method (forward x . rest)
    (let* ((cache  (if (pair? rest) (car rest) #f))
           (B      (x 'size 0))
           (T      (x 'size 1))
           (proj   (in-proj x))                             ; [B, T, d_inner + conv_dim + n_heads]
           (z      (proj 'narrow -1 0 d-inner))
           (xbc-0  (proj 'narrow -1 d-inner conv-dim))
           (dt-raw (proj 'narrow -1 (+ d-inner conv-dim) n-heads)) ; [B, T, n_heads]
           (xbc-ct (xbc-0 'transpose 1 2))                  ; [B, conv_dim, T]
           ;; Causal Conv1d with optional streaming conv-state [B, conv_dim, conv_kernel - 1]
           (xbc
             (if (and cache (car cache))
                 (let* ((prev-c (car cache))
                        (cat-c  (tensor-cat (list prev-c xbc-ct) 2))
                        (new-cs (cat-c 'narrow 2 T (- conv-kernel 1)))
                        (yc     (nn-conv1d cat-c (field conv1d 'weight) (field conv1d 'bias) 1 0 1 conv-dim)))
                   (set-car! cache new-cs)
                   (nn-silu (yc 'transpose 1 2)))
                 (let* ((y-raw (conv1d xbc-ct))
                        (yc    (y-raw 'narrow 2 0 T)))
                   (when cache
                     (let* ((need (- conv-kernel 1))
                            (cs   (if (>= T need)
                                      (xbc-ct 'narrow 2 (- T need) need)
                                      (tensor-cat (list (tensor-zeros (list B conv-dim (- need T))
                                                                      'dtype (x 'dtype) 'device (x 'device))
                                                        xbc-ct)
                                                  2))))
                       (set-car! cache cs)))
                   (nn-silu (yc 'transpose 1 2)))))
           (x-s    ((xbc 'narrow -1 0 d-inner) 'reshape (list B T n-heads head-dim)))
           (gn     (* n-groups state-size))
           (B-g    ((xbc 'narrow -1 d-inner gn) 'reshape (list B T n-groups state-size)))
           (C-g    ((xbc 'narrow -1 (+ d-inner gn) gn) 'reshape (list B T n-groups state-size)))
           (hpg    (quotient n-heads n-groups))
           (rep-g  (lambda (g-ten)
                     (if (= hpg 1)
                         g-ten
                         ((((g-ten 'unsqueeze 3) 'expand (list B T n-groups hpg state-size)) 'contiguous)
                          'reshape (list B T n-heads state-size)))))
           (B-all  ((rep-g B-g) 'to 'float32))              ; [B, T, n_heads, state_size]
           (C-all  ((rep-g C-g) 'to 'float32))
           (x32    (x-s 'to 'float32))                      ; [B, T, n_heads, head_dim]
           (dt32   (nn-softplus (+ (dt-raw 'to 'float32) ((dt-bias 'to 'float32 (x 'device)) 'reshape (list 1 1 n-heads)))))
           (A      (- (exp (a-log 'to 'float32 (x 'device))))) ; [n_heads]
           (D32    ((d-skip 'to 'float32 (x 'device)) 'reshape (list 1 n-heads 1)))
           (h      (if (and cache (cdr cache))
                       (cdr cache)
                       (tensor-zeros (list B n-heads head-dim state-size) 'dtype 'float32 'device (x 'device))))
           (ys     '()))
      ;; Multi-head SSD recurrence: h_t = exp(dt*A) h_{t-1} + dt * (x_t outer B_t)
      (let lp ((t 0) (st h))
        (if (>= t T)
            (begin
              (when cache (set-cdr! cache st))
              (let* ((y-seq (((tensor-stack (reverse ys) 1) 'reshape (list B T d-inner)) 'to (x 'dtype)))
                     (gated (norm (* y-seq (nn-silu z)))))
                (out-proj gated)))
            (let* ((xt   (x32   'select 1 t))               ; [B, H, P]
                   (bt   (B-all 'select 1 t))               ; [B, H, N]
                   (ct   (C-all 'select 1 t))               ; [B, H, N]
                   (dtt  (dt32  'select 1 t))               ; [B, H]
                   (dA   (exp (* dtt (A 'reshape (list 1 n-heads))))) ; [B, H]
                   (dA4  (dA 'reshape (list B n-heads 1 1)))
                   (dt4  (dtt 'reshape (list B n-heads 1 1)))
                   (dBx  (* (* dt4 (xt 'unsqueeze -1)) (bt 'unsqueeze 2))) ; [B, H, P, N]
                   (nst  (+ (* dA4 st) dBx))
                   (yt   (+ ((* nst (ct 'unsqueeze 2)) 'sum -1) (* xt D32)))) ; [B, H, P]
              (set! ys (cons yt ys))
              (lp (+ t 1) nst)))))))

(define-class NemotronHBlock (Module)
  "Single Nemotron-H / Nemotron-3 block (`M`=Mamba-2, `*`=Attention, `-`=Relu2MLP, `E`=MoE):
  `x + mixer(norm(x))`."
  (fields block-type norm mixer)
  (constructor (btype norm-mod mixer-mod)
    (setq block-type btype
          device     (field norm-mod 'device)
          norm       norm-mod
          mixer      mixer-mod))
  (method (submodules) (list norm mixer))
  (method (forward x cos-t sin-t cache start-pos)
    (let ((xn (norm x)))
      (+ x (cond
             ((eq? block-type 'M) (mixer xn cache))
             ((eq? block-type '*) (mixer xn cos-t sin-t cache start-pos))
             (else                (mixer xn)))))))

(define-class NemotronHModel (Module)
  "NVIDIA Nemotron-H & Nemotron-3 Hybrid Mamba-2 / Attention / Relu2-MLP / Sparse-MoE Language Model.
Builds the exact layer stack dynamically from `hybrid_override_pattern` (`M`, `*`, `-`, `E`)
with a unified per-layer hybrid cache (SSM recurrent state on `M` layers, KV-cache on `*` layers)."
  (fields config pattern vocab-size hidden-size num-layers dtype tie-embeddings? use-rope?
          tok-emb layers ln-f lm-head rope)
  (constructor (cfg-dict . opts)
    (let* ((ocfg   (%nn-parse-opts opts '((device . cpu) (dtype . float32) (max-seq-len . #f) (lazy? . #f))))
           (dev    (dict-ref ocfg 'device 'cpu))
           (dt     (dict-ref ocfg 'dtype 'float32))
           (lz     (dict-ref ocfg 'lazy? #f))
           (pat    (dict-ref cfg-dict "hybrid_override_pattern" "M-M*-"))
           (nl     (string-length pat))
           (vs     (dict-ref cfg-dict "vocab_size" 131072))
           (hs     (dict-ref cfg-dict "hidden_size" 3072))
           (inter  (dict-ref cfg-dict "intermediate_size" (* 4 hs)))
           (eps    (* 1.0 (or (dict-ref cfg-dict "rms_norm_eps" #f)
                              (dict-ref cfg-dict "norm_eps" #f)
                              (dict-ref cfg-dict "layer_norm_epsilon" 1e-5))))
           (nh     (dict-ref cfg-dict "num_attention_heads" 32))
           (nkv    (dict-ref cfg-dict "num_key_value_heads" 8))
           (hdim   (or (dict-ref cfg-dict "head_dim" #f)
                       (dict-ref cfg-dict "attention_head_dim" #f)
                       (quotient hs nh)))
           (abias  (dict-ref cfg-dict "attention_bias" #f))
           (mbias  (dict-ref cfg-dict "mlp_bias" #f))
           (m-nh   (dict-ref cfg-dict "mamba_num_heads" 16))
           (m-hd   (dict-ref cfg-dict "mamba_head_dim" 64))
           (m-ng   (dict-ref cfg-dict "n_groups" 1))
           (m-ss   (dict-ref cfg-dict "ssm_state_size" 16))
           (m-ck   (dict-ref cfg-dict "conv_kernel" 4))
           (m-cb   (dict-ref cfg-dict "use_conv_bias" #t))
           (m-pb   (dict-ref cfg-dict "mamba_proj_bias" #f))
           (n-exp  (or (dict-ref cfg-dict "n_routed_experts" #f) (dict-ref cfg-dict "num_experts" 4)))
           (exp-k  (dict-ref cfg-dict "num_experts_per_tok" 2))
           (moe-in (dict-ref cfg-dict "moe_intermediate_size" inter))
           (sh-in  (dict-ref cfg-dict "moe_shared_expert_intermediate_size" #f))
           (rscale (* 1.0 (dict-ref cfg-dict "routed_scaling_factor" 1.0)))
           (ntopk  (dict-ref cfg-dict "norm_topk_prob" #t))
           (tie?   (dict-ref cfg-dict "tie_word_embeddings" #f))
           (rth    (dict-ref cfg-dict "rope_theta" #f))
           (mpos   (or (dict-ref ocfg 'max-seq-len #f)
                       (min 8192 (dict-ref cfg-dict "max_position_embeddings" 4096)))))
      (setq config          cfg-dict
            pattern         pat
            vocab-size      vs
            hidden-size     hs
            num-layers      nl
            tie-embeddings? (not (not tie?))
            use-rope?       (and rth (> (* 1.0 rth) 0.0))
            device          dev
            dtype           dt
            tok-emb (LLMEmbedding vs hs 'device dev 'dtype dt 'lazy? lz)
            layers  (let lp ((i 0) (acc '()))
                      (if (>= i nl)
                          (reverse acc)
                          (let* ((ch   (string-ref pat i))
                                 (nrm  (LLMRMSNorm hs 'eps eps 'device dev 'dtype dt 'lazy? lz))
                                 (pair (cond
                                         ((eq? ch #\M)
                                          (cons 'M (Mamba2Mixer hs m-nh m-hd m-ng m-ss m-ck
                                                                'rms-eps eps 'conv-bias? m-cb 'proj-bias? m-pb
                                                                'device dev 'dtype dt 'lazy? lz)))
                                         ((eq? ch #\*)
                                          (cons '* (GQAAttention hs nh nkv hdim
                                                                 'qkv-bias? abias 'use-rope? use-rope?
                                                                 'device dev 'dtype dt 'lazy? lz)))
                                         ((eq? ch #\E)
                                          (cons 'E (NemotronMoEMixer hs moe-in n-exp exp-k
                                                                     'shared-intermediate sh-in
                                                                     'norm-topk-prob? ntopk
                                                                     'routed-scale rscale
                                                                     'device dev 'dtype dt 'lazy? lz)))
                                         (else
                                          (cons '- (Relu2MLP hs inter 'bias mbias 'device dev 'dtype dt 'lazy? lz))))))
                            (lp (+ i 1) (cons (NemotronHBlock (car pair) nrm (cdr pair)) acc)))))
            ln-f    (LLMRMSNorm hs 'eps eps 'device dev 'dtype dt 'lazy? lz)
            lm-head (if tie-embeddings? #f (LLMLinear hs vs 'bias #f 'device dev 'dtype dt 'lazy? lz))
            rope    (if use-rope?
                        (RoPECache mpos hdim (* 1.0 rth) 'device dev 'dtype dt)
                        #f))))
  (method (submodules)
    (let ((base (cons tok-emb (append layers (list ln-f)))))
      (if lm-head (append base (list lm-head)) base)))
  (method (make-cache)
    "Allocate hybrid per-layer cache (SSM `(conv . h)` on `M` layers, KV `(k . v)` on `*` layers, `#f` on `-`/`E`)."
    (map (lambda (blk)
           (if (or (eq? (field blk 'block-type) 'M) (eq? (field blk 'block-type) '*))
               (cons #f #f)
               #f))
         layers))
  (method (aux-loss)
    (let lp ((ls layers) (acc #f))
      (if (null? ls)
          (or acc (tensor-zeros '(1) 'dtype 'float32 'device device))
          (let* ((blk (car ls))
                 (al  (and (eq? (field blk 'block-type) 'E) (field (field blk 'mixer) 'last-aux-loss))))
            (lp (cdr ls) (if al (if acc (+ acc al) al) acc))))))
  (method (forward-cached input-ids caches start-pos)
    (let* ((T    (input-ids 'size 1))
           (cs   (if rope (rope 'slice start-pos T) (cons #f #f)))
           (h    (tok-emb input-ids)))
      (let lp ((ls layers) (cs-l (or caches '())))
        (when (pair? ls)
          (let ((c (if (pair? cs-l) (car cs-l) #f)))
            (setq h ((car ls) h (car cs) (cdr cs) c start-pos))
            (lp (cdr ls) (if (pair? cs-l) (cdr cs-l) '())))))
      (setq h (ln-f h))
      (if lm-head (lm-head h) (nn-linear h (field tok-emb 'weight)))))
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
           (cache  (self 'make-cache)))
      (no-grad
        (let* ((p-t    ((tensor p-list 'dtype 'int64 'device device) 'reshape (list 1 n-p)))
               (logits (self 'forward-cached p-t cache 0))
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
                          (lg   (self 'forward-cached in-t cache pos))
                          (l1   ((lg 'select 0 0) 'select 0 0))
                          (nxt  (%llm-sample-next-token l1 temp topk topp rpen all)))
                     (lp (+ step 1) (+ pos 1) nxt))))))))))
  (method (chat tokenizer messages . opts)
    (let* ((cfg     (%nn-parse-opts opts '((template . chatml) (thinking? . #t) (stream? . #f)
                                           (max-new-tokens . 128) (temperature . 0.7)
                                           (top-k . 40) (top-p . 0.9) (repetition-penalty . 1.0))))
           (prompt  (llm-format-chat messages 'template (dict-ref cfg 'template 'chatml)
                                     'thinking? (dict-ref cfg 'thinking? #t)))
           (p-ids   (tokenizer 'encode prompt))
           (n-p     (length p-ids))
           (stream? (dict-ref cfg 'stream? #f))
           (out-ids (self 'generate p-ids
                          'max-new-tokens (dict-ref cfg 'max-new-tokens 128)
                          'temperature    (dict-ref cfg 'temperature 0.7)
                          'top-k          (dict-ref cfg 'top-k 40)
                          'top-p          (dict-ref cfg 'top-p 0.9)
                          'repetition-penalty (dict-ref cfg 'repetition-penalty 1.0)
                          'eos-ids        (tokenizer 'eos-ids)
                          'on-token       (if stream?
                                              (lambda (tid) (display (tokenizer 'decode (list tid) #f)))
                                              #f))))
      (when stream? (newline))
      (let lp ((xs out-ids) (skip n-p))
        (if (or (<= skip 0) (null? xs))
            (tokenizer 'decode xs #t)
            (lp (cdr xs) (- skip 1))))))
  (method (summary)
    (format "NemotronHModel(pattern=~s, layers=~a, hidden=~a, rope=~a, vocab=~a, dtype=~a, device=~a, params=~a)"
            pattern num-layers hidden-size use-rope? vocab-size dtype device (self 'num-parameters))))
