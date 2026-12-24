;; ============================================================================
;; packages/vision/dinov2.scm — Meta DINOv2 & DINOv3 Vision Foundation Models
;; ============================================================================
;;
;; Supports:
;;   - DINOv2 (`facebook/dinov2-{small,base,large,giant}`)
;;   - DINOv2 with Registers (`facebook/dinov2-with-registers-*`)
;;   - DINOv3 (`facebook/dinov3-vit*`) with axial 2D RoPE + register tokens + SwiGLU
;;   - Bicubic 2D positional embedding interpolation for arbitrary image resolutions
;;   - Multi-layer intermediate feature extraction (`forward-intermediate`) for DPT/Mask2Former

(define-class DINOAttention (Module)
  "Multi-head self-attention for DINOv2 / DINOv3 with optional 2D RoPE on patch tokens."
  (fields dim n-heads head-dim q-proj k-proj v-proj o-proj)
  (constructor (d nh . opts)
    (let* ((cfg   (%nn-parse-opts opts '((qkv-bias? . #t) (device . cpu) (dtype . float32) (lazy? . #f))))
           (qbias (dict-ref cfg 'qkv-bias? #t))
           (dev   (dict-ref cfg 'device 'cpu))
           (dt    (dict-ref cfg 'dtype 'float32))
           (lazy? (dict-ref cfg 'lazy? #f)))
      (setq dim      d
            n-heads  nh
            head-dim (quotient d nh)
            device   dev
            q-proj   (ZooLinear d d 'bias qbias 'device dev 'dtype dt 'lazy? lazy?)
            k-proj   (ZooLinear d d 'bias qbias 'device dev 'dtype dt 'lazy? lazy?)
            v-proj   (ZooLinear d d 'bias qbias 'device dev 'dtype dt 'lazy? lazy?)
            o-proj   (ZooLinear d d 'bias #t    'device dev 'dtype dt 'lazy? lazy?))))
  (method (submodules) (list q-proj k-proj v-proj o-proj))
  (method (forward x . rest)
    ;; Optional (cos-2d sin-2d num-prefix-tokens) for DINOv3 2D RoPE on patch tokens only
    (let* ((rope-cos (if (>= (length rest) 1) (list-ref rest 0) #f))
           (rope-sin (if (>= (length rest) 2) (list-ref rest 1) #f))
           (n-pfx    (if (>= (length rest) 3) (list-ref rest 2) 1))
           (B (x 'size 0))
           (N (x 'size 1))
           (q (((q-proj x) 'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (k (((k-proj x) 'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (v (((v-proj x) 'reshape (list B N n-heads head-dim)) 'transpose 1 2)))
      (when (and rope-cos rope-sin (> N n-pfx))
        (let* ((n-pat (- N n-pfx))
               (q-pfx (q 'narrow 2 0 n-pfx))
               (q-pat (zoo-apply-rope (q 'narrow 2 n-pfx n-pat) rope-cos rope-sin))
               (k-pfx (k 'narrow 2 0 n-pfx))
               (k-pat (zoo-apply-rope (k 'narrow 2 n-pfx n-pat) rope-cos rope-sin)))
          (setq q (tensor-cat (list q-pfx q-pat) 2)
                k (tensor-cat (list k-pfx k-pat) 2))))
      (let* ((y (nn-scaled-dot-product-attention q k v #f #f))
             (m (((y 'transpose 1 2) 'contiguous) 'reshape (list B N dim))))
        (o-proj m)))))

(define-class DINOBlock (Module)
  "DINOv2 / DINOv3 Transformer block with LayerScale and GELU or SwiGLU MLP."
  (fields use-swiglu? ln1 attn ls1 ln2 fc1 fc2 w-gate ls2)
  (constructor (dim n-heads mlp-ratio . opts)
    (let* ((cfg    (%nn-parse-opts opts '((use-swiglu? . #f) (ls-init . 1e-5) (eps . 1e-6)
                                          (device . cpu) (dtype . float32) (lazy? . #f))))
           (swi?   (dict-ref cfg 'use-swiglu? #f))
           (lsi    (dict-ref cfg 'ls-init 1e-5))
           (eps    (dict-ref cfg 'eps 1e-6))
           (dev    (dict-ref cfg 'device 'cpu))
           (dt     (dict-ref cfg 'dtype 'float32))
           (lazy?  (dict-ref cfg 'lazy? #f))
           (hid    (inexact->exact (round (* dim mlp-ratio)))))
      (setq use-swiglu? swi?
            device dev
            ln1    (ZooLayerNorm dim 'eps eps 'device dev 'dtype dt 'lazy? lazy?)
            attn   (DINOAttention dim n-heads 'device dev 'dtype dt 'lazy? lazy?)
            ls1    (ZooLayerScale dim 'init-val lsi 'device dev 'dtype dt 'lazy? lazy?)
            ln2    (ZooLayerNorm dim 'eps eps 'device dev 'dtype dt 'lazy? lazy?)
            fc1    (ZooLinear dim hid 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            w-gate (if swi? (ZooLinear dim hid 'bias #t 'device dev 'dtype dt 'lazy? lazy?) #f)
            fc2    (ZooLinear hid dim 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            ls2    (ZooLayerScale dim 'init-val lsi 'device dev 'dtype dt 'lazy? lazy?))))
  (method (submodules)
    (let ((base (list ln1 attn ls1 ln2 fc1 fc2 ls2)))
      (if w-gate (cons w-gate base) base)))
  (method (forward x . rest)
    (let* ((rc (if (>= (length rest) 1) (list-ref rest 0) #f))
           (rs (if (>= (length rest) 2) (list-ref rest 1) #f))
           (np (if (>= (length rest) 3) (list-ref rest 2) 1))
           (h  (+ x (ls1 (attn (ln1 x) rc rs np))))
           (h2 (ln2 h))
           (m  (if use-swiglu?
                   (fc2 (* (nn-silu (w-gate h2)) (fc1 h2)))
                   (fc2 (nn-gelu (fc1 h2))))))
      (+ h (ls2 m)))))

(define-class DINOv2Model (Module)
  "Meta DINOv2 / DINOv3 Vision Transformer backbone.
Supports register tokens (`num-register-tokens`), arbitrary input sizes via bicubic
positional embedding interpolation (DINOv2), or axial 2D RoPE (`use-rope-2d? #t`, DINOv3).
Methods:
  `(model x)`                           -> `[CLS]` embedding `[B, D]`
  `(model 'forward-features x)`         -> `#dict((cls ...) (registers ...) (patch-tokens ...) (grid (gh gw)))`
  `(model 'forward-intermediate x idxs)` -> list of patch feature tensors `[B, N, D]` at selected layers"
  (fields config img-size patch-size hidden-size num-layers num-heads num-registers
          use-rope-2d? use-swiglu? dtype
          patch-embed cls-token reg-tokens pos-embed blocks norm)
  (constructor (cfg-dict . opts)
    (let* ((ocfg  (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref ocfg 'device 'cpu))
           (dt    (dict-ref ocfg 'dtype 'float32))
           (lazy? (dict-ref ocfg 'lazy? #f))
           (mtype (dict-ref cfg-dict "model_type" "dinov2"))
           (isz   (dict-ref cfg-dict "image_size" 224))
           (psz   (dict-ref cfg-dict "patch_size" 14))
           (hs    (dict-ref cfg-dict "hidden_size" 384))
           (nl    (dict-ref cfg-dict "num_hidden_layers" 12))
           (nh    (dict-ref cfg-dict "num_attention_heads" 6))
           (nreg  (dict-ref cfg-dict "num_register_tokens" 0))
           (mr    (* 1.0 (dict-ref cfg-dict "mlp_ratio" 4.0)))
           (swi?  (or (dict-ref cfg-dict "use_swiglu_ffn" #f) (string=? mtype "dinov3_vit")))
           (r2d?  (or (dict-ref cfg-dict "use_rope_2d" #f) (string=? mtype "dinov3_vit")))
           (eps   (* 1.0 (dict-ref cfg-dict "layer_norm_eps" 1e-6)))
           (g0    (quotient isz psz))
           (np0   (* g0 g0)))
      (setq config        cfg-dict
            img-size      isz
            patch-size    psz
            hidden-size   hs
            num-layers    nl
            num-heads     nh
            num-registers nreg
            use-rope-2d?  (not (not r2d?))
            use-swiglu?   (not (not swi?))
            device        dev
            dtype         dt
            patch-embed (ZooConv2d 3 hs psz psz 0 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            cls-token   (if lazy? #f (((tensor-mul (tensor-randn (list 1 1 hs)) 0.02) 'to dt dev) 'requires-grad! #t))
            reg-tokens  (if (and (> nreg 0) (not lazy?))
                            (((tensor-mul (tensor-randn (list 1 nreg hs)) 0.02) 'to dt dev) 'requires-grad! #t)
                            #f)
            pos-embed   (if (or use-rope-2d? lazy?)
                            #f
                            (((tensor-mul (tensor-randn (list 1 (+ np0 1) hs)) 0.02) 'to dt dev) 'requires-grad! #t))
            blocks      (let lp ((i 0) (acc '()))
                          (if (>= i nl)
                              (reverse acc)
                              (lp (+ i 1)
                                  (cons (DINOBlock hs nh mr 'use-swiglu? swi? 'eps eps
                                                   'device dev 'dtype dt 'lazy? lazy?)
                                        acc))))
            norm        (ZooLayerNorm hs 'eps eps 'device dev 'dtype dt 'lazy? lazy?))))
  (method (set-cls-token! t)  (setq cls-token t) self)
  (method (set-reg-tokens! t) (setq reg-tokens t) self)
  (method (set-pos-embed! t)  (setq pos-embed t) self)
  (method (move-own-parameters! dev)
    (when (tensor? cls-token)  (setq cls-token  (%nn-leaf-tensor cls-token dev)))
    (when (tensor? reg-tokens) (setq reg-tokens (%nn-leaf-tensor reg-tokens dev)))
    (when (tensor? pos-embed)  (setq pos-embed  (%nn-leaf-tensor pos-embed dev)))
    self)
  (method (own-parameters)
    (let ((ps '()))
      (when (tensor? cls-token)  (set! ps (cons cls-token ps)))
      (when (tensor? reg-tokens) (set! ps (cons reg-tokens ps)))
      (when (tensor? pos-embed)  (set! ps (cons pos-embed ps)))
      (reverse ps)))
  (method (submodules) (cons patch-embed (append blocks (list norm))))

  (method (%interpolate-pos gh gw)
    ;; Bicubic interpolate patch positional embeddings from base grid -> (gh, gw)
    (let* ((np-base (- (pos-embed 'size 1) 1))
           (g0      (inexact->exact (round (sqrt (* 1.0 np-base)))))
           (cls-pe  (pos-embed 'narrow 1 0 1))
           (pat-pe  (pos-embed 'narrow 1 1 np-base)))
      (if (and (= gh g0) (= gw g0))
          pos-embed
          (let* ((p2d  ((pat-pe 'reshape (list 1 g0 g0 hidden-size)) 'permute '(0 3 1 2)))
                 (p-up (nn-interpolate (p2d 'to 'float32) (list gh gw) 'bicubic #f))
                 (p-fl (((p-up 'to (pos-embed 'dtype)) 'permute '(0 2 3 1)) 'reshape (list 1 (* gh gw) hidden-size))))
            (tensor-cat (list cls-pe p-fl) 1)))))

  (method (%prepare-tokens x)
    (let* ((B   (x 'size 0))
           (pe  (patch-embed x))                            ; [B, D, gh, gw]
           (gh  (pe 'size 2))
           (gw  (pe 'size 3))
           (seq ((pe 'flatten 2) 'transpose 1 2))           ; [B, gh*gw, D]
           (cls (cls-token 'expand (list B 1 hidden-size)))
           (tok0 (if use-rope-2d?
                     (if (and (> num-registers 0) reg-tokens)
                         (tensor-cat (list cls (reg-tokens 'expand (list B num-registers hidden-size)) seq) 1)
                         (tensor-cat (list cls seq) 1))
                     (let* ((pe-full (self '%interpolate-pos gh gw))
                            (cp      (+ (tensor-cat (list cls seq) 1) pe-full)))
                       (if (and (> num-registers 0) reg-tokens)
                           (tensor-cat (list (cp 'narrow 1 0 1)
                                             (reg-tokens 'expand (list B num-registers hidden-size))
                                             (cp 'narrow 1 1 (* gh gw)))
                                       1)
                           cp))))
           (rope (if use-rope-2d?
                     (zoo-make-rope-2d gh gw (quotient hidden-size num-heads) 'device (x 'device) 'dtype (x 'dtype))
                     #f)))
      (list tok0 gh gw rope)))

  (method (forward-intermediate x layer-indices)
    "Run DINOv2/DINOv3 and return list of normalized patch tokens `[B, gh*gw, D]` at `layer-indices`."
    (let* ((prep  (self '%prepare-tokens x))
           (h     (list-ref prep 0))
           (gh    (list-ref prep 1))
           (gw    (list-ref prep 2))
           (rope  (list-ref prep 3))
           (rc    (and rope (car rope)))
           (rs    (and rope (cdr rope)))
           (n-pfx (+ 1 num-registers))
           (np    (* gh gw))
           (out   '()))
      (let lp ((i 0) (bs blocks))
        (when (pair? bs)
          (setq h ((car bs) h rc rs n-pfx))
          (when (member i layer-indices)
            (let ((nh (norm h)))
              (set! out (cons (list (nh 'narrow 1 n-pfx np) (nh 'select 1 0) gh gw) out))))
          (lp (+ i 1) (cdr bs))))
      (reverse out)))

  (method (forward-features x)
    "Extract full DINOv2/DINOv3 features dict: `cls`, `registers`, `patch-tokens`, `grid`."
    (let* ((prep  (self '%prepare-tokens x))
           (h     (list-ref prep 0))
           (gh    (list-ref prep 1))
           (gw    (list-ref prep 2))
           (rope  (list-ref prep 3))
           (rc    (and rope (car rope)))
           (rs    (and rope (cdr rope)))
           (n-pfx (+ 1 num-registers)))
      (for-each (lambda (blk) (setq h (blk h rc rs n-pfx))) blocks)
      (setq h (norm h))
      (let ((d (make-dict)))
        (dict-set! d 'cls          (h 'select 1 0))
        (dict-set! d 'registers    (if (> num-registers 0) (h 'narrow 1 1 num-registers) #f))
        (dict-set! d 'patch-tokens (h 'narrow 1 n-pfx (* gh gw)))
        (dict-set! d 'grid         (list gh gw))
        d)))

  (method (forward x)
    "Return `[CLS]` embedding `[B, hidden-size]`."
    (dict-ref (self 'forward-features x) 'cls))

  (method (summary)
    (format "DINOv2Model(layers=~a, hidden=~a, patch=~a, regs=~a, rope2d=~a, params=~a)"
            num-layers hidden-size patch-size num-registers use-rope-2d? (self 'num-parameters))))

(define DINOv3Model DINOv2Model "Alias for `DINOv2Model` configured with 2D RoPE + registers + SwiGLU.")
