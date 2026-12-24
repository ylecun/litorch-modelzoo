;; ============================================================================
;; packages/vision/clip.scm — OpenAI CLIP & Google SigLIP / SigLIP-2 Encoders
;; ============================================================================
;;
;; Provides:
;;   - `CLIPVisionEncoder`   : ViT with pre/post LayerNorm + CLS token
;;   - `CLIPTextEncoder`     : Causal Transformer text encoder + EOS projection
;;   - `CLIPModel`           : Contrastive dual encoder with learnable `logit-scale`
;;   - `SigLIPVisionEncoder` : ViT without CLS + Multihead Attention Pooling (MAP) head
;;   - `SigLIPModel`         : Sigmoid contrastive dual encoder with `logit-scale` + `logit-bias`

(define-class CLIPBlock (Module)
  "Standard Pre-LayerNorm CLIP / SigLIP Transformer block (optional causal mask)."
  (fields dim n-heads head-dim causal? ln1 q-proj k-proj v-proj o-proj ln2 fc1 fc2)
  (constructor (d nh hid . opts)
    (let* ((cfg   (%nn-parse-opts opts '((causal? . #f) (eps . 1e-5) (device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref cfg 'device 'cpu))
           (dt    (dict-ref cfg 'dtype 'float32))
           (lazy? (dict-ref cfg 'lazy? #f))
           (eps   (dict-ref cfg 'eps 1e-5)))
      (setq dim      d
            n-heads  nh
            head-dim (quotient d nh)
            causal?  (dict-ref cfg 'causal? #f)
            device   dev
            ln1      (ZooLayerNorm d 'eps eps 'device dev 'dtype dt 'lazy? lazy?)
            q-proj   (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            k-proj   (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            v-proj   (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            o-proj   (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            ln2      (ZooLayerNorm d 'eps eps 'device dev 'dtype dt 'lazy? lazy?)
            fc1      (ZooLinear d hid 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            fc2      (ZooLinear hid d 'bias #t 'device dev 'dtype dt 'lazy? lazy?))))
  (method (submodules) (list ln1 q-proj k-proj v-proj o-proj ln2 fc1 fc2))
  (method (forward x)
    (let* ((B  (x 'size 0))
           (N  (x 'size 1))
           (h1 (ln1 x))
           (q  (((q-proj h1) 'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (k  (((k-proj h1) 'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (v  (((v-proj h1) 'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (y  (nn-scaled-dot-product-attention q k v #f causal?))
           (m  (((y 'transpose 1 2) 'contiguous) 'reshape (list B N dim)))
           (x1 (+ x (o-proj m))))
      (+ x1 (fc2 (nn-gelu (fc1 (ln2 x1))))))))

(define-class CLIPVisionEncoder (Module)
  "OpenAI CLIP Vision Transformer encoder (`patch_embed + cls + pos_embed -> pre_ln -> blocks -> post_ln`)."
  (fields img-size patch-size hidden-size num-layers num-heads dtype
          patch-embed cls-emb pos-emb pre-ln blocks post-ln)
  (constructor (cfg-dict . opts)
    (let* ((ocfg  (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref ocfg 'device 'cpu))
           (dt    (dict-ref ocfg 'dtype 'float32))
           (lazy? (dict-ref ocfg 'lazy? #f))
           (isz   (dict-ref cfg-dict "image_size" 224))
           (psz   (dict-ref cfg-dict "patch_size" 16))
           (hs    (dict-ref cfg-dict "hidden_size" 768))
           (nl    (dict-ref cfg-dict "num_hidden_layers" 12))
           (nh    (dict-ref cfg-dict "num_attention_heads" 12))
           (inter (dict-ref cfg-dict "intermediate_size" (* 4 hs)))
           (eps   (* 1.0 (dict-ref cfg-dict "layer_norm_eps" 1e-5)))
           (np    (* (quotient isz psz) (quotient isz psz))))
      (setq img-size    isz
            patch-size  psz
            hidden-size hs
            num-layers  nl
            num-heads   nh
            device      dev
            dtype       dt
            patch-embed (ZooConv2d 3 hs psz psz 0 'bias #f 'device dev 'dtype dt 'lazy? lazy?)
            cls-emb     (if lazy? #f (((tensor-mul (tensor-randn (list hs)) 0.02) 'to dt dev) 'requires-grad! #t))
            pos-emb     (ZooEmbedding (+ np 1) hs 'device dev 'dtype dt 'lazy? lazy?)
            pre-ln      (ZooLayerNorm hs 'eps eps 'device dev 'dtype dt 'lazy? lazy?)
            blocks      (let lp ((i 0) (acc '()))
                          (if (>= i nl) (reverse acc)
                              (lp (+ i 1) (cons (CLIPBlock hs nh inter 'causal? #f 'eps eps 'device dev 'dtype dt 'lazy? lazy?) acc))))
            post-ln     (ZooLayerNorm hs 'eps eps 'device dev 'dtype dt 'lazy? lazy?))))
  (method (set-cls-emb! t) (setq cls-emb t) self)
  (method (move-own-parameters! dev)
    (when (tensor? cls-emb) (setq cls-emb (%nn-leaf-tensor cls-emb dev))) self)
  (method (own-parameters) (if (tensor? cls-emb) (list cls-emb) '()))
  (method (submodules) (cons patch-embed (cons pos-emb (cons pre-ln (append blocks (list post-ln))))))
  (method (forward-tokens x)
    "Return full normalized token sequence `[B, 1+N, D]` (used by LLaVA and CLIP)."
    (let* ((B   (x 'size 0))
           (pe  (patch-embed x))
           (seq ((pe 'flatten 2) 'transpose 1 2))
           (cls ((cls-emb 'reshape (list 1 1 hidden-size)) 'expand (list B 1 hidden-size)))
           (tok (tensor-cat (list cls seq) 1))
           (N   (tok 'size 1))
           (pid (tensor-arange 0 N 'dtype 'int64 'device (x 'device)))
           (h   (pre-ln (+ tok (pos-emb pid)))))
      (for-each (lambda (b) (setq h (b h))) blocks)
      (post-ln h)))
  (method (forward x)
    "Return pooled `[CLS]` embedding `[B, hidden-size]`."
    ((self 'forward-tokens x) 'select 1 0)))

(define-class CLIPTextEncoder (Module)
  "Causal Transformer text encoder for CLIP / SigLIP."
  (fields vocab-size max-len hidden-size num-layers num-heads causal? dtype
          tok-emb pos-emb blocks final-ln)
  (constructor (cfg-dict . opts)
    (let* ((ocfg  (%nn-parse-opts opts '((causal? . #t) (device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref ocfg 'device 'cpu))
           (dt    (dict-ref ocfg 'dtype 'float32))
           (lazy? (dict-ref ocfg 'lazy? #f))
           (vs    (dict-ref cfg-dict "vocab_size" 49408))
           (ml    (dict-ref cfg-dict "max_position_embeddings" 77))
           (hs    (dict-ref cfg-dict "hidden_size" 512))
           (nl    (dict-ref cfg-dict "num_hidden_layers" 12))
           (nh    (dict-ref cfg-dict "num_attention_heads" 8))
           (inter (dict-ref cfg-dict "intermediate_size" (* 4 hs)))
           (eps   (* 1.0 (dict-ref cfg-dict "layer_norm_eps" 1e-5))))
      (setq vocab-size  vs
            max-len     ml
            hidden-size hs
            num-layers  nl
            num-heads   nh
            causal?     (dict-ref ocfg 'causal? #t)
            device      dev
            dtype       dt
            tok-emb     (ZooEmbedding vs hs 'device dev 'dtype dt 'lazy? lazy?)
            pos-emb     (ZooEmbedding ml hs 'device dev 'dtype dt 'lazy? lazy?)
            blocks      (let lp ((i 0) (acc '()))
                          (if (>= i nl) (reverse acc)
                              (lp (+ i 1) (cons (CLIPBlock hs nh inter 'causal? causal? 'eps eps 'device dev 'dtype dt 'lazy? lazy?) acc))))
            final-ln    (ZooLayerNorm hs 'eps eps 'device dev 'dtype dt 'lazy? lazy?))))
  (method (submodules) (cons tok-emb (cons pos-emb (append blocks (list final-ln)))))
  (method (forward-hidden input-ids)
    (let* ((T   (input-ids 'size 1))
           (pid (tensor-arange 0 T 'dtype 'int64 'device (input-ids 'device)))
           (h   (+ (tok-emb input-ids) (pos-emb pid))))
      (for-each (lambda (b) (setq h (b h))) blocks)
      (final-ln h)))
  (method (forward input-ids)
    ;; Pool at last token position (EOS / max-index token)
    (let* ((h (self 'forward-hidden input-ids))
           (T (h 'size 1)))
      (h 'select 1 (- T 1)))))

(define-class SigLIPMAPHead (Module)
  "SigLIP Multihead Attention Pooling (MAP) head: learnable probe query cross-attending over patch tokens."
  (fields dim n-heads head-dim probe q-proj k-proj v-proj o-proj ln fc1 fc2)
  (constructor (d nh hid . opts)
    (let* ((cfg   (%nn-parse-opts opts '((eps . 1e-6) (device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref cfg 'device 'cpu))
           (dt    (dict-ref cfg 'dtype 'float32))
           (lazy? (dict-ref cfg 'lazy? #f))
           (eps   (dict-ref cfg 'eps 1e-6)))
      (setq dim      d
            n-heads  nh
            head-dim (quotient d nh)
            device   dev
            probe    (if lazy? #f (((tensor-mul (tensor-randn (list 1 1 d)) 0.02) 'to dt dev) 'requires-grad! #t))
            q-proj   (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            k-proj   (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            v-proj   (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            o-proj   (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            ln       (ZooLayerNorm d 'eps eps 'device dev 'dtype dt 'lazy? lazy?)
            fc1      (ZooLinear d hid 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            fc2      (ZooLinear hid d 'bias #t 'device dev 'dtype dt 'lazy? lazy?))))
  (method (set-probe! t) (setq probe t) self)
  (method (move-own-parameters! dev)
    (when (tensor? probe) (setq probe (%nn-leaf-tensor probe dev))) self)
  (method (own-parameters) (if (tensor? probe) (list probe) '()))
  (method (submodules) (list q-proj k-proj v-proj o-proj ln fc1 fc2))
  (method (forward x)
    (let* ((B  (x 'size 0))
           (N  (x 'size 1))
           (pr (probe 'expand (list B 1 dim)))
           (q  (((q-proj pr) 'reshape (list B 1 n-heads head-dim)) 'transpose 1 2))
           (k  (((k-proj x)  'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (v  (((v-proj x)  'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (y  (nn-scaled-dot-product-attention q k v #f #f))
           (m  (((y 'transpose 1 2) 'contiguous) 'reshape (list B 1 dim)))
           (h  (+ pr (o-proj m)))
           (h2 (+ h (fc2 (nn-gelu (fc1 (ln h)))))))
      (h2 'select 1 0))))

(define-class SigLIPVisionEncoder (Module)
  "Google SigLIP / SigLIP-2 Vision Transformer (no CLS token + optional MAP attention pooling head)."
  (fields img-size patch-size hidden-size num-layers num-heads dtype
          patch-embed pos-emb blocks post-ln map-head)
  (constructor (cfg-dict . opts)
    (let* ((ocfg  (%nn-parse-opts opts '((use-head? . #t) (device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref ocfg 'device 'cpu))
           (dt    (dict-ref ocfg 'dtype 'float32))
           (lazy? (dict-ref ocfg 'lazy? #f))
           (head? (dict-ref ocfg 'use-head? #t))
           (isz   (dict-ref cfg-dict "image_size" 224))
           (psz   (dict-ref cfg-dict "patch_size" 16))
           (hs    (dict-ref cfg-dict "hidden_size" 768))
           (nl    (dict-ref cfg-dict "num_hidden_layers" 12))
           (nh    (dict-ref cfg-dict "num_attention_heads" 12))
           (inter (dict-ref cfg-dict "intermediate_size" (* 4 hs)))
           (eps   (* 1.0 (dict-ref cfg-dict "layer_norm_eps" 1e-6)))
           (np    (* (quotient isz psz) (quotient isz psz))))
      (setq img-size    isz
            patch-size  psz
            hidden-size hs
            num-layers  nl
            num-heads   nh
            device      dev
            dtype       dt
            patch-embed (ZooConv2d 3 hs psz psz 0 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            pos-emb     (ZooEmbedding np hs 'device dev 'dtype dt 'lazy? lazy?)
            blocks      (let lp ((i 0) (acc '()))
                          (if (>= i nl) (reverse acc)
                              (lp (+ i 1) (cons (CLIPBlock hs nh inter 'causal? #f 'eps eps 'device dev 'dtype dt 'lazy? lazy?) acc))))
            post-ln     (ZooLayerNorm hs 'eps eps 'device dev 'dtype dt 'lazy? lazy?)
            map-head    (if head? (SigLIPMAPHead hs nh inter 'eps eps 'device dev 'dtype dt 'lazy? lazy?) #f))))
  (method (submodules)
    (let ((base (cons patch-embed (cons pos-emb (append blocks (list post-ln))))))
      (if map-head (append base (list map-head)) base)))
  (method (forward-tokens x)
    "Return normalized patch tokens `[B, N, D]` (used directly by PaliGemma & LLaVA-SigLIP)."
    (let* ((pe  (patch-embed x))
           (seq ((pe 'flatten 2) 'transpose 1 2))
           (N   (seq 'size 1))
           (pid (tensor-arange 0 N 'dtype 'int64 'device (x 'device)))
           (h   (+ seq (pos-emb pid))))
      (for-each (lambda (b) (setq h (b h))) blocks)
      (post-ln h)))
  (method (forward x)
    (let ((toks (self 'forward-tokens x)))
      (if map-head (map-head toks) (toks 'mean 1)))))

(define (%vis-l2-norm x)
  (/ x (+ (sqrt (((x 'pow 2.0) 'sum -1 #t) 'add 1e-12)) 0.0)))

(define-class CLIPModel (Module)
  "OpenAI CLIP / Google SigLIP dual-encoder vision-language model for zero-shot classification & retrieval."
  (fields config is-siglip? proj-dim dtype
          vision-model text-model visual-proj text-proj logit-scale logit-bias)
  (constructor (cfg-dict . opts)
    (let* ((ocfg  (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref ocfg 'device 'cpu))
           (dt    (dict-ref ocfg 'dtype 'float32))
           (lazy? (dict-ref ocfg 'lazy? #f))
           (mtype (dict-ref cfg-dict "model_type" "clip"))
           (sig?  (or (string=? mtype "siglip") (string=? mtype "siglip2")))
           (vcfg  (or (dict-ref cfg-dict "vision_config" #f) cfg-dict))
           (tcfg  (or (dict-ref cfg-dict "text_config" #f) cfg-dict))
           (vhs   (dict-ref vcfg "hidden_size" 768))
           (ths   (dict-ref tcfg "hidden_size" (if sig? vhs 512)))
           (pdim  (dict-ref cfg-dict "projection_dim" (if sig? vhs 512))))
      (setq config     cfg-dict
            is-siglip? sig?
            proj-dim   pdim
            device     dev
            dtype      dt
            vision-model (if sig?
                             (SigLIPVisionEncoder vcfg 'device dev 'dtype dt 'lazy? lazy?)
                             (CLIPVisionEncoder   vcfg 'device dev 'dtype dt 'lazy? lazy?))
            text-model   (CLIPTextEncoder tcfg 'causal? (not sig?) 'device dev 'dtype dt 'lazy? lazy?)
            visual-proj  (if sig? #f (ZooLinear vhs pdim 'bias #f 'device dev 'dtype dt 'lazy? lazy?))
            text-proj    (if sig?
                             (ZooLinear ths pdim 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
                             (ZooLinear ths pdim 'bias #f 'device dev 'dtype dt 'lazy? lazy?))
            logit-scale  (if lazy? #f (tensor-full '(1) (if sig? 2.3026 2.6592) 'dtype dt 'device dev 'requires-grad #t))
            logit-bias   (if (and sig? (not lazy?))
                             (tensor-full '(1) -10.0 'dtype dt 'device dev 'requires-grad #t)
                             #f))))
  (method (set-logit-scale! t) (setq logit-scale t) self)
  (method (set-logit-bias! t)  (setq logit-bias t) self)
  (method (move-own-parameters! dev)
    (when (tensor? logit-scale) (setq logit-scale (%nn-leaf-tensor logit-scale dev)))
    (when (tensor? logit-bias)  (setq logit-bias  (%nn-leaf-tensor logit-bias dev)))
    self)
  (method (own-parameters)
    (let ((ps '()))
      (when (tensor? logit-scale) (set! ps (cons logit-scale ps)))
      (when (tensor? logit-bias)  (set! ps (cons logit-bias ps)))
      (reverse ps)))
  (method (submodules)
    (let ((xs (list vision-model text-model text-proj)))
      (if visual-proj (cons visual-proj xs) xs)))
  (method (encode-image images)
    (let* ((f (vision-model images))
           (p (if visual-proj (visual-proj f) f)))
      (%vis-l2-norm p)))
  (method (encode-text input-ids)
    (%vis-l2-norm (text-proj (text-model input-ids))))
  (method (forward images input-ids)
    "Return `#dict((logits-per-image [B,M]) (logits-per-text [M,B]) (image-embeds ...) (text-embeds ...))`."
    (let* ((ie    (self 'encode-image images))
           (te    (self 'encode-text input-ids))
           (sc    (exp logit-scale))
           (lpi0  (* (tensor-matmul ie (te 'transpose 0 1)) sc))
           (lpi   (if logit-bias (+ lpi0 logit-bias) lpi0))
           (d     (make-dict)))
      (dict-set! d 'logits-per-image lpi)
      (dict-set! d 'logits-per-text  (lpi 'transpose 0 1))
      (dict-set! d 'image-embeds     ie)
      (dict-set! d 'text-embeds      te)
      d))
  (method (zero-shot-probs images input-ids)
    "Compute zero-shot image-text probabilities (softmax for CLIP, sigmoid for SigLIP)."
    (let ((lpi (dict-ref (self 'forward images input-ids) 'logits-per-image)))
      (if is-siglip? (nn-sigmoid lpi) (nn-softmax lpi -1))))
  (method (summary)
    (format "~a(proj_dim=~a, params=~a)"
            (if is-siglip? "SigLIPModel" "CLIPModel") proj-dim (self 'num-parameters))))

(define SigLIPModel CLIPModel "Alias for `CLIPModel` configured in SigLIP/SigLIP-2 mode.")
