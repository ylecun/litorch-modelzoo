;; ============================================================================
;; packages/vision/vjepa.scm — Meta V-JEPA / V-JEPA 2 Spatiotemporal Video Model
;; ============================================================================
;;
;; Implements Meta's V-JEPA 2 (`facebook/vjepa2-vit*`) architecture:
;;   - 3D Tubelet Patch Embedding: `ZooConv3d(3 -> D, kernel=(tubelet, P, P), stride=(tubelet, P, P))`
;;   - Factorized 3D RoPE (`zoo-make-rope-3d`) over (T', H', W') grid
;;   - `VJEPA2Encoder`: Spatiotemporal ViT encoder over video clips `[B, C, T, H, W]`
;;   - `VJEPA2Predictor`: Narrow-bottleneck Transformer predicting masked latent patch tokens
;;   - `VJEPA2Model`: Complete encoder + predictor with JEPA L1 latent prediction loss helper

(define-class VJEPA2Block (Module)
  "V-JEPA 2 Transformer block with 3D factorized RoPE self-attention."
  (fields dim n-heads head-dim ln1 q-proj k-proj v-proj o-proj ln2 fc1 fc2)
  (constructor (d nh hid . opts)
    (let* ((cfg (%nn-parse-opts opts '((eps . 1e-6) (device . cpu) (dtype . float32) (lazy? . #f))))
           (dev (dict-ref cfg 'device 'cpu))
           (dt  (dict-ref cfg 'dtype 'float32))
           (lz  (dict-ref cfg 'lazy? #f))
           (eps (dict-ref cfg 'eps 1e-6)))
      (setq dim d n-heads nh head-dim (quotient d nh) device dev
            ln1    (ZooLayerNorm d 'eps eps 'device dev 'dtype dt 'lazy? lz)
            q-proj (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lz)
            k-proj (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lz)
            v-proj (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lz)
            o-proj (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lz)
            ln2    (ZooLayerNorm d 'eps eps 'device dev 'dtype dt 'lazy? lz)
            fc1    (ZooLinear d hid 'bias #t 'device dev 'dtype dt 'lazy? lz)
            fc2    (ZooLinear hid d 'bias #t 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (list ln1 q-proj k-proj v-proj o-proj ln2 fc1 fc2))
  (method (forward x rope-cos rope-sin)
    (let* ((B  (x 'size 0))
           (N  (x 'size 1))
           (h1 (ln1 x))
           (q0 (((q-proj h1) 'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (k0 (((k-proj h1) 'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (v  (((v-proj h1) 'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (q  (if rope-cos (zoo-apply-rope q0 rope-cos rope-sin) q0))
           (k  (if rope-cos (zoo-apply-rope k0 rope-cos rope-sin) k0))
           (y  (nn-scaled-dot-product-attention q k v #f #f))
           (m  (((y 'transpose 1 2) 'contiguous) 'reshape (list B N dim)))
           (x1 (+ x (o-proj m))))
      (+ x1 (fc2 (nn-gelu (fc1 (ln2 x1))))))))

(define-class VJEPA2Encoder (Module)
  "Meta V-JEPA 2 3D Spatiotemporal ViT Video Encoder (`[B, 3, T, H, W] -> [B, N, D]`)."
  (fields patch-size tubelet-size hidden-size num-layers num-heads dtype
          patch-embed blocks norm)
  (constructor (cfg-dict . opts)
    (let* ((ocfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev  (dict-ref ocfg 'device 'cpu))
           (dt   (dict-ref ocfg 'dtype 'float32))
           (lz   (dict-ref ocfg 'lazy? #f))
           (psz  (dict-ref cfg-dict "patch_size" 16))
           (tsz  (dict-ref cfg-dict "tubelet_size" 2))
           (hs   (dict-ref cfg-dict "hidden_size" 1024))
           (nl   (dict-ref cfg-dict "num_hidden_layers" 24))
           (nh   (dict-ref cfg-dict "num_attention_heads" 16))
           (mr   (* 1.0 (dict-ref cfg-dict "mlp_ratio" 4.0)))
           (hid  (inexact->exact (round (* hs mr))))
           (eps  (* 1.0 (dict-ref cfg-dict "layer_norm_eps" 1e-6))))
      (setq patch-size   psz
            tubelet-size tsz
            hidden-size  hs
            num-layers   nl
            num-heads    nh
            device       dev
            dtype        dt
            patch-embed (ZooConv3d 3 hs (list tsz psz psz) (list tsz psz psz) 0 'bias #t 'device dev 'dtype dt 'lazy? lz)
            blocks      (let lp ((i 0) (acc '()))
                          (if (>= i nl) (reverse acc)
                              (lp (+ i 1) (cons (VJEPA2Block hs nh hid 'eps eps 'device dev 'dtype dt 'lazy? lz) acc))))
            norm        (ZooLayerNorm hs 'eps eps 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (cons patch-embed (append blocks (list norm))))
  (method (forward-with-grid video)
    "Encode `[B, 3, T, H, W]` video tensor -> `(list tokens [B, N, D] (gt gh gw))`."
    (let* ((pe   (patch-embed video))                       ; [B, D, gt, gh, gw]
           (gt   (pe 'size 2))
           (gh   (pe 'size 3))
           (gw   (pe 'size 4))
           (h    ((pe 'flatten 2) 'transpose 1 2))          ; [B, gt*gh*gw, D]
           (rope (zoo-make-rope-3d gt gh gw (quotient hidden-size num-heads) 'device (video 'device) 'dtype (video 'dtype)))
           (rc   (car rope))
           (rs   (cdr rope)))
      (for-each (lambda (b) (setq h (b h rc rs))) blocks)
      (list (norm h) (list gt gh gw))))
  (method (forward video)
    (car (self 'forward-with-grid video))))

(define-class VJEPA2Predictor (Module)
  "Meta V-JEPA 2 Narrow-Bottleneck Masked Latent Predictor.
Takes context embeddings `[B, N_ctx, D_enc]` at `ctx-indices` and predicts target embeddings
`[B, N_tgt, D_enc]` at `tgt-indices` using 3D RoPE and a learnable `mask-token`."
  (fields enc-dim pred-dim num-layers num-heads dtype
          pred-embed mask-token blocks norm pred-proj)
  (constructor (cfg-dict . opts)
    (let* ((ocfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev  (dict-ref ocfg 'device 'cpu))
           (dt   (dict-ref ocfg 'dtype 'float32))
           (lz   (dict-ref ocfg 'lazy? #f))
           (ed   (dict-ref cfg-dict "hidden_size" 1024))
           (pd   (dict-ref cfg-dict "pred_hidden_size" 384))
           (nl   (dict-ref cfg-dict "pred_num_hidden_layers" 12))
           (nh   (dict-ref cfg-dict "pred_num_attention_heads" 12))
           (mr   (* 1.0 (dict-ref cfg-dict "pred_mlp_ratio" 4.0)))
           (hid  (inexact->exact (round (* pd mr))))
           (eps  (* 1.0 (dict-ref cfg-dict "layer_norm_eps" 1e-6))))
      (setq enc-dim    ed
            pred-dim   pd
            num-layers nl
            num-heads  nh
            device     dev
            dtype      dt
            pred-embed (ZooLinear ed pd 'bias #t 'device dev 'dtype dt 'lazy? lz)
            mask-token (if lz #f (((tensor-mul (tensor-randn (list 1 1 pd)) 0.02) 'to dt dev) 'requires-grad! #t))
            blocks     (let lp ((i 0) (acc '()))
                         (if (>= i nl) (reverse acc)
                             (lp (+ i 1) (cons (VJEPA2Block pd nh hid 'eps eps 'device dev 'dtype dt 'lazy? lz) acc))))
            norm       (ZooLayerNorm pd 'eps eps 'device dev 'dtype dt 'lazy? lz)
            pred-proj  (ZooLinear pd ed 'bias #t 'device dev 'dtype dt 'lazy? lz))))
  (method (set-mask-token! t) (setq mask-token t) self)
  (method (move-own-parameters! dev)
    (when (tensor? mask-token) (setq mask-token (%nn-leaf-tensor mask-token dev))) self)
  (method (own-parameters) (if (tensor? mask-token) (list mask-token) '()))
  (method (submodules) (cons pred-embed (append blocks (list norm pred-proj))))
  (method (forward ctx-feats ctx-idx tgt-idx grid)
    ;; ctx-feats: [B, N_ctx, enc-dim], ctx-idx: [N_ctx] int64, tgt-idx: [N_tgt] int64, grid: (gt gh gw)
    (let* ((B     (ctx-feats 'size 0))
           (n-ctx (ctx-idx 'numel))
           (n-tgt (tgt-idx 'numel))
           (gt    (list-ref grid 0))
           (gh    (list-ref grid 1))
           (gw    (list-ref grid 2))
           (rope  (zoo-make-rope-3d gt gh gw (quotient pred-dim num-heads) 'device (ctx-feats 'device) 'dtype (ctx-feats 'dtype)))
           (all-i (tensor-cat (list ctx-idx tgt-idx) 0))
           (rc    ((car rope) 'index-select 2 all-i))
           (rs    ((cdr rope) 'index-select 2 all-i))
           (c-emb (pred-embed ctx-feats))
           (m-emb (mask-token 'expand (list B n-tgt pred-dim)))
           (h     (tensor-cat (list c-emb m-emb) 1)))
      (for-each (lambda (b) (setq h (b h rc rs))) blocks)
      (let ((out (pred-proj (norm h))))
        (out 'narrow 1 n-ctx n-tgt)))))

(define-class VJEPA2Model (Module)
  "Meta V-JEPA 2 full Video Encoder + Masked Latent Predictor (`facebook/vjepa2-*`)."
  (fields config encoder predictor)
  (constructor (cfg-dict . opts)
    (let ((ocfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f)))))
      (setq config    cfg-dict
            device    (dict-ref ocfg 'device 'cpu)
            encoder   (apply VJEPA2Encoder   cfg-dict opts)
            predictor (apply VJEPA2Predictor cfg-dict opts))))
  (method (submodules) (list encoder predictor))
  (method (encode video) (encoder video))
  (method (predict video ctx-idx tgt-idx)
    "Encode `video` (`[B, 3, T, H, W]`), select `ctx-idx` context tokens, and predict `tgt-idx` latents.
Returns `#dict((pred-latents [B, N_tgt, D]) (target-latents [B, N_tgt, D]) (grid (gt gh gw)))`."
    (let* ((res   (encoder 'forward-with-grid video))
           (all   (car res))
           (grid  (cadr res))
           (ctx   (all 'index-select 1 ctx-idx))
           (tgt   (all 'index-select 1 tgt-idx))
           (pred  (predictor ctx ctx-idx tgt-idx grid))
           (d     (make-dict)))
      (dict-set! d 'pred-latents   pred)
      (dict-set! d 'target-latents (tgt 'detach))
      (dict-set! d 'grid           grid)
      d))
  (method (forward video) (encoder video))
  (method (summary)
    (format "VJEPA2Model(enc_hidden=~a, pred_hidden=~a, tubelet=~a, patch=~a, params=~a)"
            (field encoder 'hidden-size) (field predictor 'pred-dim)
            (field encoder 'tubelet-size) (field encoder 'patch-size)
            (self 'num-parameters))))
