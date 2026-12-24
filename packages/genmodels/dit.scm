;; ============================================================================
;; packages/genmodels/dit.scm — Diffusion Transformer (DiT, Peebles & Xie 2023)
;; ============================================================================

(define (%gen-modulate x shift scale)
  (+ (* x (+ scale 1.0)) shift))

(define-class AdaLNZeroBlock (Module)
  "DiT Adaptive LayerNorm-Zero Transformer block modulated by conditioning vector `c` (`[B, D]`).
Predicts `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)` via zero-initialized Linear."
  (fields dim n-heads head-dim ln1 q-proj k-proj v-proj o-proj ln2 fc1 fc2 ada-lin)
  (constructor (d nh hid . opts)
    (let* ((cfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev (dict-ref cfg 'device 'cpu))
           (dt  (dict-ref cfg 'dtype 'float32))
           (lz  (dict-ref cfg 'lazy? #f)))
      (setq dim d n-heads nh head-dim (quotient d nh) device dev
            ln1     (ZooLayerNorm d 'affine? #f 'eps 1e-6 'device dev 'dtype dt 'lazy? lz)
            q-proj  (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lz)
            k-proj  (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lz)
            v-proj  (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lz)
            o-proj  (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lz)
            ln2     (ZooLayerNorm d 'affine? #f 'eps 1e-6 'device dev 'dtype dt 'lazy? lz)
            fc1     (ZooLinear d hid 'bias #t 'device dev 'dtype dt 'lazy? lz)
            fc2     (ZooLinear hid d 'bias #t 'device dev 'dtype dt 'lazy? lz)
            ada-lin (ZooLinear d (* 6 d) 'bias #t 'device dev 'dtype dt 'lazy? lz))
      ;; Zero-init AdaLN-Zero gate/modulation projection for identity initialization
      (unless lz
        (no-grad
          ((field ada-lin 'weight) 'zero!)
          ((field ada-lin 'bias)   'zero!)))))
  (method (submodules) (list ln1 q-proj k-proj v-proj o-proj ln2 fc1 fc2 ada-lin))
  (method (forward x c . rest)
    (let* ((rc     (if (>= (length rest) 1) (list-ref rest 0) #f))
           (rs     (if (>= (length rest) 2) (list-ref rest 1) #f))
           (B      (x 'size 0))
           (N      (x 'size 1))
           (mods   ((ada-lin (nn-silu c)) 'unsqueeze 1))    ; [B, 1, 6*D]
           (sh-msa (mods 'narrow -1 0 dim))
           (sc-msa (mods 'narrow -1 dim dim))
           (gt-msa (mods 'narrow -1 (* 2 dim) dim))
           (sh-mlp (mods 'narrow -1 (* 3 dim) dim))
           (sc-mlp (mods 'narrow -1 (* 4 dim) dim))
           (gt-mlp (mods 'narrow -1 (* 5 dim) dim))
           (h1     (%gen-modulate (ln1 x) sh-msa sc-msa))
           (q0     (((q-proj h1) 'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (k0     (((k-proj h1) 'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (v      (((v-proj h1) 'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (q      (if rc (zoo-apply-rope q0 rc rs) q0))
           (k      (if rc (zoo-apply-rope k0 rc rs) k0))
           (y      (nn-scaled-dot-product-attention q k v #f #f))
           (m      (((y 'transpose 1 2) 'contiguous) 'reshape (list B N dim)))
           (x1     (+ x (* gt-msa (o-proj m))))
           (h2     (%gen-modulate (ln2 x1) sh-mlp sc-mlp)))
      (+ x1 (* gt-mlp (fc2 (nn-gelu (fc1 h2))))))))

(define-class DiTModel (Module)
  "Diffusion Transformer (DiT, Peebles & Xie 2023) with AdaLN-Zero conditioning, 2D RoPE,
class-conditional CFG, and built-in Rectified Flow / ODE sampling (`sample-flow`)."
  (fields config in-ch out-ch patch-size hidden-size num-layers num-heads num-classes dtype
          patch-embed t-embed y-embed blocks final-ln final-ada final-proj)
  (constructor (cfg-dict . opts)
    (let* ((ocfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev  (dict-ref ocfg 'device 'cpu))
           (dt   (dict-ref ocfg 'dtype 'float32))
           (lz   (dict-ref ocfg 'lazy? #f))
           (ic   (dict-ref cfg-dict "in_channels" 4))
           (oc   (dict-ref cfg-dict "out_channels" ic))
           (psz  (dict-ref cfg-dict "patch_size" 2))
           (hs   (dict-ref cfg-dict "hidden_size" 384))
           (nl   (dict-ref cfg-dict "num_hidden_layers" 12))
           (nh   (dict-ref cfg-dict "num_attention_heads" 6))
           (nc   (dict-ref cfg-dict "num_classes" 1000))
           (hid  (inexact->exact (round (* hs (* 1.0 (dict-ref cfg-dict "mlp_ratio" 4.0)))))))
      (setq config      cfg-dict
            in-ch       ic
            out-ch      oc
            patch-size  psz
            hidden-size hs
            num-layers  nl
            num-heads   nh
            num-classes nc
            device      dev
            dtype       dt
            patch-embed (ZooConv2d ic hs psz psz 0 'device dev 'dtype dt 'lazy? lz)
            t-embed     (SinusoidalTimestepEmbed hs 'freq-dim 256 'device dev 'dtype dt 'lazy? lz)
            ;; +1 extra class index for classifier-free guidance unconditional null label
            y-embed     (ZooEmbedding (+ nc 1) hs 'device dev 'dtype dt 'lazy? lz)
            blocks      (let lp ((i 0) (acc '()))
                          (if (>= i nl) (reverse acc)
                              (lp (+ i 1) (cons (AdaLNZeroBlock hs nh hid 'device dev 'dtype dt 'lazy? lz) acc))))
            final-ln    (ZooLayerNorm hs 'affine? #f 'eps 1e-6 'device dev 'dtype dt 'lazy? lz)
            final-ada   (ZooLinear hs (* 2 hs) 'bias #t 'device dev 'dtype dt 'lazy? lz)
            final-proj  (ZooLinear hs (* psz psz oc) 'bias #t 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules)
    (append (list patch-embed t-embed y-embed final-ln final-ada final-proj) blocks))
  (method (unpatchify seq gh gw)
    ;; seq: [B, gh*gw, P*P*C] -> [B, C, gh*P, gw*P]
    (let* ((B  (seq 'size 0))
           (P  patch-size)
           (x5 (seq 'reshape (list B gh gw P P out-ch))))
      (((x5 'permute '(0 5 1 3 2 4)) 'contiguous) 'reshape (list B out-ch (* gh P) (* gw P)))))
  (method (forward x t y)
    "Predict noise/velocity `[B, out_ch, H, W]` from noisy latent `x`, timesteps `t` (`[B]`), and class labels `y` (`[B]`)."
    (let* ((pe   (patch-embed x))                           ; [B, D, gh, gw]
           (gh   (pe 'size 2))
           (gw   (pe 'size 3))
           (h    ((pe 'flatten 2) 'transpose 1 2))          ; [B, N, D]
           (c    (+ (t-embed t) (y-embed y)))               ; [B, D]
           (rope (zoo-make-rope-2d gh gw (quotient hidden-size num-heads) 'device (x 'device) 'dtype (x 'dtype)))
           (rc   (car rope))
           (rs   (cdr rope)))
      (for-each (lambda (b) (setq h (b h c rc rs))) blocks)
      (let* ((fm  ((final-ada (nn-silu c)) 'unsqueeze 1))
             (sh  (fm 'narrow -1 0 hidden-size))
             (sc  (fm 'narrow -1 hidden-size hidden-size))
             (out (final-proj (%gen-modulate (final-ln h) sh sc))))
        (self 'unpatchify out gh gw))))
  (method (sample-flow z-init labels . opts)
    "Integrate Rectified Flow ODE `dx/dt = v_theta(x, t, y)` from t=0 (noise) to t=1 (data)
with optional Classifier-Free Guidance `'cfg-scale`."
    (let* ((cfg    (%nn-parse-opts opts '((steps . 20) (cfg-scale . 1.0))))
           (steps  (dict-ref cfg 'steps 20))
           (w      (* 1.0 (dict-ref cfg 'cfg-scale 1.0)))
           (B      (z-init 'size 0))
           (dt-sz  (/ 1.0 (* 1.0 steps)))
           (null-y (tensor-full (list B) num-classes 'dtype 'int64 'device (z-init 'device))))
      (no-grad
        (let lp ((s 0) (z z-init))
          (if (>= s steps)
              z
              (let* ((t-val (/ (* 1.0 s) (* 1.0 steps)))
                     (t-ten (tensor-full (list B) t-val 'dtype (z 'dtype) 'device (z 'device)))
                     (v     (if (> w 1.0)
                                (let ((vc (self 'forward z t-ten labels))
                                      (vu (self 'forward z t-ten null-y)))
                                  (+ vu (* (- vc vu) w)))
                                (self 'forward z t-ten labels))))
                (lp (+ s 1) (+ z (* v dt-sz)))))))))
  (method (summary)
    (format "DiTModel(in_ch=~a, patch=~a, hidden=~a, layers=~a, classes=~a, params=~a)"
            in-ch patch-size hidden-size num-layers num-classes (self 'num-parameters))))
