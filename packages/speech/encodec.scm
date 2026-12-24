;; ============================================================================
;; packages/speech/encodec.scm — Meta EnCodec & Descript Audio Codec (DAC)
;; ============================================================================
;;
;; Full neural audio codec with SEANet 1D CNN encoder/decoder + Residual Vector
;; Quantizer (RVQ) using straight-through gradient estimation!

(define-class SEANetResBlock (Module)
  "Residual dilated 1D Conv block for SEANet (EnCodec / DAC)."
  (fields conv1 conv2)
  (constructor (ch dilation . opts)
    (let* ((cfg (%nn-parse-opts opts '((compress . 2) (device . cpu) (dtype . float32) (lazy? . #f))))
           (hid (max 1 (quotient ch (dict-ref cfg 'compress 2))))
           (dev (dict-ref cfg 'device 'cpu))
           (dt  (dict-ref cfg 'dtype 'float32))
           (lz  (dict-ref cfg 'lazy? #f)))
      (setq device dev
            conv1 (ZooConv1d ch hid 3 1 dilation 'dilation dilation 'device dev 'dtype dt 'lazy? lz)
            conv2 (ZooConv1d hid ch 1 1 0 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (list conv1 conv2))
  (method (forward x)
    (+ x (conv2 (nn-elu (conv1 (nn-elu x)))))))

(define-class ResidualVectorQuantizer (Module)
  "Multi-codebook Residual Vector Quantizer (RVQ) with straight-through gradient estimator
and commitment loss (Zeghidour et al. SoundStream / Defossez et al. EnCodec / Kumar et al. DAC)."
  (fields num-quantizers codebook-size dim codebooks)
  (constructor (nq cb-size d . opts)
    (let* ((cfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev (dict-ref cfg 'device 'cpu))
           (dt  (dict-ref cfg 'dtype 'float32))
           (lz  (dict-ref cfg 'lazy? #f)))
      (setq num-quantizers nq
            codebook-size  cb-size
            dim            d
            device         dev
            codebooks      (let lp ((i 0) (acc '()))
                             (if (>= i nq) (reverse acc)
                                 (lp (+ i 1) (cons (ZooEmbedding cb-size d 'device dev 'dtype dt 'lazy? lz) acc)))))))
  (method (submodules) codebooks)
  (method (encode z)
    "Quantize latent `[B, D, T]` into `(list z-quantized codes [B, Q, T] commit-loss)`."
    (let* ((B   (z 'size 0))
           (T   (z 'size 2))
           (zt  ((z 'transpose 1 2) 'contiguous))           ; [B, T, D]
           (res zt)
           (q-sum (tensor-zeros (list B T dim) 'dtype (z 'dtype) 'device (z 'device)))
           (codes-list '())
           (loss-acc   (tensor-zeros '(1) 'dtype 'float32 'device (z 'device))))
      (for-each
        (lambda (cb)
          (let* ((w    (field cb 'weight))                  ; [K, D]
                 (rf   (res 'reshape (list (* B T) dim)))   ; [N, D]
                 ;; ||r - e||^2 = ||r||^2 + ||e||^2 - 2 r e^T
                 (r2   ((rf 'pow 2.0) 'sum -1 #t))          ; [N, 1]
                 (w2   (((w 'pow 2.0) 'sum -1) 'unsqueeze 0)) ; [1, K]
                 (dist (- (+ r2 w2) (* (tensor-matmul rf (w 'transpose 0 1)) 2.0)))
                 (idx  ((dist 'argmin -1) 'reshape (list B T))) ; [B, T] int64
                 (q    (cb idx))                            ; [B, T, D]
                 (cl   (((res 'sub (q 'detach)) 'pow 2.0) 'mean)))
            ;; Straight-through estimator: forward = q, backward flows through res
            (let ((q-st (+ res ((q 'sub res) 'detach))))
              (setq q-sum (+ q-sum q-st)
                    res   (- res q)
                    loss-acc (+ loss-acc (cl 'to 'float32))
                    codes-list (cons idx codes-list)))))
        codebooks)
      (list ((q-sum 'transpose 1 2) 'contiguous)
            (tensor-stack (reverse codes-list) 1)           ; [B, Q, T]
            (/ loss-acc (* 1.0 num-quantizers)))))
  (method (decode codes)
    "Reconstruct continuous latent `[B, D, T]` from discrete codebook indices `[B, Q, T]`."
    (let ((B (codes 'size 0))
          (T (codes 'size 2))
          (acc #f))
      (let lp ((i 0) (cbs codebooks))
        (when (pair? cbs)
          (let ((e ((car cbs) (codes 'select 1 i))))        ; [B, T, D]
            (setq acc (if acc (+ acc e) e)))
          (lp (+ i 1) (cdr cbs))))
      ((acc 'transpose 1 2) 'contiguous))))

(define-class EnCodecModel (Module)
  "Meta EnCodec / Descript Audio Codec (DAC) neural audio codec:
SEANet 1D CNN Encoder -> Residual Vector Quantizer (RVQ) -> SEANet ConvTranspose1d Decoder."
  (fields config channels hidden-dim ratios num-quantizers codebook-size
          enc-in enc-stages enc-out quantizer dec-in dec-stages dec-out)
  (constructor (cfg-dict . opts)
    (let* ((ocfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev  (dict-ref ocfg 'device 'cpu))
           (dt   (dict-ref ocfg 'dtype 'float32))
           (lz   (dict-ref ocfg 'lazy? #f))
           (ach  (dict-ref cfg-dict "audio_channels" 1))
           (nf   (dict-ref cfg-dict "num_filters" 32))
           (hdim (dict-ref cfg-dict "hidden_size" 128))
           (rats (dict-ref cfg-dict "upsampling_ratios" '(8 5 4 2)))
           (nq   (dict-ref cfg-dict "num_quantizers" 4))
           (cbs  (dict-ref cfg-dict "codebook_size" 1024))
           (enc-r (reverse rats))
           (e-st '())
           (cur  nf))
      ;; Build encoder stages
      (for-each
        (lambda (r)
          (let ((nxt (* cur 2)))
            (set! e-st (cons (list (SEANetResBlock cur 1 'device dev 'dtype dt 'lazy? lz)
                                   (ZooConv1d cur nxt (* 2 r) r (quotient r 2) 'device dev 'dtype dt 'lazy? lz))
                             e-st))
            (set! cur nxt)))
        enc-r)
      ;; Build symmetric decoder stages
      (let ((d-st '())
            (dcur cur))
        (for-each
          (lambda (r)
            (let ((nxt (quotient dcur 2)))
              (set! d-st (cons (list (ZooConvTranspose1d dcur nxt (* 2 r) r (quotient r 2) 'device dev 'dtype dt 'lazy? lz)
                                     (SEANetResBlock nxt 1 'device dev 'dtype dt 'lazy? lz))
                               d-st))
              (set! dcur nxt)))
          rats)
        (setq config         cfg-dict
              channels       ach
              hidden-dim     hdim
              ratios         rats
              num-quantizers nq
              codebook-size  cbs
              device         dev
              enc-in     (ZooConv1d ach nf 7 1 3 'device dev 'dtype dt 'lazy? lz)
              enc-stages (reverse e-st)
              enc-out    (ZooConv1d cur hdim 3 1 1 'device dev 'dtype dt 'lazy? lz)
              quantizer  (ResidualVectorQuantizer nq cbs hdim 'device dev 'dtype dt 'lazy? lz)
              dec-in     (ZooConv1d hdim cur 3 1 1 'device dev 'dtype dt 'lazy? lz)
              dec-stages (reverse d-st)
              dec-out    (ZooConv1d dcur ach 7 1 3 'device dev 'dtype dt 'lazy? lz)))))
  (method (submodules)
    (let ((xs (list enc-in enc-out quantizer dec-in dec-out)))
      (for-each (lambda (p) (set! xs (append xs p))) enc-stages)
      (for-each (lambda (p) (set! xs (append xs p))) dec-stages)
      xs))
  (method (encode-latent wav)
    (let ((h (enc-in wav)))
      (for-each (lambda (st)
                  (setq h ((cadr st) (nn-elu ((car st) h)))))
                enc-stages)
      (enc-out (nn-elu h))))
  (method (decode-latent z)
    (let ((h (dec-in z)))
      (for-each (lambda (st)
                  (setq h ((cadr st) ((car st) (nn-elu h)))))
                dec-stages)
      (dec-out (nn-elu h))))
  (method (encode wav)
    "Encode audio waveform `[B, C, L]` -> discrete RVQ codes `[B, num-quantizers, T']`."
    (cadr (quantizer 'encode (self 'encode-latent wav))))
  (method (decode codes)
    "Decode discrete RVQ codes `[B, num-quantizers, T']` -> reconstructed waveform `[B, C, L']`."
    (self 'decode-latent (quantizer 'decode codes)))
  (method (forward wav)
    "Full encode -> RVQ -> decode pass returning `#dict((recon ...) (codes ...) (vq-loss ...))`."
    (let* ((z   (self 'encode-latent wav))
           (q   (quantizer 'encode z))
           (rec (self 'decode-latent (car q)))
           (d   (make-dict)))
      (dict-set! d 'recon   rec)
      (dict-set! d 'codes   (cadr q))
      (dict-set! d 'vq-loss (caddr q))
      d))
  (method (summary)
    (format "EnCodecModel(ch=~a, hidden=~a, quantizers=~a, codebook=~a, params=~a)"
            channels hidden-dim num-quantizers codebook-size (self 'num-parameters))))

(define DACModel EnCodecModel "Alias for `EnCodecModel` (Descript Audio Codec SEANet+RVQ architecture).")
