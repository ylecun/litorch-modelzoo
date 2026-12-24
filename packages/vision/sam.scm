;; ============================================================================
;; packages/vision/sam.scm — Meta Segment Anything (SAM / SAM-2) Architecture
;; ============================================================================
;;
;; Full promptable segmentation model in LiTorch:
;;   - `SAMImageEncoder`  : ViT image encoder + 256-ch FPN neck
;;   - `SAMPromptEncoder` : Random Fourier 2D positional encoding for points, boxes & masks
;;   - `SAMMaskDecoder`   : Two-Way Transformer + ConvTranspose2d upscaler + mask/IoU hypernetworks
;;   - `SAMModel`         : End-to-end `(sam 'encode-image img)` + `(sam 'predict-masks ...)`

(define-class SAMLayerNorm2d (Module)
  "Channels-first 2D LayerNorm over `[B, C, H, W]` used in SAM's neck and mask decoder."
  (fields ln)
  (constructor (nc . opts)
    (setq ln (apply ZooLayerNorm nc opts)))
  (method (submodules) (list ln))
  (method (forward x)
    ((ln (x 'permute '(0 2 3 1))) 'permute '(0 3 1 2))))

(define-class SAMImageEncoder (Module)
  "SAM ViT Image Encoder with 2D spatial positional embeddings and Conv2d neck -> `[B, out-ch, H/P, W/P]`."
  (fields img-size patch-size embed-dim out-ch num-layers num-heads dtype
          patch-embed pos-embed blocks neck1 neck-ln1 neck2 neck-ln2)
  (constructor (cfg-dict . opts)
    (let* ((ocfg  (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref ocfg 'device 'cpu))
           (dt    (dict-ref ocfg 'dtype 'float32))
           (lazy? (dict-ref ocfg 'lazy? #f))
           (isz   (dict-ref cfg-dict "image_size" 256))
           (psz   (dict-ref cfg-dict "patch_size" 16))
           (ed    (dict-ref cfg-dict "hidden_size" 256))
           (oc    (dict-ref cfg-dict "output_channels" 256))
           (nl    (dict-ref cfg-dict "num_hidden_layers" 4))
           (nh    (dict-ref cfg-dict "num_attention_heads" 8))
           (inter (dict-ref cfg-dict "mlp_dim" (* 4 ed)))
           (g     (quotient isz psz)))
      (setq img-size    isz
            patch-size  psz
            embed-dim   ed
            out-ch      oc
            num-layers  nl
            num-heads   nh
            device      dev
            dtype       dt
            patch-embed (ZooConv2d 3 ed psz psz 0 'bias #t 'device dev 'dtype dt 'lazy? lazy?)
            pos-embed   (if lazy? #f (((tensor-mul (tensor-randn (list 1 ed g g)) 0.02) 'to dt dev) 'requires-grad! #t))
            blocks      (let lp ((i 0) (acc '()))
                          (if (>= i nl) (reverse acc)
                              (lp (+ i 1) (cons (CLIPBlock ed nh inter 'causal? #f 'eps 1e-6 'device dev 'dtype dt 'lazy? lazy?) acc))))
            neck1       (ZooConv2d ed oc 1 1 0 'bias #f 'device dev 'dtype dt 'lazy? lazy?)
            neck-ln1    (SAMLayerNorm2d oc 'eps 1e-6 'device dev 'dtype dt 'lazy? lazy?)
            neck2       (ZooConv2d oc oc 3 1 1 'bias #f 'device dev 'dtype dt 'lazy? lazy?)
            neck-ln2    (SAMLayerNorm2d oc 'eps 1e-6 'device dev 'dtype dt 'lazy? lazy?))))
  (method (set-pos-embed! t) (setq pos-embed t) self)
  (method (move-own-parameters! dev)
    (when (tensor? pos-embed) (setq pos-embed (%nn-leaf-tensor pos-embed dev))) self)
  (method (own-parameters) (if (tensor? pos-embed) (list pos-embed) '()))
  (method (submodules) (cons patch-embed (append blocks (list neck1 neck-ln1 neck2 neck-ln2))))
  (method (forward x)
    (let* ((B   (x 'size 0))
           (pe  (patch-embed x))                            ; [B, ed, gh, gw]
           (gh  (pe 'size 2))
           (gw  (pe 'size 3))
           (p2  (if (and (= gh (pos-embed 'size 2)) (= gw (pos-embed 'size 3)))
                    pos-embed
                    ((nn-interpolate (pos-embed 'to 'float32) (list gh gw) 'bilinear #f) 'to (pe 'dtype))))
           (h   (((+ pe p2) 'flatten 2) 'transpose 1 2)))   ; [B, gh*gw, ed]
      (for-each (lambda (b) (setq h (b h))) blocks)
      (let ((feat (((h 'transpose 1 2) 'contiguous) 'reshape (list B embed-dim gh gw))))
        (neck-ln2 (neck2 (neck-ln1 (neck1 feat))))))))

(define-class SAMPromptEncoder (Module)
  "Encodes sparse point/box coordinates (Fourier 2D PE + learned label embeddings)
and dense mask prompts into SAM's `embed-dim` space."
  (fields embed-dim img-size grid-size dtype pe-matrix point-embs not-a-point-emb no-mask-emb mask-down)
  (constructor (ed isz gsz . opts)
    (let* ((cfg   (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref cfg 'device 'cpu))
           (dt    (dict-ref cfg 'dtype 'float32))
           (lazy? (dict-ref cfg 'lazy? #f)))
      (setq embed-dim ed
            img-size  isz
            grid-size gsz
            device    dev
            dtype     dt
            pe-matrix       (if lazy? #f ((tensor-randn (list 2 (quotient ed 2))) 'to dt dev))
            ;; 4 learned embeddings: bg-point(0), fg-point(1), box-top-left(2), box-bottom-right(3)
            point-embs      (ZooEmbedding 4 ed 'device dev 'dtype dt 'lazy? lazy?)
            not-a-point-emb (ZooEmbedding 1 ed 'device dev 'dtype dt 'lazy? lazy?)
            no-mask-emb     (ZooEmbedding 1 ed 'device dev 'dtype dt 'lazy? lazy?)
            mask-down       (Sequential
                              (ZooConv2d 1 4 2 2 0 'device dev 'dtype dt 'lazy? lazy?)
                              (SAMLayerNorm2d 4 'device dev 'dtype dt 'lazy? lazy?)
                              (GELU)
                              (ZooConv2d 4 16 2 2 0 'device dev 'dtype dt 'lazy? lazy?)
                              (SAMLayerNorm2d 16 'device dev 'dtype dt 'lazy? lazy?)
                              (GELU)
                              (ZooConv2d 16 ed 1 1 0 'device dev 'dtype dt 'lazy? lazy?)))))
  (method (set-pe-matrix! t) (setq pe-matrix t) self)
  (method (submodules) (list point-embs not-a-point-emb no-mask-emb mask-down))
  (method (encode-coords coords-norm)
    ;; coords-norm: [..., 2] in [0, 1] -> [..., embed-dim]
    (let* ((c2   (- (* coords-norm 2.0) 1.0))
           (proj (* (tensor-matmul c2 pe-matrix) 6.283185307179586)))
      (tensor-cat (list (sin proj) (cos proj)) -1)))
  (method (dense-pe gh gw)
    "Return `[1, embed-dim, gh, gw]` 2D Fourier positional encoding for image feature grid."
    (let* ((ys  (/ (+ (tensor-arange 0 gh 'dtype dtype 'device device) 0.5) (* 1.0 gh)))
           (xs  (/ (+ (tensor-arange 0 gw 'dtype dtype 'device device) 0.5) (* 1.0 gw)))
           (gy  ((ys 'reshape (list gh 1)) 'expand (list gh gw)))
           (gx  ((xs 'reshape (list 1 gw)) 'expand (list gh gw)))
           (crd (tensor-stack (list gx gy) -1))             ; [gh, gw, 2]
           (pe  (self 'encode-coords crd)))                 ; [gh, gw, ed]
      ((pe 'permute '(2 0 1)) 'unsqueeze 0)))
  (method (forward B gh gw . opts)
    "Encode optional `'points [B, P, 2]`, `'point-labels [B, P]`, `'boxes [B, 4]`, `'masks [B, 1, H_m, W_m]`.
Returns `(cons sparse-embeddings [B, S, ed] dense-embeddings [B, ed, gh, gw])`."
    (let* ((cfg    (%nn-parse-opts opts '((points . #f) (point-labels . #f) (boxes . #f) (masks . #f))))
           (pts    (dict-ref cfg 'points #f))
           (plabs  (dict-ref cfg 'point-labels #f))
           (boxes  (dict-ref cfg 'boxes #f))
           (masks  (dict-ref cfg 'masks #f))
           (sparse '()))
      (when (and pts plabs)
        (let* ((cn   (/ (pts 'to dtype) (* 1.0 img-size)))
               (pe   (self 'encode-coords cn))
               (le   (point-embs ((plabs 'clamp 0 3) 'to 'int64))))
          (set! sparse (cons (+ pe le) sparse))))
      (when boxes
        ;; boxes: [B, 4] -> [B, 2, 2] (top-left, bottom-right)
        (let* ((b2  (/ ((boxes 'to dtype) 'reshape (list B 2 2)) (* 1.0 img-size)))
               (pe  (self 'encode-coords b2))
               (lid ((tensor '(2 3) 'dtype 'int64 'device device) 'reshape '(1 2)))
               (le  (point-embs (lid 'expand (list B 2)))))
          (set! sparse (cons (+ pe le) sparse))))
      (let* ((sp-t  (if (pair? sparse)
                        (tensor-cat (reverse sparse) 1)
                        ((not-a-point-emb (tensor '((0)) 'dtype 'int64 'device device)) 'expand (list B 1 embed-dim))))
             (dn-t  (if masks
                        (let ((m (mask-down masks)))
                          (if (and (= (m 'size 2) gh) (= (m 'size 3) gw))
                              m
                              ((nn-interpolate (m 'to 'float32) (list gh gw) 'bilinear #f) 'to dtype)))
                        (((no-mask-emb (tensor '(0) 'dtype 'int64 'device device)) 'reshape (list 1 embed-dim 1 1))
                         'expand (list B embed-dim gh gw)))))
        (cons sp-t dn-t)))))

(define-class SAMTwoWayBlock (Module)
  "SAM Two-Way Transformer block: token self-attn -> token-to-image cross-attn -> MLP -> image-to-token cross-attn."
  (fields dim n-heads head-dim
          sa-q sa-k sa-v sa-o ln1
          t2i-q t2i-k t2i-v t2i-o ln2
          fc1 fc2 ln3
          i2t-q i2t-k i2t-v i2t-o ln4)
  (constructor (d nh hid . opts)
    (let* ((cfg   (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref cfg 'device 'cpu))
           (dt    (dict-ref cfg 'dtype 'float32))
           (lazy? (dict-ref cfg 'lazy? #f)))
      (setq dim d n-heads nh head-dim (quotient d nh) device dev
            sa-q  (ZooLinear d d 'device dev 'dtype dt 'lazy? lazy?)
            sa-k  (ZooLinear d d 'device dev 'dtype dt 'lazy? lazy?)
            sa-v  (ZooLinear d d 'device dev 'dtype dt 'lazy? lazy?)
            sa-o  (ZooLinear d d 'device dev 'dtype dt 'lazy? lazy?)
            ln1   (ZooLayerNorm d 'device dev 'dtype dt 'lazy? lazy?)
            t2i-q (ZooLinear d d 'device dev 'dtype dt 'lazy? lazy?)
            t2i-k (ZooLinear d d 'device dev 'dtype dt 'lazy? lazy?)
            t2i-v (ZooLinear d d 'device dev 'dtype dt 'lazy? lazy?)
            t2i-o (ZooLinear d d 'device dev 'dtype dt 'lazy? lazy?)
            ln2   (ZooLayerNorm d 'device dev 'dtype dt 'lazy? lazy?)
            fc1   (ZooLinear d hid 'device dev 'dtype dt 'lazy? lazy?)
            fc2   (ZooLinear hid d 'device dev 'dtype dt 'lazy? lazy?)
            ln3   (ZooLayerNorm d 'device dev 'dtype dt 'lazy? lazy?)
            i2t-q (ZooLinear d d 'device dev 'dtype dt 'lazy? lazy?)
            i2t-k (ZooLinear d d 'device dev 'dtype dt 'lazy? lazy?)
            i2t-v (ZooLinear d d 'device dev 'dtype dt 'lazy? lazy?)
            i2t-o (ZooLinear d d 'device dev 'dtype dt 'lazy? lazy?)
            ln4   (ZooLayerNorm d 'device dev 'dtype dt 'lazy? lazy?))))
  (method (submodules)
    (list sa-q sa-k sa-v sa-o ln1 t2i-q t2i-k t2i-v t2i-o ln2 fc1 fc2 ln3 i2t-q i2t-k i2t-v i2t-o ln4))
  (method (%xattn q-l k-l v-l o-l q-in k-in v-in)
    (let* ((B  (q-in 'size 0))
           (Nq (q-in 'size 1))
           (Nk (k-in 'size 1))
           (q  (((q-l q-in) 'reshape (list B Nq n-heads head-dim)) 'transpose 1 2))
           (k  (((k-l k-in) 'reshape (list B Nk n-heads head-dim)) 'transpose 1 2))
           (v  (((v-l v-in) 'reshape (list B Nk n-heads head-dim)) 'transpose 1 2))
           (y  (nn-scaled-dot-product-attention q k v #f #f)))
      (o-l (((y 'transpose 1 2) 'contiguous) 'reshape (list B Nq dim)))))
  (method (forward queries keys query-pe key-pe)
    (let* ((q1 (ln1 (+ queries (self '%xattn sa-q sa-k sa-v sa-o (+ queries query-pe) (+ queries query-pe) queries))))
           (q2 (ln2 (+ q1      (self '%xattn t2i-q t2i-k t2i-v t2i-o (+ q1 query-pe) (+ keys key-pe) keys))))
           (q3 (ln3 (+ q2      (fc2 (nn-relu (fc1 q2))))))
           (k1 (ln4 (+ keys    (self '%xattn i2t-q i2t-k i2t-v i2t-o (+ keys key-pe) (+ q3 query-pe) q3)))))
      (cons q3 k1))))

(define-class SAMMaskDecoder (Module)
  "SAM Two-Way Transformer Mask Decoder predicting multi-mask logits + IoU confidence scores."
  (fields dim num-masks iou-token mask-tokens blocks final-ln
          upscale-1 up-ln1 upscale-2 mask-mlps iou-head)
  (constructor (d . opts)
    (let* ((cfg   (%nn-parse-opts opts '((num-masks . 3) (num-heads . 8) (depth . 2)
                                         (device . cpu) (dtype . float32) (lazy? . #f))))
           (nm    (dict-ref cfg 'num-masks 3))
           (nh    (dict-ref cfg 'num-heads 8))
           (dep   (dict-ref cfg 'depth 2))
           (dev   (dict-ref cfg 'device 'cpu))
           (dt    (dict-ref cfg 'dtype 'float32))
           (lazy? (dict-ref cfg 'lazy? #f))
           (d4    (quotient d 4))
           (d8    (quotient d 8)))
      (setq dim         d
            num-masks   nm
            device      dev
            iou-token   (ZooEmbedding 1 d 'device dev 'dtype dt 'lazy? lazy?)
            mask-tokens (ZooEmbedding nm d 'device dev 'dtype dt 'lazy? lazy?)
            blocks      (let lp ((i 0) (acc '()))
                          (if (>= i dep) (reverse acc)
                              (lp (+ i 1) (cons (SAMTwoWayBlock d nh (* 4 d) 'device dev 'dtype dt 'lazy? lazy?) acc))))
            final-ln    (ZooLayerNorm d 'device dev 'dtype dt 'lazy? lazy?)
            upscale-1   (ZooConvTranspose2d d d4 2 2 0 'device dev 'dtype dt 'lazy? lazy?)
            up-ln1      (SAMLayerNorm2d d4 'device dev 'dtype dt 'lazy? lazy?)
            upscale-2   (ZooConvTranspose2d d4 d8 2 2 0 'device dev 'dtype dt 'lazy? lazy?)
            mask-mlps   (let lp ((i 0) (acc '()))
                          (if (>= i nm) (reverse acc)
                              (lp (+ i 1)
                                  (cons (Sequential (ZooLinear d d 'device dev 'dtype dt 'lazy? lazy?)
                                                    (ReLU)
                                                    (ZooLinear d d8 'device dev 'dtype dt 'lazy? lazy?))
                                        acc))))
            iou-head    (Sequential (ZooLinear d d 'device dev 'dtype dt 'lazy? lazy?)
                                    (ReLU)
                                    (ZooLinear d nm 'device dev 'dtype dt 'lazy? lazy?)))))
  (method (submodules)
    (append (list iou-token mask-tokens final-ln upscale-1 up-ln1 upscale-2 iou-head) blocks mask-mlps))
  (method (forward img-emb img-pe sparse-emb dense-emb)
    ;; img-emb: [B, C, gh, gw], img-pe: [1, C, gh, gw]
    (let* ((B   (img-emb 'size 0))
           (C   (img-emb 'size 1))
           (gh  (img-emb 'size 2))
           (gw  (img-emb 'size 3))
           (it  ((iou-token   (tensor '(0) 'dtype 'int64 'device (img-emb 'device))) 'reshape (list 1 1 C)))
           (mt  ((mask-tokens (tensor-arange 0 num-masks 'dtype 'int64 'device (img-emb 'device))) 'reshape (list 1 num-masks C)))
           (ot  ((tensor-cat (list it mt) 1) 'expand (list B (+ 1 num-masks) C)))
           (tok (tensor-cat (list ot sparse-emb) 1))
           (src (((+ img-emb dense-emb) 'flatten 2) 'transpose 1 2))
           (kpe (((img-pe 'expand (list B C gh gw)) 'flatten 2) 'transpose 1 2))
           (hs  tok)
           (ks  src))
      (for-each (lambda (b)
                  (let ((res (b hs ks tok kpe)))
                    (setq hs (car res) ks (cdr res))))
                blocks)
      (setq hs (final-ln hs))
      (let* ((iou-out  (hs 'select 1 0))                    ; [B, C]
             (msk-out  (hs 'narrow 1 1 num-masks))          ; [B, M, C]
             (src-2d   (((ks 'transpose 1 2) 'contiguous) 'reshape (list B C gh gw)))
             (up-feat  (nn-gelu (upscale-2 (nn-gelu (up-ln1 (upscale-1 src-2d)))))) ; [B, C/8, 4*gh, 4*gw]
             (uh       (up-feat 'size 2))
             (uw       (up-feat 'size 3))
             (c8       (up-feat 'size 1))
             (hyp-list (let lp ((i 0) (ms mask-mlps) (acc '()))
                         (if (null? ms) (reverse acc)
                             (lp (+ i 1) (cdr ms) (cons ((car ms) (msk-out 'select 1 i)) acc)))))
             (hyp      (tensor-stack hyp-list 1))           ; [B, M, C/8]
             (masks    ((tensor-matmul hyp (up-feat 'reshape (list B c8 (* uh uw))))
                        'reshape (list B num-masks uh uw)))
             (ious     (iou-head iou-out))
             (d        (make-dict)))
        (dict-set! d 'masks masks)
        (dict-set! d 'iou-predictions ious)
        d))))

(define-class SAMModel (Module)
  "Meta Segment Anything (SAM / SAM-2) promptable segmentation model."
  (fields config image-encoder prompt-encoder mask-decoder)
  (constructor (cfg-dict . opts)
    (let* ((ocfg  (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref ocfg 'device 'cpu))
           (dt    (dict-ref ocfg 'dtype 'float32))
           (lazy? (dict-ref ocfg 'lazy? #f))
           (vcfg  (or (dict-ref cfg-dict "vision_config" #f) cfg-dict))
           (mcfg  (or (dict-ref cfg-dict "mask_decoder_config" #f) cfg-dict))
           (isz   (dict-ref vcfg "image_size" 256))
           (psz   (dict-ref vcfg "patch_size" 16))
           (oc    (dict-ref vcfg "output_channels" 256))
           (nm    (dict-ref mcfg "num_multimask_outputs" 3))
           (nh    (dict-ref mcfg "num_attention_heads" 8))
           (dep   (dict-ref mcfg "num_hidden_layers" 2)))
      (setq config         cfg-dict
            device         dev
            image-encoder  (SAMImageEncoder vcfg 'device dev 'dtype dt 'lazy? lazy?)
            prompt-encoder (SAMPromptEncoder oc isz (quotient isz psz) 'device dev 'dtype dt 'lazy? lazy?)
            mask-decoder   (SAMMaskDecoder oc 'num-masks nm 'num-heads nh 'depth dep 'device dev 'dtype dt 'lazy? lazy?))))
  (method (submodules) (list image-encoder prompt-encoder mask-decoder))
  (method (encode-image img) (image-encoder img))
  (method (predict-masks img-emb . prompt-opts)
    (let* ((B   (img-emb 'size 0))
           (gh  (img-emb 'size 2))
           (gw  (img-emb 'size 3))
           (pe  (prompt-encoder 'dense-pe gh gw))
           (pr  (apply prompt-encoder 'forward B gh gw prompt-opts)))
      (mask-decoder img-emb pe (car pr) (cdr pr))))
  (method (forward img . prompt-opts)
    (apply self 'predict-masks (self 'encode-image img) prompt-opts))
  (method (summary)
    (format "SAMModel(out_ch=~a, params=~a)" (field image-encoder 'out-ch) (self 'num-parameters))))
