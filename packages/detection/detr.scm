;; ============================================================================
;; packages/detection/detr.scm — Meta DETR End-to-End Transformer Object Detector
;; ============================================================================

(define (detr-sine-pos-embed-2d B H W dim dev dtype)
  "2D sinusoidal spatial positional encoding `[B, H*W, dim]` (Carion et al., 2020)."
  (let* ((half  (quotient dim 2))
         (qtr   (quotient half 2))
         (idx   (tensor-arange 0 qtr 'dtype 'float32 'device dev))
         (omega (/ 1.0 (exp (* (/ (* 2.0 idx) (* 1.0 (max 1 half))) (log 10000.0)))))
         (ys    (/ (+ (tensor-arange 0 H 'dtype 'float32 'device dev) 0.5) (* 1.0 H)))
         (xs    (/ (+ (tensor-arange 0 W 'dtype 'float32 'device dev) 0.5) (* 1.0 W)))
         (gy    ((((ys 'reshape (list H 1)) 'expand (list H W)) 'reshape (list (* H W))) 'mul 6.283185307179586))
         (gx    ((((xs 'reshape (list 1 W)) 'expand (list H W)) 'reshape (list (* H W))) 'mul 6.283185307179586))
         (fy    (tensor-outer gy omega))
         (fx    (tensor-outer gx omega))
         (pe    (tensor-cat (list (sin fy) (cos fy) (sin fx) (cos fx)) -1))) ; [HW, dim]
    (((pe 'to dtype) 'unsqueeze 0) 'expand (list B (* H W) dim))))

(define-class DETREncoderLayer (Module)
  "DETR Transformer Encoder Layer (self-attn with additive spatial PE + FFN)."
  (fields dim n-heads head-dim q-proj k-proj v-proj o-proj ln1 fc1 fc2 ln2)
  (constructor (d nh ffn . opts)
    (let* ((cfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev (dict-ref cfg 'device 'cpu))
           (dt  (dict-ref cfg 'dtype 'float32))
           (lz  (dict-ref cfg 'lazy? #f)))
      (setq dim d n-heads nh head-dim (quotient d nh) device dev
            q-proj (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            k-proj (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            v-proj (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            o-proj (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            ln1    (ZooLayerNorm d 'device dev 'dtype dt 'lazy? lz)
            fc1    (ZooLinear d ffn 'device dev 'dtype dt 'lazy? lz)
            fc2    (ZooLinear ffn d 'device dev 'dtype dt 'lazy? lz)
            ln2    (ZooLayerNorm d 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (list q-proj k-proj v-proj o-proj ln1 fc1 fc2 ln2))
  (method (forward src pos)
    (let* ((B  (src 'size 0))
           (N  (src 'size 1))
           (sp (+ src pos))
           (q  (((q-proj sp)  'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (k  (((k-proj sp)  'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (v  (((v-proj src) 'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (y  (nn-scaled-dot-product-attention q k v #f #f))
           (m  (((y 'transpose 1 2) 'contiguous) 'reshape (list B N dim)))
           (h1 (ln1 (+ src (o-proj m)))))
      (ln2 (+ h1 (fc2 (nn-relu (fc1 h1))))))))

(define-class DETRDecoderLayer (Module)
  "DETR Transformer Decoder Layer (query self-attn + encoder-memory cross-attn + FFN)."
  (fields dim n-heads head-dim
          sa-q sa-k sa-v sa-o ln1
          ca-q ca-k ca-v ca-o ln2
          fc1 fc2 ln3)
  (constructor (d nh ffn . opts)
    (let* ((cfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev (dict-ref cfg 'device 'cpu))
           (dt  (dict-ref cfg 'dtype 'float32))
           (lz  (dict-ref cfg 'lazy? #f)))
      (setq dim d n-heads nh head-dim (quotient d nh) device dev
            sa-q (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            sa-k (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            sa-v (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            sa-o (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            ln1  (ZooLayerNorm d 'device dev 'dtype dt 'lazy? lz)
            ca-q (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            ca-k (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            ca-v (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            ca-o (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            ln2  (ZooLayerNorm d 'device dev 'dtype dt 'lazy? lz)
            fc1  (ZooLinear d ffn 'device dev 'dtype dt 'lazy? lz)
            fc2  (ZooLinear ffn d 'device dev 'dtype dt 'lazy? lz)
            ln3  (ZooLayerNorm d 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (list sa-q sa-k sa-v sa-o ln1 ca-q ca-k ca-v ca-o ln2 fc1 fc2 ln3))
  (method (forward tgt memory query-pos mem-pos)
    (let* ((B   (tgt 'size 0))
           (Nq  (tgt 'size 1))
           (Nm  (memory 'size 1))
           ;; Query self-attention
           (qp  (+ tgt query-pos))
           (sq  (((sa-q qp)  'reshape (list B Nq n-heads head-dim)) 'transpose 1 2))
           (sk  (((sa-k qp)  'reshape (list B Nq n-heads head-dim)) 'transpose 1 2))
           (sv  (((sa-v tgt) 'reshape (list B Nq n-heads head-dim)) 'transpose 1 2))
           (sy  (((nn-scaled-dot-product-attention sq sk sv #f #f) 'transpose 1 2) 'contiguous))
           (h1  (ln1 (+ tgt (sa-o (sy 'reshape (list B Nq dim))))))
           ;; Cross-attention to spatial encoder memory
           (cq  (((ca-q (+ h1 query-pos))   'reshape (list B Nq n-heads head-dim)) 'transpose 1 2))
           (ck  (((ca-k (+ memory mem-pos)) 'reshape (list B Nm n-heads head-dim)) 'transpose 1 2))
           (cv  (((ca-v memory)             'reshape (list B Nm n-heads head-dim)) 'transpose 1 2))
           (cy  (((nn-scaled-dot-product-attention cq ck cv #f #f) 'transpose 1 2) 'contiguous))
           (h2  (ln2 (+ h1 (ca-o (cy 'reshape (list B Nq dim)))))))
      (ln3 (+ h2 (fc2 (nn-relu (fc1 h2))))))))

(define-class DETRModel (Module)
  "Meta DETR (DEtection TRansformer) end-to-end object detector.
Input: `[B, 3, H, W]` -> `#dict((logits [B, Q, num_classes+1]) (pred-boxes [B, Q, 4] cxcywh in [0,1]))`."
  (fields config d-model num-queries num-classes backbone input-proj
          enc-layers dec-layers query-embed class-head box-head)
  (constructor (cfg-dict . opts)
    (let* ((ocfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev  (dict-ref ocfg 'device 'cpu))
           (dt   (dict-ref ocfg 'dtype 'float32))
           (lz   (dict-ref ocfg 'lazy? #f))
           (dm   (dict-ref cfg-dict "d_model" 256))
           (nq   (dict-ref cfg-dict "num_queries" 100))
           (nc   (dict-ref cfg-dict "num_labels" 91))
           (nh   (dict-ref cfg-dict "encoder_attention_heads" 8))
           (nel  (dict-ref cfg-dict "encoder_layers" 4))
           (ndl  (dict-ref cfg-dict "decoder_layers" 4))
           (ffn  (dict-ref cfg-dict "encoder_ffn_dim" (* 4 dm)))
           (bch  (dict-ref cfg-dict "backbone_out_ch" 256)))
      (setq config      cfg-dict
            d-model     dm
            num-queries nq
            num-classes nc
            device      dev
            ;; Stride-16 CNN backbone
            backbone    (Sequential
                          (ZooConv2d 3 32 3 2 1 'device dev 'dtype dt 'lazy? lz) (ReLU)
                          (ZooConv2d 32 64 3 2 1 'device dev 'dtype dt 'lazy? lz) (ReLU)
                          (ZooConv2d 64 128 3 2 1 'device dev 'dtype dt 'lazy? lz) (ReLU)
                          (ZooConv2d 128 bch 3 2 1 'device dev 'dtype dt 'lazy? lz) (ReLU))
            input-proj  (ZooConv2d bch dm 1 1 0 'device dev 'dtype dt 'lazy? lz)
            enc-layers  (let lp ((i 0) (acc '()))
                          (if (>= i nel) (reverse acc)
                              (lp (+ i 1) (cons (DETREncoderLayer dm nh ffn 'device dev 'dtype dt 'lazy? lz) acc))))
            dec-layers  (let lp ((i 0) (acc '()))
                          (if (>= i ndl) (reverse acc)
                              (lp (+ i 1) (cons (DETRDecoderLayer dm nh ffn 'device dev 'dtype dt 'lazy? lz) acc))))
            query-embed (ZooEmbedding nq dm 'device dev 'dtype dt 'lazy? lz)
            class-head  (ZooLinear dm (+ nc 1) 'device dev 'dtype dt 'lazy? lz)
            box-head    (Sequential
                          (ZooLinear dm dm 'device dev 'dtype dt 'lazy? lz) (ReLU)
                          (ZooLinear dm dm 'device dev 'dtype dt 'lazy? lz) (ReLU)
                          (ZooLinear dm 4  'device dev 'dtype dt 'lazy? lz)))))
  (method (submodules)
    (append (list backbone input-proj query-embed class-head box-head) enc-layers dec-layers))
  (method (forward images)
    (let* ((B   (images 'size 0))
           (f   (input-proj (backbone images)))             ; [B, dm, fh, fw]
           (fh  (f 'size 2))
           (fw  (f 'size 3))
           (src ((f 'flatten 2) 'transpose 1 2))            ; [B, fh*fw, dm]
           (pos (detr-sine-pos-embed-2d B fh fw d-model (images 'device) (images 'dtype)))
           (mem src))
      (for-each (lambda (el) (setq mem (el mem pos))) enc-layers)
      (let* ((q-ids (tensor-arange 0 num-queries 'dtype 'int64 'device (images 'device)))
             (q-pos (((query-embed q-ids) 'unsqueeze 0) 'expand (list B num-queries d-model)))
             (tgt   (tensor-zeros (list B num-queries d-model) 'dtype (images 'dtype) 'device (images 'device))))
        (for-each (lambda (dl) (setq tgt (dl tgt mem q-pos pos))) dec-layers)
        (let ((d (make-dict)))
          (dict-set! d 'logits     (class-head tgt))        ; [B, Q, nc+1]
          (dict-set! d 'pred-boxes (nn-sigmoid (box-head tgt))) ; [B, Q, 4] cxcywh in [0,1]
          d))))
  (method (detect images . opts)
    "Run DETR inference and return list of detections `(list score label-id xyxy-box)` above `'threshold`."
    (let* ((cfg    (%nn-parse-opts opts '((threshold . 0.5))))
           (thresh (* 1.0 (dict-ref cfg 'threshold 0.5)))
           (out    (no-grad (self 'forward images)))
           (probs  ((nn-softmax ((dict-ref out 'logits) 'select 0 0) -1) 'narrow -1 0 num-classes))
           (boxes  (box-cxcywh->xyxy ((dict-ref out 'pred-boxes) 'select 0 0)))
           (b-list ((boxes 'to 'float32 'cpu) '->list))
           (Q      (probs 'size 0))
           (dets   '()))
      (for (q 0 (- Q 1))
        (let* ((row (probs 'select 0 q))
               (cls ((row 'argmax) 'item))
               (sc  ((row 'ref cls) 'item)))
          (when (>= sc thresh)
            (set! dets (cons (list sc cls (list-ref b-list q)) dets)))))
      (reverse dets)))
  (method (summary)
    (format "DETRModel(d_model=~a, queries=~a, classes=~a, params=~a)"
            d-model num-queries num-classes (self 'num-parameters))))
