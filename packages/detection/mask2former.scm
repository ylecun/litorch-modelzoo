;; ============================================================================
;; packages/detection/mask2former.scm — Meta Mask2Former Universal Segmentation
;; ============================================================================
;;
;; Universal Semantic / Instance / Panoptic Segmentation (Cheng et al., 2022):
;;   - Multi-scale CNN backbone -> FPN `Mask2FormerPixelDecoder`
;;   - `MaskedAttentionDecoderLayer`: Cross-attention masked to each query's predicted foreground!
;;   - `Mask2FormerModel`: Predicts class logits `[B, Q, C+1]` and dense masks `[B, Q, H/4, W/4]`

(define-class MaskedAttentionDecoderLayer (Module)
  "Mask2Former Masked Cross-Attention -> Query Self-Attention -> FFN decoder block."
  (fields dim n-heads head-dim
          ca-q ca-k ca-v ca-o ln1
          sa-q sa-k sa-v sa-o ln2
          fc1 fc2 ln3)
  (constructor (d nh ffn . opts)
    (let* ((cfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev (dict-ref cfg 'device 'cpu))
           (dt  (dict-ref cfg 'dtype 'float32))
           (lz  (dict-ref cfg 'lazy? #f)))
      (setq dim d n-heads nh head-dim (quotient d nh) device dev
            ca-q (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            ca-k (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            ca-v (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            ca-o (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            ln1  (ZooLayerNorm d 'device dev 'dtype dt 'lazy? lz)
            sa-q (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            sa-k (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            sa-v (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            sa-o (ZooLinear d d 'device dev 'dtype dt 'lazy? lz)
            ln2  (ZooLayerNorm d 'device dev 'dtype dt 'lazy? lz)
            fc1  (ZooLinear d ffn 'device dev 'dtype dt 'lazy? lz)
            fc2  (ZooLinear ffn d 'device dev 'dtype dt 'lazy? lz)
            ln3  (ZooLayerNorm d 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (list ca-q ca-k ca-v ca-o ln1 sa-q sa-k sa-v sa-o ln2 fc1 fc2 ln3))
  (method (forward queries memory query-pos mem-pos attn-mask)
    ;; attn-mask: optional additive mask `[B, 1, Nq, Nm]` (0 for foreground, -1e4 for background)
    (let* ((B   (queries 'size 0))
           (Nq  (queries 'size 1))
           (Nm  (memory 'size 1))
           ;; 1. Masked cross-attention into pixel-decoder feature level
           (cq  (((ca-q (+ queries query-pos)) 'reshape (list B Nq n-heads head-dim)) 'transpose 1 2))
           (ck  (((ca-k (+ memory mem-pos))    'reshape (list B Nm n-heads head-dim)) 'transpose 1 2))
           (cv  (((ca-v memory)                'reshape (list B Nm n-heads head-dim)) 'transpose 1 2))
           (cy  (((nn-scaled-dot-product-attention cq ck cv attn-mask #f) 'transpose 1 2) 'contiguous))
           (h1  (ln1 (+ queries (ca-o (cy 'reshape (list B Nq dim))))))
           ;; 2. Query-to-query self-attention
           (qp  (+ h1 query-pos))
           (sq  (((sa-q qp) 'reshape (list B Nq n-heads head-dim)) 'transpose 1 2))
           (sk  (((sa-k qp) 'reshape (list B Nq n-heads head-dim)) 'transpose 1 2))
           (sv  (((sa-v h1) 'reshape (list B Nq n-heads head-dim)) 'transpose 1 2))
           (sy  (((nn-scaled-dot-product-attention sq sk sv #f #f) 'transpose 1 2) 'contiguous))
           (h2  (ln2 (+ h1 (sa-o (sy 'reshape (list B Nq dim)))))))
      ;; 3. FFN
      (ln3 (+ h2 (fc2 (nn-relu (fc1 h2))))))))

(define-class Mask2FormerModel (Module)
  "Meta Mask2Former Universal Image Segmentation Model (Semantic / Instance / Panoptic).
Input: `[B, 3, H, W]` -> `#dict((class-logits [B, Q, C+1]) (mask-logits [B, Q, H/4, W/4]))`."
  (fields config d-model num-queries num-classes
          s1 s2 s3 s4
          lat4 lat3 lat2 mask-feat-proj
          query-feat query-embed dec-layers norm-out class-head mask-embed)
  (constructor (cfg-dict . opts)
    (let* ((ocfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev  (dict-ref ocfg 'device 'cpu))
           (dt   (dict-ref ocfg 'dtype 'float32))
           (lz   (dict-ref ocfg 'lazy? #f))
           (dm   (dict-ref cfg-dict "hidden_dim" 128))
           (nq   (dict-ref cfg-dict "num_queries" 32))
           (nc   (dict-ref cfg-dict "num_labels" 133))
           (nh   (dict-ref cfg-dict "num_attention_heads" 8))
           (nl   (dict-ref cfg-dict "decoder_layers" 3))
           (ffn  (* 4 dm)))
      (setq config      cfg-dict
            d-model     dm
            num-queries nq
            num-classes nc
            device      dev
            ;; 4-stage multi-scale backbone (strides 2, 4, 8, 16)
            s1 (Sequential (ZooConv2d 3 32 3 2 1 'device dev 'dtype dt 'lazy? lz) (ReLU))
            s2 (Sequential (ZooConv2d 32 64 3 2 1 'device dev 'dtype dt 'lazy? lz) (ReLU))
            s3 (Sequential (ZooConv2d 64 128 3 2 1 'device dev 'dtype dt 'lazy? lz) (ReLU))
            s4 (Sequential (ZooConv2d 128 256 3 2 1 'device dev 'dtype dt 'lazy? lz) (ReLU))
            ;; FPN Pixel Decoder lateral projections
            lat4 (ZooConv2d 256 dm 1 1 0 'device dev 'dtype dt 'lazy? lz)
            lat3 (ZooConv2d 128 dm 1 1 0 'device dev 'dtype dt 'lazy? lz)
            lat2 (ZooConv2d 64  dm 1 1 0 'device dev 'dtype dt 'lazy? lz)
            mask-feat-proj (ZooConv2d dm dm 3 1 1 'device dev 'dtype dt 'lazy? lz)
            ;; Learnable queries + masked-attention decoder
            query-feat  (ZooEmbedding nq dm 'device dev 'dtype dt 'lazy? lz)
            query-embed (ZooEmbedding nq dm 'device dev 'dtype dt 'lazy? lz)
            dec-layers  (let lp ((i 0) (acc '()))
                          (if (>= i nl) (reverse acc)
                              (lp (+ i 1) (cons (MaskedAttentionDecoderLayer dm nh ffn 'device dev 'dtype dt 'lazy? lz) acc))))
            norm-out    (ZooLayerNorm dm 'device dev 'dtype dt 'lazy? lz)
            class-head  (ZooLinear dm (+ nc 1) 'device dev 'dtype dt 'lazy? lz)
            mask-embed  (Sequential
                          (ZooLinear dm dm 'device dev 'dtype dt 'lazy? lz) (ReLU)
                          (ZooLinear dm dm 'device dev 'dtype dt 'lazy? lz) (ReLU)
                          (ZooLinear dm dm 'device dev 'dtype dt 'lazy? lz)))))
  (method (submodules)
    (append (list s1 s2 s3 s4 lat4 lat3 lat2 mask-feat-proj query-feat query-embed norm-out class-head mask-embed)
            dec-layers))
  (method (%predict-masks q-hid mask-feats)
    ;; q-hid: [B, Q, D], mask-feats: [B, D, Hm, Wm] -> [B, Q, Hm, Wm]
    (let* ((B  (mask-feats 'size 0))
           (D  (mask-feats 'size 1))
           (Hm (mask-feats 'size 2))
           (Wm (mask-feats 'size 3))
           (me (mask-embed (norm-out q-hid))))              ; [B, Q, D]
      ((tensor-matmul me (mask-feats 'reshape (list B D (* Hm Wm))))
       'reshape (list B num-queries Hm Wm))))
  (method (forward images)
    (let* ((B   (images 'size 0))
           (c1  (s1 images))
           (c2  (s2 c1))                                    ; H/4
           (c3  (s3 c2))                                    ; H/8
           (c4  (s4 c3))                                    ; H/16
           ;; Top-down FPN fusion
           (p4  (lat4 c4))
           (p3  (+ (lat3 c3) ((nn-interpolate (p4 'to 'float32) (list (c3 'size 2) (c3 'size 3)) 'bilinear #f) 'to (p4 'dtype))))
           (p2  (+ (lat2 c2) ((nn-interpolate (p3 'to 'float32) (list (c2 'size 2) (c2 'size 3)) 'bilinear #f) 'to (p3 'dtype))))
           (mf  (mask-feat-proj p2))                        ; [B, D, H/4, W/4]
           (pyr (list p4 p3 p2))
           (q-ids (tensor-arange 0 num-queries 'dtype 'int64 'device (images 'device)))
           (q   (((query-feat q-ids) 'unsqueeze 0) 'expand (list B num-queries d-model)))
           (qp  (((query-embed q-ids) 'unsqueeze 0) 'expand (list B num-queries d-model))))
      ;; Iterative masked-attention refinement across multi-scale feature maps
      (let lp ((i 0) (ls dec-layers))
        (when (pair? ls)
          (let* ((feat  (list-ref pyr (modulo i (length pyr))))
                 (fh    (feat 'size 2))
                 (fw    (feat 'size 3))
                 (mem   ((feat 'flatten 2) 'transpose 1 2))
                 (mpos  (detr-sine-pos-embed-2d B fh fw d-model (images 'device) (images 'dtype)))
                 ;; Build foreground attention mask from previous mask prediction
                 (pmask (self '%predict-masks q mf))        ; [B, Q, H/4, W/4]
                 (m-rs  ((nn-interpolate ((nn-sigmoid pmask) 'to 'float32) (list fh fw) 'bilinear #f) 'to (images 'dtype)))
                 (m-fl  (m-rs 'reshape (list B 1 num-queries (* fh fw))))
                 (fg?   (tensor-gt m-fl 0.5))
                 ;; Guard against all-false rows by allowing full attention when a query mask is empty
                 (any-fg (tensor-gt ((fg? 'to 'float32) 'sum -1 #t) 0.0))
                 (allow  (tensor-logical-or fg? (tensor-logical-not any-fg)))
                 (zeros  (tensor-zeros (list B 1 num-queries (* fh fw)) 'dtype (images 'dtype) 'device (images 'device)))
                 (neginf (tensor-full  (list B 1 num-queries (* fh fw)) -1e4 'dtype (images 'dtype) 'device (images 'device)))
                 (amask  (tensor-where allow zeros neginf)))
            (setq q ((car ls) q mem qp mpos amask)))
          (lp (+ i 1) (cdr ls))))
      (let* ((out-q (norm-out q))
             (d     (make-dict)))
        (dict-set! d 'class-logits (class-head out-q))      ; [B, Q, C+1]
        (dict-set! d 'mask-logits  (self '%predict-masks q mf)) ; [B, Q, H/4, W/4]
        d)))
  (method (summary)
    (format "Mask2FormerModel(d_model=~a, queries=~a, classes=~a, params=~a)"
            d-model num-queries num-classes (self 'num-parameters))))
