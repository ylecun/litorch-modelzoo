;; ============================================================================
;; packages/vlm/models.scm — LLaVA, Qwen2.5-VL, PaliGemma & InternVL
;; ============================================================================
;;
;; All 4 VLM families share clean multimodal embedding fusion + incremental
;; KV-cached autoregressive generation through `CausalLM.forward-embeds`!

(define (%vlm-splice-embeddings text-embeds vis-embeds input-ids image-token-id)
  "Splice `vis-embeds` (`[B, N_v, H]`) into `text-embeds` (`[B, T, H]`).
If `image-token-id` appears in `input-ids` (single batch), replaces that placeholder position;
otherwise prepends `vis-embeds` before `text-embeds`."
  (let* ((B (text-embeds 'size 0))
         (T (text-embeds 'size 1)))
    (if (and (= B 1) (integer? image-token-id))
        (let* ((ids ((input-ids 'select 0 0) '->list))
               (pos (let lp ((i 0) (xs ids))
                      (cond ((null? xs) #f)
                            ((= (car xs) image-token-id) i)
                            (else (lp (+ i 1) (cdr xs)))))))
          (if pos
              (let ((parts '()))
                (when (> pos 0)
                  (set! parts (cons (text-embeds 'narrow 1 0 pos) parts)))
                (set! parts (cons vis-embeds parts))
                (when (< (+ pos 1) T)
                  (set! parts (cons (text-embeds 'narrow 1 (+ pos 1) (- T pos 1)) parts)))
                (tensor-cat (reverse parts) 1))
              (tensor-cat (list vis-embeds text-embeds) 1)))
        (tensor-cat (list vis-embeds text-embeds) 1))))

(define (%vlm-generate-core lm vis-embeds prompt-ids image-token-id opts)
  ;; Shared KV-cached multimodal generation loop used by LLaVA, Qwen2.5-VL, PaliGemma & InternVL
  (let* ((cfg    (%nn-parse-opts opts '((max-new-tokens . 64) (temperature . 0.0)
                                        (top-k . 40) (top-p . 0.9) (repetition-penalty . 1.0)
                                        (eos-ids . ()) (on-token . #f))))
         (max-nt (dict-ref cfg 'max-new-tokens 64))
         (temp   (* 1.0 (dict-ref cfg 'temperature 0.0)))
         (topk   (dict-ref cfg 'top-k 40))
         (topp   (* 1.0 (dict-ref cfg 'top-p 0.9)))
         (rpen   (* 1.0 (dict-ref cfg 'repetition-penalty 1.0)))
         (eoses  (dict-ref cfg 'eos-ids '()))
         (on-tok (dict-ref cfg 'on-token #f))
         (dev    (field lm 'device))
         (escale (field lm 'embed-scale))
         (p-list (if (tensor? prompt-ids) ((prompt-ids 'flatten) '->list) prompt-ids))
         (n-p    (length p-list))
         (kvc    (lm 'make-kv-cache)))
    (no-grad
      (let* ((p-t    ((tensor p-list 'dtype 'int64 'device dev) 'reshape (list 1 n-p)))
             (t-emb0 ((field lm 'tok-emb) p-t))
             (t-emb  (if (= escale 1.0) t-emb0 (* t-emb0 escale)))
             (fused  (%vlm-splice-embeddings t-emb vis-embeds p-t image-token-id))
             (n-all  (fused 'size 1))
             (logits (lm 'forward-embeds fused kvc 0))
             (last-l ((logits 'select 0 0) 'select 0 (- n-all 1)))
             (next   (%llm-sample-next-token last-l temp topk topp rpen p-list))
             (gen    '())
             (all    p-list))
        (let lp ((step 0) (pos n-all) (tok next))
          (cond
            ((or (>= step max-nt) (member tok eoses))
             (reverse gen))
            (else
             (set! gen (cons tok gen))
             (set! all (cons tok all))
             (when (procedure? on-tok) (on-tok tok))
             (if (>= (+ step 1) max-nt)
                 (reverse gen)
                 (let* ((in-t ((tensor (list tok) 'dtype 'int64 'device dev) 'reshape '(1 1)))
                        (lg   (lm 'forward-cached in-t kvc pos))
                        (l1   ((lg 'select 0 0) 'select 0 0))
                        (nxt  (%llm-sample-next-token l1 temp topk topp rpen all)))
                   (lp (+ step 1) (+ pos 1) nxt))))))))))

;; -------------------- 1. LLaVA / LLaVA-OneVision --------------------

(define-class LLaVAProjector (Module)
  "LLaVA 2-layer GELU multimodal projector (`vision_hidden -> text_hidden -> text_hidden`)."
  (fields fc1 fc2)
  (constructor (vdim tdim . opts)
    (let* ((cfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev (dict-ref cfg 'device 'cpu))
           (dt  (dict-ref cfg 'dtype 'float32))
           (lz  (dict-ref cfg 'lazy? #f)))
      (setq device dev
            fc1 (ZooLinear vdim tdim 'bias #t 'device dev 'dtype dt 'lazy? lz)
            fc2 (ZooLinear tdim tdim 'bias #t 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (list fc1 fc2))
  (method (forward x) (fc2 (nn-gelu (fc1 x)))))

(define-class LLaVAModel (Module)
  "LLaVA Vision-Language Model: CLIP/SigLIP vision tower + 2-layer MLP projector + `CausalLM`."
  (fields config image-token-id vision-tower projector language-model)
  (constructor (cfg-dict . opts)
    (let* ((ocfg  (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref ocfg 'device 'cpu))
           (dt    (dict-ref ocfg 'dtype 'float32))
           (lz    (dict-ref ocfg 'lazy? #f))
           (vcfg  (or (dict-ref cfg-dict "vision_config" #f) (make-dict)))
           (tcfg  (or (dict-ref cfg-dict "text_config" #f) (make-dict)))
           (vtype (dict-ref vcfg "model_type" "clip_vision_model"))
           (vdim  (dict-ref vcfg "hidden_size" 768))
           (tdim  (dict-ref tcfg "hidden_size" 512))
           (itok  (dict-ref cfg-dict "image_token_index" #f)))
      (setq config         cfg-dict
            image-token-id itok
            device         dev
            vision-tower   (if (or (string=? vtype "siglip_vision_model") (string=? vtype "siglip"))
                               (SigLIPVisionEncoder vcfg 'use-head? #f 'device dev 'dtype dt 'lazy? lz)
                               (CLIPVisionEncoder   vcfg 'device dev 'dtype dt 'lazy? lz))
            projector      (LLaVAProjector vdim tdim 'device dev 'dtype dt 'lazy? lz)
            language-model (CausalLM tcfg 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (list vision-tower projector language-model))
  (method (encode-image images)
    "Encode `[B, 3, H, W]` -> projected visual tokens `[B, N_v, text_hidden]`."
    (let* ((toks (vision-tower 'forward-tokens images))
           ;; Drop CLS token for CLIP (keep all patch tokens for SigLIP)
           (pats (if (is-a? vision-tower CLIPVisionEncoder)
                     (toks 'narrow 1 1 (- (toks 'size 1) 1))
                     toks)))
      (projector pats)))
  (method (forward images input-ids)
    (let* ((vis    (self 'encode-image images))
           (escale (field language-model 'embed-scale))
           (te0    ((field language-model 'tok-emb) input-ids))
           (te     (if (= escale 1.0) te0 (* te0 escale)))
           (fused  (%vlm-splice-embeddings te vis input-ids image-token-id)))
      (language-model 'forward-embeds fused #f 0)))
  (method (generate images prompt-ids . opts)
    (%vlm-generate-core language-model (self 'encode-image images) prompt-ids image-token-id opts))
  (method (summary)
    (format "LLaVAModel(vision=~a, lm=~a, params=~a)"
            (field vision-tower 'hidden-size) (field language-model 'hidden-size) (self 'num-parameters))))

;; -------------------- 2. Qwen2-VL / Qwen2.5-VL --------------------

(define-class Qwen2VLVisionBlock (Module)
  "Qwen2.5-VL Vision Transformer block with RMSNorm, 2D RoPE attention & SwiGLU MLP."
  (fields dim n-heads head-dim ln1 q-proj k-proj v-proj o-proj ln2 mlp)
  (constructor (d nh hid . opts)
    (let* ((cfg (%nn-parse-opts opts '((eps . 1e-6) (device . cpu) (dtype . float32) (lazy? . #f))))
           (dev (dict-ref cfg 'device 'cpu))
           (dt  (dict-ref cfg 'dtype 'float32))
           (lz  (dict-ref cfg 'lazy? #f))
           (eps (dict-ref cfg 'eps 1e-6)))
      (setq dim d n-heads nh head-dim (quotient d nh) device dev
            ln1    (ZooRMSNorm d 'eps eps 'device dev 'dtype dt 'lazy? lz)
            q-proj (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lz)
            k-proj (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lz)
            v-proj (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lz)
            o-proj (ZooLinear d d 'bias #t 'device dev 'dtype dt 'lazy? lz)
            ln2    (ZooRMSNorm d 'eps eps 'device dev 'dtype dt 'lazy? lz)
            mlp    (LLMSwiGLU d hid 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (list ln1 q-proj k-proj v-proj o-proj ln2 mlp))
  (method (forward x rc rs)
    (let* ((B  (x 'size 0))
           (N  (x 'size 1))
           (h1 (ln1 x))
           (q  (zoo-apply-rope (((q-proj h1) 'reshape (list B N n-heads head-dim)) 'transpose 1 2) rc rs))
           (k  (zoo-apply-rope (((k-proj h1) 'reshape (list B N n-heads head-dim)) 'transpose 1 2) rc rs))
           (v  (((v-proj h1) 'reshape (list B N n-heads head-dim)) 'transpose 1 2))
           (y  (nn-scaled-dot-product-attention q k v #f #f))
           (m  (((y 'transpose 1 2) 'contiguous) 'reshape (list B N dim)))
           (x1 (+ x (o-proj m))))
      (+ x1 (mlp (ln2 x1))))))

(define-class Qwen2VLVisionEncoder (Module)
  "Qwen2/2.5-VL Vision Encoder with 2D RoPE and 2x2 Spatial Patch Merger (4x token compression)."
  (fields patch-size merge-size hidden-size out-dim num-layers num-heads dtype
          patch-embed blocks merger-ln merger-fc1 merger-fc2)
  (constructor (cfg-dict . opts)
    (let* ((ocfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev  (dict-ref ocfg 'device 'cpu))
           (dt   (dict-ref ocfg 'dtype 'float32))
           (lz   (dict-ref ocfg 'lazy? #f))
           (psz  (dict-ref cfg-dict "patch_size" 14))
           (msz  (dict-ref cfg-dict "spatial_merge_size" 2))
           (hs   (dict-ref cfg-dict "hidden_size" 1280))
           (od   (dict-ref cfg-dict "out_hidden_size" 1536))
           (nl   (dict-ref cfg-dict "depth" 4))
           (nh   (dict-ref cfg-dict "num_heads" 16))
           (hid  (dict-ref cfg-dict "intermediate_size" (* 4 hs)))
           (m-in (* hs msz msz)))
      (setq patch-size  psz
            merge-size  msz
            hidden-size hs
            out-dim     od
            num-layers  nl
            num-heads   nh
            device      dev
            dtype       dt
            patch-embed (ZooConv2d 3 hs psz psz 0 'bias #f 'device dev 'dtype dt 'lazy? lz)
            blocks      (let lp ((i 0) (acc '()))
                          (if (>= i nl) (reverse acc)
                              (lp (+ i 1) (cons (Qwen2VLVisionBlock hs nh hid 'device dev 'dtype dt 'lazy? lz) acc))))
            merger-ln   (ZooRMSNorm hs 'eps 1e-6 'device dev 'dtype dt 'lazy? lz)
            merger-fc1  (ZooLinear m-in m-in 'bias #t 'device dev 'dtype dt 'lazy? lz)
            merger-fc2  (ZooLinear m-in od   'bias #t 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (cons patch-embed (append blocks (list merger-ln merger-fc1 merger-fc2))))
  (method (forward images)
    (let* ((B    (images 'size 0))
           (pe   (patch-embed images))                      ; [B, D, gh, gw]
           (gh   (pe 'size 2))
           (gw   (pe 'size 3))
           (h    ((pe 'flatten 2) 'transpose 1 2))          ; [B, gh*gw, D]
           (rope (zoo-make-rope-2d gh gw (quotient hidden-size num-heads) 'device (images 'device) 'dtype (images 'dtype)))
           (rc   (car rope))
           (rs   (cdr rope)))
      (for-each (lambda (b) (setq h (b h rc rs))) blocks)
      ;; 2x2 spatial patch merger: [B, gh, gw, D] -> [B, (gh/m)*(gw/m), m*m*D] -> MLP -> [B, N/4, out-dim]
      (let* ((hn  (merger-ln h))
             (m   merge-size)
             (ghm (quotient gh m))
             (gwm (quotient gw m))
             (g4  (hn 'reshape (list B ghm m gwm m hidden-size)))
             (mrg (((g4 'permute '(0 1 3 2 4 5)) 'contiguous)
                   'reshape (list B (* ghm gwm) (* m m hidden-size)))))
        (merger-fc2 (nn-gelu (merger-fc1 mrg)))))))

(define-class Qwen2VLModel (Module)
  "Qwen2-VL / Qwen2.5-VL Multimodal Model (2D-RoPE ViT + 2x2 Patch Merger + Qwen2.5 CausalLM)."
  (fields config image-token-id visual language-model)
  (constructor (cfg-dict . opts)
    (let* ((ocfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev  (dict-ref ocfg 'device 'cpu))
           (dt   (dict-ref ocfg 'dtype 'float32))
           (lz   (dict-ref ocfg 'lazy? #f))
           (vcfg (or (dict-ref cfg-dict "vision_config" #f) (make-dict)))
           (tcfg (or (dict-ref cfg-dict "text_config" #f) cfg-dict)))
      (unless (zoo-dict-has? vcfg "out_hidden_size")
        (dict-set! vcfg "out_hidden_size" (dict-ref tcfg "hidden_size" 512)))
      (setq config         cfg-dict
            image-token-id (dict-ref cfg-dict "image_token_id" #f)
            device         dev
            visual         (Qwen2VLVisionEncoder vcfg 'device dev 'dtype dt 'lazy? lz)
            language-model (CausalLM tcfg 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (list visual language-model))
  (method (encode-image images) (visual images))
  (method (forward images input-ids)
    (let* ((vis   (visual images))
           (te    ((field language-model 'tok-emb) input-ids))
           (fused (%vlm-splice-embeddings te vis input-ids image-token-id)))
      (language-model 'forward-embeds fused #f 0)))
  (method (generate images prompt-ids . opts)
    (%vlm-generate-core language-model (visual images) prompt-ids image-token-id opts))
  (method (summary)
    (format "Qwen2VLModel(vis_hidden=~a, lm_hidden=~a, params=~a)"
            (field visual 'hidden-size) (field language-model 'hidden-size) (self 'num-parameters))))

;; -------------------- 3. PaliGemma (SigLIP + Linear Projector + Gemma) --------------------

(define-class PaliGemmaModel (Module)
  "Google PaliGemma Vision-Language Model (SigLIP ViT + Linear multimodal projector + Gemma CausalLM)."
  (fields config image-token-id vision-tower projector language-model)
  (constructor (cfg-dict . opts)
    (let* ((ocfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev  (dict-ref ocfg 'device 'cpu))
           (dt   (dict-ref ocfg 'dtype 'float32))
           (lz   (dict-ref ocfg 'lazy? #f))
           (vcfg (or (dict-ref cfg-dict "vision_config" #f) (make-dict)))
           (tcfg (or (dict-ref cfg-dict "text_config" #f) (make-dict)))
           (vdim (dict-ref vcfg "hidden_size" 768))
           (tdim (dict-ref tcfg "hidden_size" 512)))
      (unless (zoo-dict-has? tcfg "model_type") (dict-set! tcfg "model_type" "gemma2"))
      (setq config         cfg-dict
            image-token-id (dict-ref cfg-dict "image_token_index" #f)
            device         dev
            vision-tower   (SigLIPVisionEncoder vcfg 'use-head? #f 'device dev 'dtype dt 'lazy? lz)
            projector      (ZooLinear vdim tdim 'bias #t 'device dev 'dtype dt 'lazy? lz)
            language-model (CausalLM tcfg 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (list vision-tower projector language-model))
  (method (encode-image images)
    (projector (vision-tower 'forward-tokens images)))
  (method (forward images input-ids)
    (let* ((vis    (self 'encode-image images))
           (escale (field language-model 'embed-scale))
           (te     (* ((field language-model 'tok-emb) input-ids) escale))
           (fused  (%vlm-splice-embeddings te vis input-ids image-token-id)))
      (language-model 'forward-embeds fused #f 0)))
  (method (generate images prompt-ids . opts)
    (%vlm-generate-core language-model (self 'encode-image images) prompt-ids image-token-id opts))
  (method (summary)
    (format "PaliGemmaModel(siglip=~a, gemma=~a, params=~a)"
            (field vision-tower 'hidden-size) (field language-model 'hidden-size) (self 'num-parameters))))

;; -------------------- 4. InternVL (InternViT + Pixel-Unshuffle + MLP + LLM) --------------------

(define-class InternVLModel (Module)
  "InternVL 2/2.5 Multimodal Model: ViT encoder + 2x2 Pixel-Unshuffle (4x spatial token compression)
+ LayerNorm-MLP projector + CausalLM."
  (fields config image-token-id downsample-ratio vision-tower proj-ln proj-fc1 proj-fc2 language-model)
  (constructor (cfg-dict . opts)
    (let* ((ocfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev  (dict-ref ocfg 'device 'cpu))
           (dt   (dict-ref ocfg 'dtype 'float32))
           (lz   (dict-ref ocfg 'lazy? #f))
           (vcfg (or (dict-ref cfg-dict "vision_config" #f) (make-dict)))
           (tcfg (or (dict-ref cfg-dict "llm_config" #f) (dict-ref cfg-dict "text_config" #f) (make-dict)))
           (vdim (dict-ref vcfg "hidden_size" 768))
           (tdim (dict-ref tcfg "hidden_size" 512))
           (ds   (dict-ref cfg-dict "downsample_factor" 2))
           (pin  (* vdim ds ds)))
      (setq config           cfg-dict
            image-token-id   (dict-ref cfg-dict "image_token_id" #f)
            downsample-ratio ds
            device           dev
            vision-tower     (SigLIPVisionEncoder vcfg 'use-head? #f 'device dev 'dtype dt 'lazy? lz)
            proj-ln          (ZooLayerNorm pin 'eps 1e-6 'device dev 'dtype dt 'lazy? lz)
            proj-fc1         (ZooLinear pin tdim 'bias #t 'device dev 'dtype dt 'lazy? lz)
            proj-fc2         (ZooLinear tdim tdim 'bias #t 'device dev 'dtype dt 'lazy? lz)
            language-model   (CausalLM tcfg 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (list vision-tower proj-ln proj-fc1 proj-fc2 language-model))
  (method (encode-image images)
    (let* ((toks (vision-tower 'forward-tokens images))     ; [B, gh*gw, D]
           (B    (toks 'size 0))
           (N    (toks 'size 1))
           (D    (toks 'size 2))
           (g    (inexact->exact (round (sqrt (* 1.0 N)))))
           (r    downsample-ratio)
           (gr   (quotient g r))
           ;; Pixel-unshuffle 2D grid [B, gr, r, gr, r, D] -> [B, gr*gr, r*r*D]
           (unsh ((((toks 'reshape (list B gr r gr r D)) 'permute '(0 1 3 2 4 5)) 'contiguous)
                  'reshape (list B (* gr gr) (* r r D)))))
      (proj-fc2 (nn-gelu (proj-fc1 (proj-ln unsh))))))
  (method (forward images input-ids)
    (let* ((vis   (self 'encode-image images))
           (te    ((field language-model 'tok-emb) input-ids))
           (fused (%vlm-splice-embeddings te vis input-ids image-token-id)))
      (language-model 'forward-embeds fused #f 0)))
  (method (generate images prompt-ids . opts)
    (%vlm-generate-core language-model (self 'encode-image images) prompt-ids image-token-id opts))
  (method (summary)
    (format "InternVLModel(vit=~a, ds=~ax, lm=~a, params=~a)"
            (field vision-tower 'hidden-size) downsample-ratio
            (field language-model 'hidden-size) (self 'num-parameters))))

;; -------------------- 5. Meta Muse Glimmer (Perception ViT + Adapter + SWA/NoPE Decoder) --------------------

(define-class MuseGlimmerVisionEncoder (Module)
  "Meta Muse Glimmer Perception Vision Encoder (`model_type: \"muse_glimmer_vision\"`):
Patch embedding + `ln_pre` + 2D-RoPE ViT layers + `ln_post` + 2x2 spatial patch merge
+ 2-layer GELU `vision_adapter` + `vision_projection` into `CausalLM` hidden space."
  (fields patch-size merge-size hidden-size proj-hidden out-dim num-layers num-heads dtype
          patch-embed ln-pre blocks ln-post adapter-fc1 adapter-fc2 vision-proj)
  (constructor (vcfg-dict proj-hid out-d . opts)
    (let* ((ocfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev  (dict-ref ocfg 'device 'cpu))
           (dt   (dict-ref ocfg 'dtype 'float32))
           (lz   (dict-ref ocfg 'lazy? #f))
           (psz  (dict-ref vcfg-dict "patch_size" 14))
           (msz  (dict-ref vcfg-dict "merge_size" 2))
           (hs   (dict-ref vcfg-dict "hidden_size" 1536))
           (nl   (dict-ref vcfg-dict "num_hidden_layers" 4))
           (nh   (dict-ref vcfg-dict "num_attention_heads" 16))
           (hid  (dict-ref vcfg-dict "intermediate_size" (* 4 hs)))
           (eps  (* 1.0 (dict-ref vcfg-dict "layer_norm_eps" 1e-5)))
           (m-in (* hs msz msz)))
      (setq patch-size  psz
            merge-size  msz
            hidden-size hs
            proj-hidden proj-hid
            out-dim     out-d
            num-layers  nl
            num-heads   nh
            device      dev
            dtype       dt
            patch-embed (ZooConv2d 3 hs psz psz 0 'bias #f 'device dev 'dtype dt 'lazy? lz)
            ln-pre      (ZooLayerNorm hs 'eps eps 'device dev 'dtype dt 'lazy? lz)
            blocks      (let lp ((i 0) (acc '()))
                          (if (>= i nl) (reverse acc)
                              (lp (+ i 1) (cons (CLIPBlock hs nh hid 'causal? #f 'eps eps 'device dev 'dtype dt 'lazy? lz) acc))))
            ln-post     (ZooLayerNorm hs 'eps eps 'device dev 'dtype dt 'lazy? lz)
            adapter-fc1 (ZooLinear m-in proj-hid 'bias #f 'device dev 'dtype dt 'lazy? lz)
            adapter-fc2 (ZooLinear proj-hid proj-hid 'bias #f 'device dev 'dtype dt 'lazy? lz)
            vision-proj (ZooLinear proj-hid out-d 'bias #f 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules)
    (append (list patch-embed ln-pre ln-post adapter-fc1 adapter-fc2 vision-proj) blocks))
  (method (forward images)
    (let* ((B   (images 'size 0))
           (pe  (patch-embed images))                       ; [B, D, gh, gw]
           (gh  (pe 'size 2))
           (gw  (pe 'size 3))
           (h   (ln-pre ((pe 'flatten 2) 'transpose 1 2))))
      (for-each (lambda (b) (setq h (b h))) blocks)
      (let* ((hn  (ln-post h))
             (m   merge-size)
             (ghm (quotient gh m))
             (gwm (quotient gw m))
             (g4  (hn 'reshape (list B ghm m gwm m hidden-size)))
             (mrg (((g4 'permute '(0 1 3 2 4 5)) 'contiguous)
                   'reshape (list B (* ghm gwm) (* m m hidden-size)))))
        (vision-proj (adapter-fc2 (nn-gelu (adapter-fc1 mrg))))))))

(define-class MuseGlimmerModel (Module)
  "Meta Muse Glimmer (`meta-models/Muse-Glimmer-1.5-30B`, `model_type: \"muse_glimmer\"`)
Multimodal VLM combining the Perception Vision Encoder + 2x2 Merge + GELU Vision Adapter
with the hybrid Sliding-Window / Full-NoPE Output-Gated Attention `CausalLM` text backbone."
  (fields config image-token-id vision-tower language-model)
  (constructor (cfg-dict . opts)
    (let* ((ocfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev  (dict-ref ocfg 'device 'cpu))
           (dt   (dict-ref ocfg 'dtype 'float32))
           (lz   (dict-ref ocfg 'lazy? #f))
           (vcfg (or (dict-ref cfg-dict "vision_config" #f) (make-dict)))
           (tcfg (or (dict-ref cfg-dict "text_config" #f) (make-dict)))
           (phid (dict-ref cfg-dict "projector_hidden_size" 4096))
           (tdim (dict-ref tcfg "hidden_size" 6656)))
      (unless (zoo-dict-has? tcfg "model_type") (dict-set! tcfg "model_type" "muse_glimmer_text"))
      (setq config         cfg-dict
            image-token-id (dict-ref cfg-dict "image_token_id" 200092)
            device         dev
            vision-tower   (MuseGlimmerVisionEncoder vcfg phid tdim 'device dev 'dtype dt 'lazy? lz)
            language-model (CausalLM tcfg 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules) (list vision-tower language-model))
  (method (encode-image images) (vision-tower images))
  (method (forward images input-ids)
    (let* ((vis   (vision-tower images))
           (te    ((field language-model 'tok-emb) input-ids))
           (fused (%vlm-splice-embeddings te vis input-ids image-token-id)))
      (language-model 'forward-embeds fused #f 0)))
  (method (generate images prompt-ids . opts)
    (%vlm-generate-core language-model (vision-tower images) prompt-ids image-token-id opts))
  (method (summary)
    (format "MuseGlimmerModel(vis=~a, lm=~a, layers=~a, params=~a)"
            (field vision-tower 'hidden-size) (field language-model 'hidden-size)
            (field language-model 'num-layers) (self 'num-parameters))))
