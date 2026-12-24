;; ============================================================================
;; packages/genmodels/video_dit.scm — 3D Video Diffusion Transformer (VideoDiT)
;; ============================================================================
;;
;; CogVideoX / Wan / Open-Sora style spatiotemporal Video DiT:
;;   - 3D Tubelet Patchify: `ZooConv3d(C -> D, kernel=(pt, ph, pw), stride=(pt, ph, pw))`
;;   - Factorized 3D RoPE (`zoo-make-rope-3d`) over (T', H', W') video latent grid
;;   - AdaLN-Zero Spatiotemporal Transformer blocks (`AdaLNZeroBlock`)
;;   - 3D Unpatchify back to `[B, C, T, H, W]` + Rectified Flow video sampler

(define-class VideoDiTModel (Module)
  "3D Patchify + 3D-RoPE Spatiotemporal Video Diffusion Transformer (CogVideoX / Wan style)."
  (fields config in-ch patch-t patch-s hidden-size num-layers num-heads dtype
          patch-embed t-embed txt-proj blocks final-ln final-ada final-proj)
  (constructor (cfg-dict . opts)
    (let* ((ocfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev  (dict-ref ocfg 'device 'cpu))
           (dt   (dict-ref ocfg 'dtype 'float32))
           (lz   (dict-ref ocfg 'lazy? #f))
           (ic   (dict-ref cfg-dict "in_channels" 16))
           (pt   (dict-ref cfg-dict "patch_size_t" 2))
           (ps   (dict-ref cfg-dict "patch_size" 2))
           (hs   (dict-ref cfg-dict "hidden_size" 384))
           (nl   (dict-ref cfg-dict "num_hidden_layers" 4))
           (nh   (dict-ref cfg-dict "num_attention_heads" 6))
           (td   (dict-ref cfg-dict "text_embed_dim" 256))
           (hid  (* 4 hs)))
      (setq config      cfg-dict
            in-ch       ic
            patch-t     pt
            patch-s     ps
            hidden-size hs
            num-layers  nl
            num-heads   nh
            device      dev
            dtype       dt
            patch-embed (ZooConv3d ic hs (list pt ps ps) (list pt ps ps) 0 'device dev 'dtype dt 'lazy? lz)
            t-embed     (SinusoidalTimestepEmbed hs 'freq-dim 256 'device dev 'dtype dt 'lazy? lz)
            txt-proj    (ZooLinear td hs 'device dev 'dtype dt 'lazy? lz)
            blocks      (let lp ((i 0) (acc '()))
                          (if (>= i nl) (reverse acc)
                              (lp (+ i 1) (cons (AdaLNZeroBlock hs nh hid 'device dev 'dtype dt 'lazy? lz) acc))))
            final-ln    (ZooLayerNorm hs 'affine? #f 'eps 1e-6 'device dev 'dtype dt 'lazy? lz)
            final-ada   (ZooLinear hs (* 2 hs) 'device dev 'dtype dt 'lazy? lz)
            final-proj  (ZooLinear hs (* pt ps ps ic) 'device dev 'dtype dt 'lazy? lz))))
  (method (submodules)
    (append (list patch-embed t-embed txt-proj final-ln final-ada final-proj) blocks))
  (method (forward video-latents timesteps . rest)
    "Predict 3D video velocity `[B, C, T, H, W]` from noisy video latents, `timesteps [B]`, and optional pooled `txt [B, td]`."
    (let* ((txt  (if (pair? rest) (car rest) #f))
           (B    (video-latents 'size 0))
           (pe   (patch-embed video-latents))               ; [B, D, gt, gh, gw]
           (gt   (pe 'size 2))
           (gh   (pe 'size 3))
           (gw   (pe 'size 4))
           (h    ((pe 'flatten 2) 'transpose 1 2))          ; [B, gt*gh*gw, D]
           (c    (if txt (+ (t-embed timesteps) (txt-proj txt)) (t-embed timesteps)))
           (rope (zoo-make-rope-3d gt gh gw (quotient hidden-size num-heads)
                                   'device (video-latents 'device) 'dtype (video-latents 'dtype)))
           (rc   (car rope))
           (rs   (cdr rope)))
      (for-each (lambda (b) (setq h (b h c rc rs))) blocks)
      (let* ((fm  ((final-ada (nn-silu c)) 'unsqueeze 1))
             (out (final-proj (%gen-modulate (final-ln h)
                                             (fm 'narrow -1 0 hidden-size)
                                             (fm 'narrow -1 hidden-size hidden-size))))
             (x7  (out 'reshape (list B gt gh gw patch-t patch-s patch-s in-ch))))
        (((x7 'permute '(0 7 1 4 2 5 3 6)) 'contiguous)
         'reshape (list B in-ch (* gt patch-t) (* gh patch-s) (* gw patch-s))))))
  (method (sample-video z-init . opts)
    "Integrate Rectified Flow ODE over 5D video latents `[B, C, T, H, W]`."
    (let* ((cfg   (%nn-parse-opts opts '((steps . 8) (txt . #f))))
           (steps (dict-ref cfg 'steps 8))
           (txt   (dict-ref cfg 'txt #f))
           (B     (z-init 'size 0))
           (dt-sz (/ 1.0 (* 1.0 steps))))
      (no-grad
        (let lp ((s 0) (z z-init))
          (if (>= s steps)
              z
              (let* ((t-ten (tensor-full (list B) (/ (* 1.0 s) (* 1.0 steps)) 'dtype (z 'dtype) 'device (z 'device)))
                     (v     (self 'forward z t-ten txt)))
                (lp (+ s 1) (+ z (* v dt-sz)))))))))
  (method (summary)
    (format "VideoDiTModel(in_ch=~a, patch=(~a,~a,~a), hidden=~a, layers=~a, params=~a)"
            in-ch patch-t patch-s patch-s hidden-size num-layers (self 'num-parameters))))
