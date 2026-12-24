;; Automated test suite for `packages/genmodels` (AutoencoderKL, DiT, FLUX/SD3 MMDiT, VideoDiT)

(import "genmodels")

(define *p* 0)
(define *f* 0)
(define (chk name cond-val)
  (if cond-val
      (setq *p* (+ *p* 1))
      (begin (setq *f* (+ *f* 1))
             (println "  FAIL:" name))))

(println "=== Running test_genmodels.scm ===")
(torch-manual-seed! 42)

;; 1. AutoencoderKL VAE (4-ch SD & 16-ch FLUX) + Autograd
(define vae-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"autoencoder_kl\",\"in_channels\":3,\"latent_channels\":16,\"block_out_channels\":[16,32],\"norm_num_groups\":8,\"scaling_factor\":0.3611,\"shift_factor\":0.1159}"))
(define vae (AutoencoderKL vae-cfg))
(define img (tensor-randn '(2 3 16 16)))
(define v-out (vae img))
(chk "AutoencoderKL 16-ch latent shape [2, 16, 8, 8]" (equal? ((dict-ref v-out 'mean) 'shape) '(2 16 8 8)))
(chk "AutoencoderKL recon shape [2, 3, 16, 16]"      (equal? ((dict-ref v-out 'recon) 'shape) '(2 3 16 16)))
(let ((vloss (+ (nn-mse-loss (dict-ref v-out 'recon) img) (* (dict-ref v-out 'kl) 1e-4))))
  (vloss 'backward!)
  (chk "AutoencoderKL autograd flows to enc-in"
       (let ((w (field (field vae 'enc-in) 'weight)))
         (and (w 'grad) (> (((tensor-abs (w 'grad)) 'sum) 'item) 0.0)))))
(let* ((z (no-grad (vae 'encode-latent img)))
       (r (no-grad (vae 'decode z))))
  (chk "AutoencoderKL encode-latent -> decode shape" (equal? (r 'shape) '(2 3 16 16))))

;; 2. DiT (Diffusion Transformer with AdaLN-Zero + CFG Rectified Flow sampler)
(define dit-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"dit\",\"in_channels\":4,\"patch_size\":2,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_classes\":10,\"mlp_ratio\":2.0}"))
(define dit (DiTModel dit-cfg))
(define lat (tensor-randn '(2 4 8 8)))
(define ts  (tensor '(0.2 0.8) 'dtype 'float32))
(define ys  (tensor '(3 7) 'dtype 'int64))
(define v-pred (dit lat ts ys))
(chk "DiT velocity output shape [2, 4, 8, 8]" (equal? (v-pred 'shape) '(2 4 8 8)))
(((v-pred 'pow 2.0) 'mean) 'backward!)
(chk "DiT autograd flows through AdaLN-Zero"
     (let ((w (field (field dit 'final-proj) 'weight)))
       (and (w 'grad) (> (((tensor-abs (w 'grad)) 'sum) 'item) 0.0))))
(define dit-smp (dit 'sample-flow lat ys 'steps 4 'cfg-scale 2.0))
(chk "DiT CFG Rectified Flow sampler shape [2, 4, 8, 8]" (equal? (dit-smp 'shape) '(2 4 8 8)))

;; 3. FLUX / SD3 MMDiT (Dual-Stream Joint Attention + Single-Stream Parallel Blocks)
(define flux-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"flux\",\"in_channels\":8,\"patch_size\":2,\"hidden_size\":32,\"num_attention_heads\":4,\"num_layers\":2,\"num_single_layers\":2,\"joint_attention_dim\":24,\"pooled_projection_dim\":24}"))
(define flux (FLUXModel flux-cfg))
(define fl-z (tensor-randn '(1 8 8 8)))
(define fl-t (tensor '(0.5) 'dtype 'float32))
(define txt  (tensor-randn '(1 6 24)))
(define ptxt (tensor-randn '(1 24)))
(define fl-v (flux fl-z fl-t txt ptxt))
(chk "FLUX MMDiT velocity shape [1, 8, 8, 8]" (equal? (fl-v 'shape) '(1 8 8 8)))
(define fl-smp (flux 'sample-rectified-flow fl-z txt ptxt 'steps 4))
(chk "FLUX Rectified Flow Euler sampler shape [1, 8, 8, 8]" (equal? (fl-smp 'shape) '(1 8 8 8)))

;; 4. VideoDiT (3D Tubelet Patchify + 3D RoPE + Rectified Flow Video Sampler)
(define vdit-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"video_dit\",\"in_channels\":4,\"patch_size_t\":2,\"patch_size\":2,\"hidden_size\":48,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"text_embed_dim\":16}"))
(define vdit (VideoDiTModel vdit-cfg))
(define vz   (tensor-randn '(1 4 4 8 8)))
(define vtxt (tensor-randn '(1 16)))
(define vv   (vdit vz fl-t vtxt))
(chk "VideoDiT 5D velocity output shape [1, 4, 4, 8, 8]" (equal? (vv 'shape) '(1 4 4 8 8)))
(define vsmp (vdit 'sample-video vz 'steps 3 'txt vtxt))
(chk "VideoDiT Rectified Flow video sampler shape [1, 4, 4, 8, 8]" (equal? (vsmp 'shape) '(1 4 4 8 8)))

(println (format "test_genmodels.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_genmodels.scm failed"))
