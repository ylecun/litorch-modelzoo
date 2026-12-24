;; ============================================================================
;; packages/genmodels/init.scm — Generative Image & Video Models for LiTorch
;; ============================================================================

(define __doc__
  "Generative Image & Video models for LiTorch: AutoencoderKL VAE (SD/SDXL/FLUX), DiT (AdaLN-Zero), FLUX & SD3 MMDiT (Dual+Single-Stream 2D-RoPE Rectified Flow), and VideoDiT (3D Patchify + 3D-RoPE).")

(import "nnlib")
(import "modelzoo")

(load "vae.scm")
(load "dit.scm")
(load "mmdit.scm")
(load "video_dit.scm")
(load "loader.scm")

(zoo-register-loader! 'genmodels (lambda (repo opts) (apply gen-load repo opts)))
