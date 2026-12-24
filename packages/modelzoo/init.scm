;; ============================================================================
;; packages/modelzoo/init.scm — Unified LiTorch Model Zoo Core Hub
;; ============================================================================
;;
;; Load via:
;;   (import "modelzoo")
;;   ;; or:
;;   (import "modelzoo" as 'zoo)
;;
;; Quick start:
;;   (zoo-list)
;;   (zoo-list 'vision)
;;   (zoo-search "dino")
;;   (zoo-info "dinov2-small")
;;   (zoo-load "qwen3-0.6b" 'device (torch-default-device) 'dtype 'bfloat16)

(define __doc__
  "Unified LiTorch Model Zoo core hub: shared C++17 JSON parser & Hugging Face BPE tokenizer, sharded .safetensors checkpoint I/O, precision-safe lazy layers, 1D/2D/3D RoPE, and cross-modality `zoo-load` / `zoo-list` / `zoo-search` catalog.")

(import "nnlib")

(load "native.scm")
(load "layers.scm")
(load "hub.scm")
(load "registry.scm")
