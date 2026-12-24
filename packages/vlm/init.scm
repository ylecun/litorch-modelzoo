;; ============================================================================
;; packages/vlm/init.scm — Multimodal Vision-Language Models for LiTorch
;; ============================================================================

(define __doc__
  "Multimodal Vision-Language Models for LiTorch: LLaVA, Qwen2/2.5-VL, PaliGemma, and InternVL with KV-cached image+text generation.")

(import "nnlib")
(import "modelzoo")
(import "llm")
(import "vision")

(load "models.scm")
(load "loader.scm")

(zoo-register-loader! 'vlm (lambda (repo opts) (apply vlm-load repo opts)))
