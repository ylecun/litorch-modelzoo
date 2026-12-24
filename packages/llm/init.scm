;; ============================================================================
;; packages/llm/init.scm — Native Hugging Face Open-Weights LLM, MoE & SSM Runtime
;; ============================================================================
;;
;; Load via:
;;   (import "llm")
;;   ;; or namespaced:
;;   (import "llm" as 'llm)
;;
;; Supported families:
;;   - Dense LLMs : Qwen3, Qwen2/2.5, Llama 3, Mistral/Ministral 3, SmolLM2, Gemma 2/3, Phi-3/4
;;   - Sparse MoE : Qwen3-MoE, Mixtral, DeepSeek-V3 (shared+routed experts), GPT-OSS
;;   - Latent Attn: DeepSeek MLA (`MLAAttention`)
;;   - State Space: Mamba Selective Scan S6 (`MambaBlock`, `MambaLM`)

(define __doc__
  "Native Hugging Face Open-Weights LLM, MoE & SSM runtime for LiTorch: Qwen3/Qwen3-MoE, Llama 3, Mistral/Ministral 3, Gemma 2/3, Phi-3/4, DeepSeek-V3 (MLA + MoE), GPT-OSS, and Mamba S6.")

(import "nnlib")
(import "modelzoo")

(load "bpe.scm")
(load "model.scm")
(load "nemotron.scm")
(load "loader.scm")

(define *llm-recommended-models*
  '(("qwen3-0.6b"         . "Qwen/Qwen3-0.6B")
    ("qwen3-1.7b"         . "Qwen/Qwen3-1.7B")
    ("qwen3-4b"           . "Qwen/Qwen3-4B")
    ("qwen3-8b"           . "Qwen/Qwen3-8B")
    ("qwen3-14b"          . "Qwen/Qwen3-14B")
    ("qwen3-30b-a3b"      . "Qwen/Qwen3-30B-A3B")
    ("llama-3.2-1b"       . "meta-llama/Llama-3.2-1B-Instruct")
    ("llama-3.2-3b"       . "meta-llama/Llama-3.2-3B-Instruct")
    ("ministral-3-3b"     . "mistralai/Ministral-3-3B-Instruct-2512")
    ("ministral-3-8b"     . "mistralai/Ministral-3-8B-Instruct-2512")
    ("ministral-3-14b"    . "mistralai/Ministral-3-14B-Instruct-2512")
    ("smollm2-135m"       . "HuggingFaceTB/SmolLM2-135M-Instruct")
    ("smollm2-360m"       . "HuggingFaceTB/SmolLM2-360M-Instruct")
    ("gemma-2-2b"         . "google/gemma-2-2b-it")
    ("gemma-3-1b"         . "google/gemma-3-1b-it")
    ("gemma-3-4b"         . "google/gemma-3-4b-it")
    ("phi-3.5-mini"       . "microsoft/Phi-3.5-mini-instruct")
    ("phi-4"              . "microsoft/phi-4")
    ("deepseek-v3-lite"   . "deepseek-ai/DeepSeek-V2-Lite")
    ("gpt-oss-20b"        . "openai/gpt-oss-20b")
    ("mamba-130m"         . "state-spaces/mamba-130m-hf")
    ("mamba-370m"         . "state-spaces/mamba-370m-hf")
    ("muse-glimmer-1.5"   . "meta-models/Muse-Glimmer-1.5-30B")
    ("muse-glimmer-30b"   . "meta-models/Muse-Glimmer-30B")
    ("nemotron-h-4b"      . "nvidia/Nemotron-H-4B-Instruct-128K")
    ("nemotron-h-8b"      . "nvidia/Nemotron-H-8B-Base-8K")
    ("nemotron-3-nano-30b" . "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16")
    ("llama-nemotron-8b"  . "nvidia/Llama-3.1-Nemotron-Nano-8B-v1"))
  "Curated short aliases for open-weights Hugging Face LLMs, MoEs, Mamba SSMs, Nemotron-H & Muse Glimmer.")

(define (llm-resolve-alias name-or-repo)
  "Resolve a short alias like \"qwen3-4b\", \"gemma-3-1b\", or \"mamba-130m\" to its HF repo ID."
  (let ((hit (assoc name-or-repo *llm-recommended-models*)))
    (if hit (cdr hit) name-or-repo)))

;; Register into unified `modelzoo` dispatcher
(zoo-register-loader! 'llm (lambda (repo opts) (apply llm-load repo opts)))
