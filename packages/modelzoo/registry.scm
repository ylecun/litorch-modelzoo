;; ============================================================================
;; packages/modelzoo/registry.scm — Unified Cross-Modality Model Zoo Catalog
;; ============================================================================
;;
;; Central catalog and one-line loader across all 6 `litorch-modelzoo` modalities:
;;   - `llm`       : Qwen3, Qwen3-MoE, Llama 3, Mistral/Ministral 3, Gemma 2/3, Phi-3/4, DeepSeek-V3/MLA, Mamba
;;   - `vision`    : DINOv2, DINOv3, CLIP, SigLIP/SigLIP-2, SAM/SAM-2, Depth Anything V2, V-JEPA 2
;;   - `vlm`       : LLaVA, Qwen2.5-VL, PaliGemma, InternVL
;;   - `speech`    : Whisper, Wav2Vec 2.0, HuBERT, EnCodec, DAC
;;   - `genmodels` : AutoencoderKL VAE, DiT, FLUX / SD3 MMDiT, VideoDiT
;;   - `detection` : DETR, RT-DETR, YOLOv8/YOLOv11, Mask2Former
;;
;; Usage:
;;   (import "modelzoo")
;;   (zoo-list)                    ; list all curated presets
;;   (zoo-list 'vision)            ; filter by modality
;;   (zoo-search "dino")           ; search by keyword
;;   (zoo-info "dinov2-small")     ; inspect metadata & repo ID
;;   (zoo-load "qwen3-0.6b" 'device 'xpu)

;; Entry format: (alias modality package repo-id family description)
(define *zoo-catalog*
  '(;; ---- LLMs, MoE & SSM (`llm`) ----
    ("qwen3-0.6b"         llm "llm" "Qwen/Qwen3-0.6B"                                  qwen3       "Qwen3 0.6B dense decoder (GQA + QK-RMSNorm)")
    ("qwen3-1.7b"         llm "llm" "Qwen/Qwen3-1.7B"                                  qwen3       "Qwen3 1.7B dense decoder (GQA + QK-RMSNorm)")
    ("qwen3-4b"           llm "llm" "Qwen/Qwen3-4B"                                    qwen3       "Qwen3 4B dense decoder (GQA + QK-RMSNorm)")
    ("qwen3-8b"           llm "llm" "Qwen/Qwen3-8B"                                    qwen3       "Qwen3 8B dense decoder (GQA + QK-RMSNorm)")
    ("qwen3-30b-a3b"      llm "llm" "Qwen/Qwen3-30B-A3B"                               qwen3-moe   "Qwen3 30B-A3B Sparse MoE (128 experts, top-8)")
    ("llama-3.2-1b"       llm "llm" "meta-llama/Llama-3.2-1B-Instruct"                 llama       "Meta Llama 3.2 1B Instruct")
    ("llama-3.2-3b"       llm "llm" "meta-llama/Llama-3.2-3B-Instruct"                 llama       "Meta Llama 3.2 3B Instruct")
    ("ministral-3-3b"     llm "llm" "mistralai/Ministral-3-3B-Instruct-2512"           mistral3    "Mistral Ministral 3 3B Instruct")
    ("ministral-3-8b"     llm "llm" "mistralai/Ministral-3-8B-Instruct-2512"           mistral3    "Mistral Ministral 3 8B Instruct")
    ("smollm2-135m"       llm "llm" "HuggingFaceTB/SmolLM2-135M-Instruct"              llama       "HuggingFace SmolLM2 135M Instruct")
    ("smollm2-360m"       llm "llm" "HuggingFaceTB/SmolLM2-360M-Instruct"              llama       "HuggingFace SmolLM2 360M Instruct")
    ("gemma-2-2b"         llm "llm" "google/gemma-2-2b-it"                             gemma2      "Google Gemma 2 2B (GeGLU, logit softcap, alternating SWA)")
    ("gemma-3-1b"         llm "llm" "google/gemma-3-1b-it"                             gemma3      "Google Gemma 3 1B (QK-Norm, GeGLU, local/global RoPE)")
    ("gemma-3-4b"         llm "llm" "google/gemma-3-4b-it"                             gemma3      "Google Gemma 3 4B (QK-Norm, GeGLU, local/global RoPE)")
    ("phi-3.5-mini"       llm "llm" "microsoft/Phi-3.5-mini-instruct"                  phi3        "Microsoft Phi-3.5 Mini (fused QKV/GateUp + LongRoPE)")
    ("phi-4"              llm "llm" "microsoft/phi-4"                                  phi3        "Microsoft Phi-4 14B")
    ("deepseek-v3-lite"   llm "llm" "deepseek-ai/DeepSeek-V2-Lite"                     deepseek    "DeepSeek MLA (Multi-Head Latent Attention) + Shared/Routed MoE")
    ("gpt-oss-20b"        llm "llm" "openai/gpt-oss-20b"                               moe         "OpenAI GPT-OSS 20B Sparse MoE")
    ("mamba-130m"         llm "llm" "state-spaces/mamba-130m-hf"                       mamba       "Mamba 130M Selective State-Space Model (S6)")
    ("mamba-370m"         llm "llm" "state-spaces/mamba-370m-hf"                       mamba       "Mamba 370M Selective State-Space Model (S6)")
    ("muse-glimmer-1.5"   llm "llm" "meta-models/Muse-Glimmer-1.5-30B"                 muse_glimmer "Meta Muse Glimmer 1.5 30B text backbone (3:1 SWA/NoPE, gated attn, softcap)")
    ("muse-glimmer-30b"   llm "llm" "meta-models/Muse-Glimmer-30B"                     muse_glimmer "Meta Muse Glimmer 30B text backbone (3:1 SWA/NoPE, gated attn, softcap)")
    ("nemotron-h-4b"      llm "llm" "nvidia/Nemotron-H-4B-Instruct-128K"               nemotron_h  "NVIDIA Nemotron-H 4B hybrid Mamba-2 + Relu2-MLP + GQA Attention")
    ("nemotron-h-8b"      llm "llm" "nvidia/Nemotron-H-8B-Base-8K"                     nemotron_h  "NVIDIA Nemotron-H 8B hybrid Mamba-2 + Relu2-MLP + GQA Attention")
    ("nemotron-3-nano-30b" llm "llm" "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"      nemotron_h  "NVIDIA Nemotron-3 Nano 30B-A3B hybrid Mamba-2 + Relu2 Sparse MoE + Attention")
    ("llama-nemotron-8b"  llm "llm" "nvidia/Llama-3.1-Nemotron-Nano-8B-v1"             llama       "NVIDIA Llama-3.1-Nemotron Nano 8B reasoning LLM")

    ;; ---- Vision Foundation Models (`vision`) ----
    ("dinov2-small"       vision "vision" "facebook/dinov2-small"                      dinov2      "Meta DINOv2 ViT-S/14 self-supervised vision backbone")
    ("dinov2-base"        vision "vision" "facebook/dinov2-base"                       dinov2      "Meta DINOv2 ViT-B/14 self-supervised vision backbone")
    ("dinov2-large"       vision "vision" "facebook/dinov2-large"                      dinov2      "Meta DINOv2 ViT-L/14 self-supervised vision backbone")
    ("dinov2-reg-base"    vision "vision" "facebook/dinov2-with-registers-base"        dinov2      "Meta DINOv2 ViT-B/14 with 4 register tokens")
    ("dinov3-base"        vision "vision" "facebook/dinov3-vitb16-pretrain-lvd1689m"   dinov3      "Meta DINOv3 ViT-B/16 with 2D RoPE & register tokens")
    ("clip-vit-b32"       vision "vision" "openai/clip-vit-base-patch32"               clip        "OpenAI CLIP ViT-B/32 dual image-text encoder")
    ("clip-vit-b16"       vision "vision" "openai/clip-vit-base-patch16"               clip        "OpenAI CLIP ViT-B/16 dual image-text encoder")
    ("siglip-base"        vision "vision" "google/siglip-base-patch16-224"             siglip      "Google SigLIP ViT-B/16 sigmoid image-text encoder (MAP head)")
    ("siglip2-base"       vision "vision" "google/siglip2-base-patch16-224"            siglip      "Google SigLIP-2 ViT-B/16 vision-language encoder")
    ("sam-vit-base"       vision "vision" "facebook/sam-vit-base"                      sam         "Meta Segment Anything (SAM) ViT-B promptable segmentation")
    ("sam2-hiera-tiny"    vision "vision" "facebook/sam2-hiera-tiny"                   sam         "Meta SAM-2 Tiny promptable image/video segmentation")
    ("depth-anything-v2-s" vision "vision" "depth-anything/Depth-Anything-V2-Small-hf" depth       "Depth Anything V2 Small (DINOv2 + DPT monocular depth)")
    ("depth-anything-v2-b" vision "vision" "depth-anything/Depth-Anything-V2-Base-hf"  depth       "Depth Anything V2 Base (DINOv2 + DPT monocular depth)")
    ("vjepa2-vitl"        vision "vision" "facebook/vjepa2-vitl-fpc64-256"             vjepa2      "Meta V-JEPA 2 ViT-L 3D spatiotemporal video encoder + predictor")

    ;; ---- Multimodal VLMs (`vlm`) ----
    ("llava-1.5-7b"       vlm "vlm" "llava-hf/llava-1.5-7b-hf"                         llava       "LLaVA 1.5 7B (CLIP ViT-L + 2-layer MLP projector + Llama)")
    ("qwen2.5-vl-3b"      vlm "vlm" "Qwen/Qwen2.5-VL-3B-Instruct"                      qwen2-vl    "Qwen2.5-VL 3B (2D-RoPE ViT + patch merger + M-RoPE Qwen2.5)")
    ("paligemma-3b"       vlm "vlm" "google/paligemma-3b-pt-224"                       paligemma   "Google PaliGemma 3B (SigLIP + linear projector + Gemma)")
    ("internvl-2.5-2b"    vlm "vlm" "OpenGVLab/InternVL2_5-2B"                         internvl    "InternVL 2.5 2B (InternViT + 4x pixel-unshuffle + MLP + LLM)")
    ("muse-glimmer-1.5-vl" vlm "vlm" "meta-models/Muse-Glimmer-1.5-30B"                muse_glimmer "Meta Muse Glimmer 1.5 30B Multimodal VLM (Perception ViT + Adapter + SWA/NoPE)")
    ("muse-glimmer-30b-vl" vlm "vlm" "meta-models/Muse-Glimmer-30B"                    muse_glimmer "Meta Muse Glimmer 30B Multimodal VLM (Perception ViT + Adapter + SWA/NoPE)")

    ;; ---- Audio & Speech (`speech`) ----
    ("whisper-tiny"       speech "speech" "openai/whisper-tiny"                        whisper     "OpenAI Whisper Tiny (39M) encoder-decoder ASR")
    ("whisper-base"       speech "speech" "openai/whisper-base"                        whisper     "OpenAI Whisper Base (74M) encoder-decoder ASR")
    ("whisper-small"      speech "speech" "openai/whisper-small"                       whisper     "OpenAI Whisper Small (244M) encoder-decoder ASR")
    ("wav2vec2-base"      speech "speech" "facebook/wav2vec2-base-960h"                wav2vec2    "Meta Wav2Vec 2.0 Base self-supervised speech + CTC ASR")
    ("hubert-base"        speech "speech" "facebook/hubert-base-ls960"                 wav2vec2    "Meta HuBERT Base self-supervised speech encoder")
    ("encodec-24khz"      speech "speech" "facebook/encodec_24khz"                     encodec     "Meta EnCodec 24kHz SEANet + Residual Vector Quantizer neural codec")
    ("dac-44khz"          speech "speech" "descript/dac_44khz"                         encodec     "Descript Audio Codec (DAC) 44.1kHz neural audio codec")

    ;; ---- Generative Image & Video (`genmodels`) ----
    ("sd-vae"             genmodels "genmodels" "stabilityai/sd-vae-ft-mse"            vae         "Stable Diffusion AutoencoderKL 4-ch latent VAE")
    ("flux-vae"           genmodels "genmodels" "black-forest-labs/FLUX.1-dev"         vae         "FLUX.1 16-channel AutoencoderKL VAE (subfolder vae)")
    ("dit-xl-2"           genmodels "genmodels" "facebook/DiT-XL-2-256"                dit         "Diffusion Transformer DiT-XL/2 (AdaLN-Zero class-cond)")
    ("sd3-medium"         genmodels "genmodels" "stabilityai/stable-diffusion-3-medium" mmdit      "Stable Diffusion 3 Medium MMDiT dual-stream Rectified Flow")
    ("flux-schnell"       genmodels "genmodels" "black-forest-labs/FLUX.1-schnell"     flux        "FLUX.1 Schnell MMDiT + Single-Stream 2D-RoPE Rectified Flow")
    ("video-dit-base"     genmodels "genmodels" "THUDM/CogVideoX-2b"                   video-dit   "3D Patchify + 3D-RoPE Video Diffusion Transformer")

    ;; ---- Object Detection & Segmentation (`detection`) ----
    ("detr-resnet50"      detection "detection" "facebook/detr-resnet-50"              detr        "Meta DETR ResNet-50 end-to-end Transformer object detector")
    ("yolov8-n"           detection "detection" "Ultralytics/YOLOv8"                   yolo        "YOLOv8-Nano anchor-free C2f + SPPF + PANet + DFL detector")
    ("yolo11-s"           detection "detection" "Ultralytics/YOLO11"                   yolo        "YOLO11-Small anchor-free CSP + PANet + DFL detector")
    ("mask2former-base"   detection "detection" "facebook/mask2former-swin-base-coco-panoptic" mask2former "Meta Mask2Former universal instance/panoptic segmentation"))
  "Curated cross-modality catalog of pretrained open-weights models supported by `litorch-modelzoo`.")

(define *zoo-loaders* (make-dict)
  "Registry mapping modality symbol -> `(lambda (repo-or-alias opts) ...)` loader procedure.")

(define (zoo-register-loader! modality fn)
  "Register a loader procedure `fn` for `modality` symbol (called by modality packages on import)."
  (dict-set! *zoo-loaders* modality fn)
  modality)

(define (%zoo-str-lower s)
  (let ((n (string-length s))
        (upper "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        (lower "abcdefghijklmnopqrstuvwxyz"))
    (let lp ((i 0) (acc '()))
      (if (>= i n)
          (string-join (reverse acc) "")
          (let* ((ch (string-ref s i))
                 (mapped (let f ((j 0))
                           (cond ((>= j 26) (substring s i (+ i 1)))
                                 ((eq? ch (string-ref upper j)) (substring lower j (+ j 1)))
                                 (else (f (+ j 1)))))))
            (lp (+ i 1) (cons mapped acc)))))))

(define (%zoo-str-contains? hay needle)
  (let ((nh (string-length hay)) (nn (string-length needle)))
    (cond ((= nn 0) #t)
          ((> nn nh) #f)
          (else
           (let lp ((i 0))
             (cond ((> (+ i nn) nh) #f)
                   ((string=? (substring hay i (+ i nn)) needle) #t)
                   (else (lp (+ i 1)))))))))

(define (zoo-list . rest)
  "List curated models in `*zoo-catalog*`. Optional arg `modality` filters by `'llm`, `'vision`, `'vlm`, `'speech`, `'genmodels`, or `'detection`."
  (let* ((mod (if (pair? rest) (car rest) #f))
         (rows (if mod
                   (filter (lambda (e) (eq? (list-ref e 1) mod)) *zoo-catalog*)
                   *zoo-catalog*)))
    (map car rows)))

(define (zoo-search query)
  "Search `*zoo-catalog*` by case-insensitive substring match over alias, repo-id, family, or description."
  (let ((q (%zoo-str-lower (if (symbol? query) (symbol->string query) query))))
    (filter
      (lambda (e)
        (or (%zoo-str-contains? (%zoo-str-lower (list-ref e 0)) q)
            (%zoo-str-contains? (%zoo-str-lower (symbol->string (list-ref e 1))) q)
            (%zoo-str-contains? (%zoo-str-lower (list-ref e 3)) q)
            (%zoo-str-contains? (%zoo-str-lower (symbol->string (list-ref e 4))) q)
            (%zoo-str-contains? (%zoo-str-lower (list-ref e 5)) q)))
      *zoo-catalog*)))

(define (zoo-info name)
  "Return metadata dict for catalog alias `name`, or `#f` if not found."
  (let* ((k (if (symbol? name) (symbol->string name) name))
         (e (assoc k *zoo-catalog*)))
    (if (not e)
        #f
        (let ((d (make-dict)))
          (dict-set! d 'alias       (list-ref e 0))
          (dict-set! d 'modality    (list-ref e 1))
          (dict-set! d 'package     (list-ref e 2))
          (dict-set! d 'repo-id     (list-ref e 3))
          (dict-set! d 'family      (list-ref e 4))
          (dict-set! d 'description (list-ref e 5))
          d))))

(define (zoo-resolve name-or-repo)
  "Resolve a curated zoo alias (e.g. \"dinov2-small\") to its Hugging Face repo ID, or return as-is."
  (let* ((k (if (symbol? name-or-repo) (symbol->string name-or-repo) name-or-repo))
         (e (assoc k *zoo-catalog*)))
    (if e (list-ref e 3) k)))

(define (zoo-load name-or-repo . opts)
  "Unified one-line Model Zoo loader across all modalities.
Resolves `name-or-repo` in `*zoo-catalog*` (or accepts `'modality 'llm/'vision/'vlm/'speech/'genmodels/'detection`),
imports the corresponding package on demand, and invokes its pretrained loader."
  (let* ((k    (if (symbol? name-or-repo) (symbol->string name-or-repo) name-or-repo))
         (ent  (assoc k *zoo-catalog*))
         (cfg  (%nn-parse-opts opts '((modality . #f))))
         (mod  (or (dict-ref cfg 'modality #f)
                   (and ent (list-ref ent 1))
                   'llm))
         (pkg  (cond
                 (ent (list-ref ent 2))
                 ((eq? mod 'llm)       "llm")
                 ((eq? mod 'vision)    "vision")
                 ((eq? mod 'vlm)       "vlm")
                 ((eq? mod 'speech)    "speech")
                 ((eq? mod 'genmodels) "genmodels")
                 ((eq? mod 'detection) "detection")
                 (else (error (format "zoo-load: unknown modality ~a" mod)))))
         (repo (if ent (list-ref ent 3) k)))
    (unless (dict-ref *zoo-loaders* mod #f)
      (import-module pkg))
    (let ((loader (dict-ref *zoo-loaders* mod #f)))
      (unless (procedure? loader)
        (error (format "zoo-load: package '~a' did not register a loader for modality ~a" pkg mod)))
      (loader repo opts))))
