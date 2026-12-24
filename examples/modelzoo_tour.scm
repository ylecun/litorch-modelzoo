;; ============================================================================
;; examples/modelzoo_tour.scm — Interactive Tour of All 6 Model Zoo Modalities
;; ============================================================================
;;
;; Run from LiTorch root:
;;   ./litorch examples/modelzoo_tour.scm

(import "modelzoo")
(import "llm")
(import "vision")
(import "vlm")
(import "speech")
(import "genmodels")
(import "detection")

(torch-manual-seed! 42)
(println "=== LiTorch Model Zoo: 6-Modality Tour ===")
(println (format "Curated catalog models: ~a total" (length (zoo-list))))
(println (format "  llm: ~a | vision: ~a | vlm: ~a | speech: ~a | genmodels: ~a | detection: ~a"
                 (length (zoo-list 'llm))
                 (length (zoo-list 'vision))
                 (length (zoo-list 'vlm))
                 (length (zoo-list 'speech))
                 (length (zoo-list 'genmodels))
                 (length (zoo-list 'detection))))

;; 1. LLM / MoE / Mamba
(let* ((moe-cfg (zoo-json-parse-string
                  "{\"model_type\":\"qwen3_moe\",\"vocab_size\":64,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"intermediate_size\":64,\"moe_intermediate_size\":48,\"num_experts\":4,\"num_experts_per_tok\":2,\"n_shared_experts\":1}"))
       (moe     (CausalLM moe-cfg))
       (mamba   (MambaLM (zoo-json-parse-string
                           "{\"model_type\":\"mamba\",\"vocab_size\":64,\"hidden_size\":32,\"num_hidden_layers\":2,\"state_size\":8,\"conv_kernel\":4,\"expand\":2}"))))
  (println "\n[1/6 LLM/MoE/SSM]")
  (println " " (moe 'summary))
  (println "  MoE logits:" ((no-grad (moe (tensor '((1 2 3 4)) 'dtype 'int64))) 'shape)
           "aux-loss:" ((moe 'aux-loss) 'item))
  (println " " (mamba 'summary))
  (println "  Mamba generated:" (mamba 'generate '(1 2 3) 'max-new-tokens 4 'temperature 0.0)))

;; 2. Vision Foundation Models (DINOv3 + V-JEPA 2)
(let* ((dino3 (DINOv3Model (zoo-json-parse-string
                             "{\"model_type\":\"dinov3_vit\",\"image_size\":32,\"patch_size\":8,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_register_tokens\":2}")))
       (vjepa (VJEPA2Model (zoo-json-parse-string
                             "{\"model_type\":\"vjepa2\",\"patch_size\":8,\"tubelet_size\":2,\"hidden_size\":48,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"pred_hidden_size\":24,\"pred_num_hidden_layers\":1,\"pred_num_attention_heads\":2}"))))
  (println "\n[2/6 Vision Foundation Models]")
  (println " " (dino3 'summary))
  (println "  DINOv3 CLS:" ((no-grad (dino3 (tensor-randn '(1 3 32 32)))) 'shape))
  (println " " (vjepa 'summary))
  (println "  V-JEPA 2 tokens:" ((no-grad (vjepa (tensor-randn '(1 3 4 16 16)))) 'shape)))

;; 3. Multimodal VLM (Qwen2.5-VL)
(let* ((vlm-cfg (zoo-json-parse-string
                  "{\"model_type\":\"qwen2_5_vl\",\"vision_config\":{\"patch_size\":8,\"spatial_merge_size\":2,\"hidden_size\":32,\"depth\":1,\"num_heads\":4,\"intermediate_size\":64},\"text_config\":{\"model_type\":\"qwen2\",\"vocab_size\":64,\"hidden_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"intermediate_size\":64}}"))
       (qvl     (Qwen2VLModel vlm-cfg)))
  (println "\n[3/6 Multimodal VLM]")
  (println " " (qvl 'summary))
  (println "  Qwen2.5-VL generated:" (qvl 'generate (tensor-randn '(1 3 32 32)) '(1 2 3) 'max-new-tokens 4)))

;; 4. Speech & Audio (Whisper + EnCodec)
(let* ((wh (WhisperModel (zoo-json-parse-string
                           "{\"model_type\":\"whisper\",\"num_mel_bins\":16,\"d_model\":32,\"encoder_layers\":1,\"decoder_layers\":1,\"encoder_attention_heads\":4,\"decoder_attention_heads\":4,\"encoder_ffn_dim\":64,\"decoder_ffn_dim\":64,\"vocab_size\":64,\"max_source_positions\":32,\"max_target_positions\":32,\"decoder_start_token_id\":1,\"eos_token_id\":2}")))
       (ec (EnCodecModel (zoo-json-parse-string
                           "{\"model_type\":\"encodec\",\"audio_channels\":1,\"num_filters\":8,\"hidden_size\":16,\"upsampling_ratios\":[2,2],\"num_quantizers\":2,\"codebook_size\":16}"))))
  (println "\n[4/6 Audio & Speech]")
  (println " " (wh 'summary))
  (println "  Whisper tokens:" (wh 'generate (tensor-randn '(1 16 16)) 'max-new-tokens 4))
  (println " " (ec 'summary))
  (println "  EnCodec codes:" ((no-grad (ec 'encode (tensor-randn '(1 1 64)))) 'shape)))

;; 5. Generative Image & Video (FLUX MMDiT + VideoDiT)
(let* ((flux (FLUXModel (zoo-json-parse-string
                          "{\"model_type\":\"flux\",\"in_channels\":4,\"patch_size\":2,\"hidden_size\":32,\"num_attention_heads\":4,\"num_layers\":1,\"num_single_layers\":1,\"joint_attention_dim\":16,\"pooled_projection_dim\":16}")))
       (vdit (VideoDiTModel (zoo-json-parse-string
                              "{\"model_type\":\"video_dit\",\"in_channels\":4,\"patch_size_t\":2,\"patch_size\":2,\"hidden_size\":48,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"text_embed_dim\":16}"))))
  (println "\n[5/6 Generative Image & Video]")
  (println " " (flux 'summary))
  (println "  FLUX flow sample:" ((flux 'sample-rectified-flow (tensor-randn '(1 4 8 8)) (tensor-randn '(1 4 16)) (tensor-randn '(1 16)) 'steps 3) 'shape))
  (println " " (vdit 'summary))
  (println "  VideoDiT sample:" ((vdit 'sample-video (tensor-randn '(1 4 4 8 8)) 'steps 2) 'shape)))

;; 6. Object Detection & Segmentation (YOLOv8 + Mask2Former)
(let* ((yolo (YOLOModel (zoo-json-parse-string "{\"model_type\":\"yolov8\",\"num_classes\":10,\"width_mult\":0.25,\"depth_mult\":0.34,\"reg_max\":8}")))
       (m2f  (Mask2FormerModel (zoo-json-parse-string "{\"model_type\":\"mask2former\",\"hidden_dim\":32,\"num_queries\":8,\"num_labels\":10,\"num_attention_heads\":4,\"decoder_layers\":2}"))))
  (println "\n[6/6 Object Detection & Segmentation]")
  (println " " (yolo 'summary))
  (println "  YOLO boxes:" ((dict-ref (no-grad (yolo (tensor-randn '(1 3 64 64)))) 'boxes) 'shape))
  (println " " (m2f 'summary))
  (println "  Mask2Former masks:" ((dict-ref (no-grad (m2f (tensor-randn '(1 3 64 64)))) 'mask-logits) 'shape)))

(println "\n=== Tour complete! ===")
