;; ============================================================================
;; examples/speech_zoo_demo.scm — Audio & Speech Foundation Models Demo
;; ============================================================================
;;
;; Demonstrates all 3 audio & speech families in `packages/speech`:
;;   1. Whisper          (log-Mel encoder-decoder ASR + incremental self/cross KV-cache)
;;   2. Wav2Vec 2.0/HuBERT (raw-waveform 1D CNN + Transformer + CTC greedy decoding)
;;   3. EnCodec / DAC    (SEANet + Residual Vector Quantizer neural codec + training loop)
;;
;; Usage:
;;   ./litorch local/examples/speech/speech_zoo_demo.scm
;;   ./litorch local/examples/speech/speech_zoo_demo.scm --pretrained whisper-tiny

(import "modelzoo")
(import "speech")

(if (and (>= (length *args*) 2) (string=? (car *args*) "--pretrained"))
    (let* ((repo   (cadr *args*))
           (dev    (torch-default-device))
           (bundle (speech-load repo 'device dev 'dtype 'float32))
           (model  (dict-ref bundle 'model)))
      (println "\n--- Loaded pretrained Speech model:" repo "on" dev "---")
      (println (model 'summary)))
    (begin
      (torch-manual-seed! 42)
      (println "=====================================================================")
      (println "  LiTorch Model Zoo — Category 4: Audio & Speech Foundation Models")
      (println "=====================================================================")
      (println "Curated Speech presets:" (zoo-list 'speech))
      (println "(Tip: run with `--pretrained whisper-tiny` for real HF weights)\n")

      ;; Synthetic harmonic speech-like waveform (fundamental + 2nd/3rd harmonics)
      (define t-axis (tensor-linspace 0.0 1.0 256))
      (define wave   (+ (* (sin (* t-axis 25.13)) 0.6)
                        (* (sin (* t-axis 50.26)) 0.25)
                        (* (sin (* t-axis 75.40)) 0.15)))

      ;; ---- 1. Whisper (Encoder-Decoder ASR with Self+Cross KV-Cache) ----
      (println "[1/3] Whisper — Log-Mel Encoder-Decoder ASR with Incremental KV-Cache")
      (let* ((wh   (WhisperModel (zoo-json-parse-string
                                   "{\"model_type\":\"whisper\",\"num_mel_bins\":32,\"d_model\":48,\"encoder_layers\":2,\"decoder_layers\":2,\"encoder_attention_heads\":4,\"decoder_attention_heads\":4,\"encoder_ffn_dim\":96,\"decoder_ffn_dim\":96,\"vocab_size\":64,\"max_source_positions\":64,\"max_target_positions\":32,\"decoder_start_token_id\":1,\"eos_token_id\":2}")))
             (mel  (tensor-randn '(1 32 32)))                ; [B, n_mels, T] -> 16 enc frames
             (enc  (no-grad (wh 'encode mel)))
             (toks (wh 'generate mel 'max-new-tokens 8 'eos-id 999)))
        (println "  " (wh 'summary))
        (println "  Audio encoder hidden states:" (enc 'shape))
        (println "  KV-cached transcribed token IDs:" toks "\n"))

      ;; ---- 2. Wav2Vec 2.0 / HuBERT (Waveform Frontend + Transformer + CTC Decode) ----
      (println "[2/3] Wav2Vec 2.0 / HuBERT — Raw Waveform -> Contextual Features & CTC ASR")
      (let* ((w2v   (Wav2Vec2Model (zoo-json-parse-string
                                     "{\"model_type\":\"wav2vec2\",\"conv_dim\":[16,24,32],\"conv_kernel\":[6,3,3],\"conv_stride\":[4,2,2],\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"intermediate_size\":64,\"num_conv_pos_embeddings\":7,\"num_conv_pos_embedding_groups\":4,\"vocab_size\":29}")))
             (w-in  (wave 'reshape '(1 256)))
             (feats (no-grad (w2v 'forward-features w-in)))
             (lg    (no-grad (w2v w-in)))
             (ctc   (ctc-greedy-decode lg 0)))
        (println "  " (w2v 'summary))
        (println "  Speech embeddings:" (feats 'shape) "| CTC logits:" (lg 'shape))
        (println "  CTC collapsed symbol IDs:" ctc "\n"))

      ;; ---- 3. EnCodec / DAC (SEANet + RVQ Neural Audio Codec Training Demo) ----
      (println "[3/3] EnCodec / DAC — SEANet + RVQ Neural Audio Codec (Straight-Through Training)")
      (let* ((codec (EnCodecModel (zoo-json-parse-string
                                    "{\"model_type\":\"encodec\",\"audio_channels\":1,\"num_filters\":8,\"hidden_size\":16,\"upsampling_ratios\":[2,2],\"num_quantizers\":4,\"codebook_size\":32}")))
             (opt   (optim-adam (codec 'parameters) 0.02))
             (wav64 ((wave 'narrow 0 0 64) 'reshape '(1 1 64))))
        (println "  " (codec 'summary))
        (for (step 1 6)
          (opt 'zero-grad!)
          (let* ((out  (codec wav64))
                 (mse  (nn-mse-loss (dict-ref out 'recon) wav64))
                 (vql  (dict-ref out 'vq-loss))
                 (loss (+ mse (* vql 0.25))))
            (loss 'backward!)
            (opt 'step!)
            (when (or (= step 1) (= step 3) (= step 6))
              (println (format "  Step ~a | Waveform MSE=~a | VQ Commit=~a | Codes=~a"
                               step (mse 'item) (vql 'item) ((dict-ref out 'codes) 'shape))))))
        (let* ((codes (no-grad (codec 'encode wav64)))
               (recon (no-grad (codec 'decode codes))))
          (println "  Discrete codebook indices (quantizer 0):" (((codes 'select 0 0) 'select 0 0) '->list))
          (println "  Decoded waveform shape:" (recon 'shape))))

      (println "\n=== speech_zoo_demo.scm finished ===")))
