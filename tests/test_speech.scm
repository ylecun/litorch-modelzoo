;; Automated test suite for `packages/speech` (Whisper, Wav2Vec 2.0 / HuBERT, EnCodec / DAC)

(import "speech")

(define *p* 0)
(define *f* 0)
(define (chk name cond-val)
  (if cond-val
      (setq *p* (+ *p* 1))
      (begin (setq *f* (+ *f* 1))
             (println "  FAIL:" name))))

(println "=== Running test_speech.scm ===")
(torch-manual-seed! 42)
(define tmp-dir "/tmp/litorch_test_speech_ckpt")
(shell-exec (format "rm -rf '~a'" tmp-dir))
(mkdir-p tmp-dir)

;; 1. Whisper Encoder-Decoder + Incremental Self & Cross KV-cache Exactness + HF Save/Reload
(define wh-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"whisper\",\"num_mel_bins\":16,\"d_model\":32,\"encoder_layers\":2,\"decoder_layers\":2,\"encoder_attention_heads\":4,\"decoder_attention_heads\":4,\"encoder_ffn_dim\":64,\"decoder_ffn_dim\":64,\"vocab_size\":64,\"max_source_positions\":32,\"max_target_positions\":32,\"decoder_start_token_id\":1,\"eos_token_id\":2}"))
(define wh  (WhisperModel wh-cfg))
(define mel (tensor-randn '(1 16 16)))                      ; stride-2 conv -> 8 enc frames
(define dids (tensor '((1 10 20 30 40)) 'dtype 'int64))
(define full-lg (no-grad (wh mel dids)))
(chk "Whisper full forward logits shape [1, 5, 64]" (equal? (full-lg 'shape) '(1 5 64)))

;; Verify incremental decoder KV-cache matches full forward
(define enc-o (no-grad (wh 'encode mel)))
(define w-cache ((field wh 'decoder) 'make-cache))
(no-grad (wh 'decode-logits (dids 'narrow 1 0 3) enc-o w-cache 0))
(no-grad (wh 'decode-logits (dids 'narrow 1 3 1) enc-o w-cache 3))
(define w-s4 (no-grad (wh 'decode-logits (dids 'narrow 1 4 1) enc-o w-cache 4)))
(chk "Whisper incremental self+cross KV-cache matches full forward (< 1e-4)"
     (< (((tensor-abs (- w-s4 (full-lg 'narrow 1 4 1))) 'max) 'item) 1e-4))

;; Whisper save/reload round-trip + generate
(define wh-dir (string-append tmp-dir "/whisper"))
(whisper-save-checkpoint wh wh-dir 'num-shards 2)
(define wh2 (dict-ref (speech-load-local wh-dir 'device 'cpu 'dtype 'float32 'verbose? #f) 'model))
(chk "Whisper sharded HF reload bit-exact (< 1e-5)"
     (< (((tensor-abs (- (no-grad (wh2 mel dids)) full-lg)) 'max) 'item) 1e-5))
(define wh-gen (wh2 'generate mel 'max-new-tokens 5 'eos-id 999))
(chk "Whisper generate produces prompt + 5 tokens" (= (length wh-gen) 6))

;; 2. Wav2Vec 2.0 / HuBERT raw waveform -> CTC logits + CTC greedy decode
(define w2v-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"wav2vec2\",\"conv_dim\":[16,16,16],\"conv_kernel\":[6,3,3],\"conv_stride\":[4,2,2],\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"intermediate_size\":64,\"num_conv_pos_embeddings\":7,\"num_conv_pos_embedding_groups\":4,\"vocab_size\":28}"))
(define w2v (Wav2Vec2Model w2v-cfg))
(define wav (tensor-randn '(1 256)))
(define w2v-lg (w2v wav))
(chk "Wav2Vec2 CTC logits 3D shape [1, T', 28]"
     (and (= (w2v-lg 'ndim) 3) (= (w2v-lg 'size 0) 1) (= (w2v-lg 'size 2) 28) (> (w2v-lg 'size 1) 4)))
;; Test CTC greedy collapse directly on known logits
(let* ((test-lg (tensor '((0.0 9.0 0.0 0.0)
                          (0.0 9.0 0.0 0.0)
                          (9.0 0.0 0.0 0.0)
                          (0.0 9.0 0.0 0.0)
                          (0.0 0.0 9.0 0.0)
                          (0.0 0.0 9.0 0.0)) 'dtype 'float32)))
  (chk "ctc-greedy-decode collapses repeats & removes blanks"
       (equal? (ctc-greedy-decode test-lg 0) '(1 1 2))))

;; 3. EnCodec / DAC (SEANet + RVQ + ConvTranspose1d + Straight-Through Autograd)
(define ec-cfg
  (zoo-json-parse-string
    "{\"model_type\":\"encodec\",\"audio_channels\":1,\"num_filters\":8,\"hidden_size\":16,\"upsampling_ratios\":[2,2],\"num_quantizers\":3,\"codebook_size\":32}"))
(define codec (EnCodecModel ec-cfg))
(define wav1  (tensor-randn '(1 1 64)))
(define ec-out (codec wav1))
(chk "EnCodec RVQ codes shape [1, 3, 16]" (equal? ((dict-ref ec-out 'codes) 'shape) '(1 3 16)))
(chk "EnCodec reconstructed waveform shape [1, 1, 64]" (equal? ((dict-ref ec-out 'recon) 'shape) '(1 1 64)))
(let* ((rec-loss (+ (nn-mse-loss (dict-ref ec-out 'recon) wav1) (dict-ref ec-out 'vq-loss))))
  (rec-loss 'backward!)
  (chk "EnCodec straight-through estimator flows gradients to encoder"
       (let ((w (field (field codec 'enc-in) 'weight)))
         (and (w 'grad) (> (((tensor-abs (w 'grad)) 'sum) 'item) 0.0)))))
(let* ((codes (no-grad (codec 'encode wav1)))
       (dec   (no-grad (codec 'decode codes))))
  (chk "EnCodec separate encode -> decode matches [1, 1, 64]" (equal? (dec 'shape) '(1 1 64))))

(shell-exec (format "rm -rf '~a'" tmp-dir))
(println (format "test_speech.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_speech.scm failed"))
