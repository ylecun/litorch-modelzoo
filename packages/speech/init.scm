;; ============================================================================
;; packages/speech/init.scm — Audio & Speech Foundation Models for LiTorch
;; ============================================================================

(define __doc__
  "Pretrained Audio & Speech Foundation Models for LiTorch: Whisper encoder-decoder ASR (with KV-cache), Wav2Vec 2.0 / HuBERT + CTC decoding, and EnCodec / DAC neural audio codecs (SEANet + RVQ).")

(import "nnlib")
(import "modelzoo")

(load "whisper.scm")
(load "wav2vec2.scm")
(load "encodec.scm")
(load "loader.scm")

(zoo-register-loader! 'speech (lambda (repo opts) (apply speech-load repo opts)))
