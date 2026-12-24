;; ============================================================================
;; packages/genmodels/loader.scm — Hugging Face Diffusers Checkpoint Loader
;; ============================================================================

(define (gen-load-local dir . opts)
  "Load a generative image/video model (`autoencoder_kl`, `dit`, `sd3`, `flux`, `video_dit`) from local HF dir `dir`."
  (%zoo-ensure-native!)
  (let* ((ocfg     (%nn-parse-opts opts `((device . ,(torch-default-device))
                                          (dtype . float32) (verbose? . #t))))
         (dev      (dict-ref ocfg 'device (torch-default-device)))
         (dt       (dict-ref ocfg 'dtype 'float32))
         (verbose? (dict-ref ocfg 'verbose? #t))
         (cfg      (zoo-json-parse-file (string-append dir "/config.json")))
         (mtype    (or (dict-ref cfg "model_type" #f)
                       (dict-ref cfg "_class_name" "dit")))
         (model
           (cond
             ((or (string=? mtype "autoencoder_kl") (string=? mtype "AutoencoderKL"))
              (AutoencoderKL cfg 'device dev 'dtype dt))
             ((or (string=? mtype "dit") (string=? mtype "DiTTransformer2DModel"))
              (DiTModel cfg 'device dev 'dtype dt))
             ((or (string=? mtype "flux") (string=? mtype "sd3")
                  (string=? mtype "FluxTransformer2DModel") (string=? mtype "SD3Transformer2DModel"))
              (MMDiTModel cfg 'device dev 'dtype dt))
             ((or (string=? mtype "video_dit") (string=? mtype "CogVideoXTransformer3DModel"))
              (VideoDiTModel cfg 'device dev 'dtype dt))
             (else
              (error (format "gen-load-local: unsupported model_type '~a'" mtype)))))
         (res (make-dict)))
    (model 'eval!)
    (when verbose? (println (format "[genmodels] Ready: ~a" (model 'summary))))
    (dict-set! res 'model model)
    (dict-set! res 'config cfg)
    res))

(define (gen-load repo-or-alias . opts)
  "Download (or reuse cached) Hugging Face generative model and load into LiTorch."
  (let* ((repo (zoo-resolve repo-or-alias))
         (dir  (zoo-download-hf-dir repo 'weight-prefix "diffusion_pytorch_model" 'tokenizer? #f)))
    (apply gen-load-local dir opts)))
