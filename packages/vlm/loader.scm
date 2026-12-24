;; ============================================================================
;; packages/vlm/loader.scm — Hugging Face VLM Loader & Auto-Dispatcher
;; ============================================================================

(define (vlm-load-local dir . opts)
  "Load a Vision-Language Model (`llava`, `qwen2_vl`, `qwen2_5_vl`, `paligemma`, `internvl_chat`)
from local Hugging Face directory `dir`."
  (%zoo-ensure-native!)
  (let* ((ocfg     (%nn-parse-opts opts `((device . ,(torch-default-device))
                                          (dtype . bfloat16) (verbose? . #t))))
         (dev      (dict-ref ocfg 'device (torch-default-device)))
         (dt       (dict-ref ocfg 'dtype 'bfloat16))
         (verbose? (dict-ref ocfg 'verbose? #t))
         (cfg      (zoo-json-parse-file (string-append dir "/config.json")))
         (mtype    (dict-ref cfg "model_type" "llava"))
         (tok-path (string-append dir "/tokenizer.json"))
         (tok      (if (file-exists? tok-path) (BPETokenizer tok-path) #f))
         (model
           (cond
             ((or (string=? mtype "llava") (string=? mtype "llava_next"))
              (LLaVAModel cfg 'device dev 'dtype dt))
             ((or (string=? mtype "qwen2_vl") (string=? mtype "qwen2_5_vl"))
              (Qwen2VLModel cfg 'device dev 'dtype dt))
             ((or (string=? mtype "paligemma") (string=? mtype "gemma3"))
              (PaliGemmaModel cfg 'device dev 'dtype dt))
             ((or (string=? mtype "internvl_chat") (string=? mtype "internvl"))
              (InternVLModel cfg 'device dev 'dtype dt))
             ((string=? mtype "muse_glimmer")
              (MuseGlimmerModel cfg 'device dev 'dtype dt))
             (else
              (error (format "vlm-load-local: unsupported VLM model_type '~a'" mtype)))))
         (res (make-dict)))
    (model 'eval!)
    (when verbose? (println (format "[vlm] Ready: ~a" (model 'summary))))
    (dict-set! res 'model model)
    (dict-set! res 'tokenizer tok)
    (dict-set! res 'config cfg)
    res))

(define (vlm-load repo-or-alias . opts)
  "Download (or reuse cached) Hugging Face VLM checkpoint and load natively into LiTorch."
  (let* ((repo (zoo-resolve repo-or-alias))
         (dir  (zoo-download-hf-dir repo 'tokenizer? #t)))
    (apply vlm-load-local dir opts)))
