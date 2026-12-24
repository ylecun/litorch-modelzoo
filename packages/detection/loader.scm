;; ============================================================================
;; packages/detection/loader.scm — Detection & Segmentation Checkpoint Loader
;; ============================================================================

(define (det-load-local dir . opts)
  "Load a detection/segmentation model (`detr`, `yolo`, `yolov8`, `yolo11`, `mask2former`) from local HF dir `dir`."
  (%zoo-ensure-native!)
  (let* ((ocfg     (%nn-parse-opts opts `((device . ,(torch-default-device))
                                          (dtype . float32) (verbose? . #t))))
         (dev      (dict-ref ocfg 'device (torch-default-device)))
         (dt       (dict-ref ocfg 'dtype 'float32))
         (verbose? (dict-ref ocfg 'verbose? #t))
         (cfg      (zoo-json-parse-file (string-append dir "/config.json")))
         (mtype    (dict-ref cfg "model_type" "detr"))
         (model
           (cond
             ((or (string=? mtype "detr") (string=? mtype "rt_detr"))
              (DETRModel cfg 'device dev 'dtype dt))
             ((or (string=? mtype "yolo") (string=? mtype "yolov8") (string=? mtype "yolo11"))
              (YOLOModel cfg 'device dev 'dtype dt))
             ((string=? mtype "mask2former")
              (Mask2FormerModel cfg 'device dev 'dtype dt))
             (else
              (error (format "det-load-local: unsupported model_type '~a'" mtype)))))
         (res (make-dict)))
    (model 'eval!)
    (when verbose? (println (format "[detection] Ready: ~a" (model 'summary))))
    (dict-set! res 'model model)
    (dict-set! res 'config cfg)
    res))

(define (det-load repo-or-alias . opts)
  "Download (or reuse cached) Hugging Face detection/segmentation model and load into LiTorch."
  (let* ((repo (zoo-resolve repo-or-alias))
         (dir  (zoo-download-hf-dir repo 'tokenizer? #f)))
    (apply det-load-local dir opts)))
