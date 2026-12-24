;; Automated test suite for `packages/modelzoo` (Unified Model Zoo Hub, Layers & Catalog)

(import "modelzoo")

(define *p* 0)
(define *f* 0)
(define (chk name cond-val)
  (if cond-val
      (setq *p* (+ *p* 1))
      (begin (setq *f* (+ *f* 1))
             (println "  FAIL:" name))))

(println "=== Running test_modelzoo.scm ===")
(torch-manual-seed! 42)

;; 1. Catalog & search API
(chk "zoo-list has >= 45 curated models" (>= (length (zoo-list)) 45))
(chk "zoo-list filters llm"       (>= (length (zoo-list 'llm)) 15))
(chk "zoo-list filters vision"    (>= (length (zoo-list 'vision)) 10))
(chk "zoo-list filters vlm"       (>= (length (zoo-list 'vlm)) 4))
(chk "zoo-list filters speech"    (>= (length (zoo-list 'speech)) 6))
(chk "zoo-list filters genmodels" (>= (length (zoo-list 'genmodels)) 5))
(chk "zoo-list filters detection" (>= (length (zoo-list 'detection)) 4))

(let ((hits (zoo-search "dino")))
  (chk "zoo-search finds DINOv2/v3 models" (>= (length hits) 4)))
(let ((info (zoo-info "dinov2-small")))
  (chk "zoo-info returns metadata dict" (and (dict? info) (string=? (dict-ref info 'repo-id) "facebook/dinov2-small"))))
(chk "zoo-resolve maps alias to HF repo" (string=? (zoo-resolve "gemma-3-1b") "google/gemma-3-1b-it"))
(chk "zoo-resolve passes unknown repo through" (string=? (zoo-resolve "org/custom") "org/custom"))

;; 2. JSON round-trip
(let* ((d (zoo-json-parse-string "{\"a\":1,\"b\":2.5,\"c\":true,\"d\":[1,2],\"e\":\"hi\"}"))
       (s (zoo-json-encode d))
       (d2 (zoo-json-parse-string s)))
  (chk "json encode/decode round-trip int"  (= (dict-ref d2 "a") 1))
  (chk "json encode/decode round-trip str"  (string=? (dict-ref d2 "e") "hi"))
  (chk "json encode/decode round-trip bool" (eq? (dict-ref d2 "c") #t)))

;; 3. Precision-safe lazy layers & ConvTranspose1d / Conv3d
(let* ((gn  (ZooRMSNorm 8 'add-unit-offset? #t))
       (x   (tensor-ones '(2 4 8)))
       (y   (gn x)))
  (chk "ZooRMSNorm add-unit-offset? init=0 yields ~1.0 output"
       (< (((tensor-abs (- y 1.0)) 'max) 'item) 1e-4)))

(let* ((ct1 (ZooConvTranspose1d 4 6 4 2 1))
       (x   (tensor-randn '(2 4 10)))
       (y   (ct1 x)))
  (chk "ZooConvTranspose1d upsamples 2x" (equal? (y 'shape) '(2 6 20)))
  ((y 'sum) 'backward!)
  (chk "ZooConvTranspose1d autograd gradient exists"
       (and ((field ct1 'weight) 'grad) (> (((tensor-abs ((field ct1 'weight) 'grad)) 'sum) 'item) 0.0))))

(let* ((c3 (ZooConv3d 3 8 '(2 4 4) '(2 4 4) 0))
       (v  (tensor-randn '(1 3 4 16 16)))
       (y  (c3 v)))
  (chk "ZooConv3d tubelet shape" (equal? (y 'shape) '(1 8 2 4 4))))

;; 4. 1D, 2D & 3D RoPE + Sinusoidal Timestep Embeddings
(let* ((r2 (zoo-make-rope-2d 4 4 16))
       (r3 (zoo-make-rope-3d 2 3 3 24))
       (te (SinusoidalTimestepEmbed 32 'freq-dim 16))
       (t  (tensor '(0.1 0.5 0.9) 'dtype 'float32)))
  (chk "2D RoPE cos shape" (equal? ((car r2) 'shape) '(1 1 16 16)))
  (chk "3D RoPE sin shape" (equal? ((cdr r3) 'shape) '(1 1 18 24)))
  (chk "SinusoidalTimestepEmbed shape" (equal? ((te t) 'shape) '(3 32))))

;; 5. Sharded safetensors save & weight-map reload
(define tmp-dir "/tmp/litorch_test_modelzoo_hub")
(shell-exec (format "rm -rf '~a'" tmp-dir))
(let ((sd (make-dict))
      (cfg (make-dict)))
  (dict-set! cfg "model_type" "test")
  (dict-set! sd "w1" (tensor-randn '(4 4)))
  (dict-set! sd "w2" (tensor-randn '(4)))
  (dict-set! sd "w3" (tensor-randn '(2 3)))
  (zoo-save-sharded-safetensors tmp-dir cfg sd 'num-shards 2)
  (let* ((wm (zoo-build-weight-map tmp-dir))
         (t1 (zoo-read-weight (car wm) "w1" 'cpu 'float32)))
    (chk "sharded save produces 2 shards" (= (cdr wm) 2))
    (chk "sharded reload exact" (< (((tensor-abs (- t1 (dict-ref sd "w1"))) 'max) 'item) 1e-6))))
(shell-exec (format "rm -rf '~a'" tmp-dir))

(println (format "test_modelzoo.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_modelzoo.scm failed"))
