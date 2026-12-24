;; ============================================================================
;; packages/modelzoo/hub.scm — Shared Hugging Face Sharded Checkpoint I/O
;; ============================================================================
;;
;; Unified checkpoint utilities for all `litorch-modelzoo` packages:
;;   - `zoo-dict-has?`                : safe dict membership test for string keys
;;   - `zoo-dirname`                  : directory portion of a path
;;   - `zoo-build-weight-map`         : index single or multi-shard `.safetensors`
;;   - `zoo-read-weight`              : load & cast one tensor from weight map
;;   - `zoo-read-weight-opt`          : optional variant returning `#f` if absent
;;   - `zoo-load-linear!` / `zoo-load-norm!` / `zoo-load-conv!` / `zoo-load-emb!`
;;   - `zoo-download-hf-dir`          : download config + tokenizer + all safetensors shards
;;   - `zoo-save-sharded-safetensors` : save dict + config.json as 1 or N shards

(define (zoo-dict-has? d key)
  "Return `#t` if dict `d` contains key `key`."
  (not (eq? (dict-ref d key '__zoo_missing__) '__zoo_missing__)))

(define (zoo-dirname path)
  (let ((n (string-length path)))
    (let lp ((i (- n 1)))
      (cond ((< i 0) ".")
            ((eq? (string-ref path i) #\/) (if (= i 0) "/" (substring path 0 i)))
            (else (lp (- i 1)))))))

(define (zoo-build-weight-map dir . opts)
  "Return `(cons weight-map-dict shard-count)` for local HF checkpoint directory `dir`.
Checks `model.safetensors.index.json`, `diffusion_pytorch_model.safetensors.index.json`,
`model.safetensors`, and `diffusion_pytorch_model.safetensors`."
  (let* ((cfg      (%nn-parse-opts opts '((prefix . #f))))
         (pref     (dict-ref cfg 'prefix #f))
         (idx-cands (if pref
                        (list (string-append dir "/" pref ".safetensors.index.json"))
                        (list (string-append dir "/model.safetensors.index.json")
                              (string-append dir "/diffusion_pytorch_model.safetensors.index.json"))))
         (one-cands (if pref
                        (list (string-append dir "/" pref ".safetensors"))
                        (list (string-append dir "/model.safetensors")
                              (string-append dir "/diffusion_pytorch_model.safetensors"))))
         (hit-idx  (let lp ((xs idx-cands))
                     (cond ((null? xs) #f)
                           ((file-exists? (car xs)) (car xs))
                           (else (lp (cdr xs))))))
         (hit-one  (let lp ((xs one-cands))
                     (cond ((null? xs) #f)
                           ((file-exists? (car xs)) (car xs))
                           (else (lp (cdr xs)))))))
    (cond
      (hit-idx
       (let* ((idx-json (zoo-json-parse-file hit-idx))
              (wmap-raw (dict-ref idx-json "weight_map" #f))
              (wmap     (make-dict))
              (shards   '()))
         (unless (dict? wmap-raw)
           (error (format "zoo-build-weight-map: invalid index JSON ~a" hit-idx)))
         (for-each
           (lambda (k)
             (let ((sh (dict-ref wmap-raw k)))
               (dict-set! wmap k (string-append dir "/" sh))
               (unless (member sh shards) (set! shards (cons sh shards)))))
           (dict-keys wmap-raw))
         (cons wmap (length shards))))
      (hit-one
       (let ((wmap (make-dict)))
         (for-each (lambda (k) (dict-set! wmap k hit-one))
                   (safetensors-keys hit-one))
         (cons wmap 1)))
      (else
       (error (format "zoo-build-weight-map: no .safetensors checkpoint found in ~a" dir))))))

(define (%zoo-dequant-fp8 t scale-inv)
  ;; Dequantize FP8 weight tensor `t` using per-tensor scalar OR 2D blockwise `scale-inv`.
  (let* ((t32 (if (eq? (t 'dtype) 'float32) t (t 'to 'float32)))
         (s32 (if (eq? (scale-inv 'dtype) 'float32) scale-inv (scale-inv 'to 'float32))))
    (cond
      ((<= (s32 'numel) 1)
       (* t32 (s32 'item)))
      ((and (= (t32 'ndim) 2) (= (s32 'ndim) 2))
       ;; Blockwise FP8 (e.g. DeepSeek-V3 128x128 blocks): expand [R, C] -> [M, N]
       (let* ((M   (t32 'size 0))
              (N   (t32 'size 1))
              (R   (s32 'size 0))
              (C   (s32 'size 1))
              (bh  (quotient (+ M R -1) R))
              (bw  (quotient (+ N C -1) C))
              (s4  ((((s32 'reshape (list R 1 C 1)) 'expand (list R bh C bw)) 'contiguous)
                    'reshape (list (* R bh) (* C bw))))
              (s2  ((s4 'narrow 0 0 M) 'narrow 1 0 N)))
         (* t32 s2)))
      (else
       (* t32 s32)))))

(define (zoo-read-weight wmap key dev dtype)
  "Read tensor `key` from weight map `wmap`, automatically applying FP8 `<key>_scale_inv`
dequantization if present (per-tensor or 2D blockwise), and move/cast to `(dtype, dev)`."
  (let ((shard (dict-ref wmap key #f)))
    (unless shard
      (error (format "modelzoo: missing weight key '~a' in checkpoint" key)))
    (let* ((t0      (safetensors-load-tensor shard key))
           (inv-key (string-append key "_scale_inv"))
           (inv-sh  (dict-ref wmap inv-key #f))
           (t       (if inv-sh
                        (%zoo-dequant-fp8 t0 (safetensors-load-tensor inv-sh inv-key))
                        t0)))
      (if (and (eq? (t 'dtype) dtype) (eq? (t 'device) dev))
          t
          (t 'to dtype dev)))))

(define (zoo-read-weight-opt wmap key dev dtype)
  "Read tensor `key` from `wmap` if present, otherwise return `#f`."
  (if (zoo-dict-has? wmap key)
      (zoo-read-weight wmap key dev dtype)
      #f))

(define (zoo-load-linear! lin wmap prefix dev dtype)
  (lin 'set-weight! (zoo-read-weight wmap (string-append prefix ".weight") dev dtype))
  (let ((b (zoo-read-weight-opt wmap (string-append prefix ".bias") dev dtype)))
    (when b (lin 'set-bias! b)))
  lin)

(define (zoo-load-norm! nrm wmap prefix dev dtype)
  (nrm 'set-weight! (zoo-read-weight wmap (string-append prefix ".weight") dev dtype))
  (let ((b (zoo-read-weight-opt wmap (string-append prefix ".bias") dev dtype)))
    (when b (nrm 'set-bias! b)))
  nrm)

(define (zoo-load-conv! conv wmap prefix dev dtype)
  (conv 'set-weight! (zoo-read-weight wmap (string-append prefix ".weight") dev dtype))
  (let ((b (zoo-read-weight-opt wmap (string-append prefix ".bias") dev dtype)))
    (when b (conv 'set-bias! b)))
  conv)

(define (zoo-load-emb! emb wmap key dev dtype)
  (emb 'set-weight! (zoo-read-weight wmap key dev dtype))
  emb)

(define (zoo-download-hf-dir repo-id . opts)
  "Download (or reuse cached) Hugging Face repo `repo-id` (config.json + optional tokenizer.json +
single or sharded .safetensors). Returns the local directory path."
  (%zoo-ensure-native!)
  (let* ((cfg      (%nn-parse-opts opts '((subfolder . #f) (weight-prefix . "model") (tokenizer? . #t))))
         (sub      (dict-ref cfg 'subfolder #f))
         (wpfx     (dict-ref cfg 'weight-prefix "model"))
         (want-tok (dict-ref cfg 'tokenizer? #t))
         (rel      (lambda (fname) (if sub (string-append sub "/" fname) fname))))
    (if (file-exists? (string-append repo-id "/config.json"))
        repo-id
        (let* ((cfg-file (hf-download repo-id (rel "config.json")))
               (dir      (zoo-dirname cfg-file))
               (one-name (string-append wpfx ".safetensors"))
               (idx-name (string-append wpfx ".safetensors.index.json")))
          (when want-tok
            (try (hf-download repo-id "tokenizer.json") (catch _ #f)))
          (unless (file-exists? (string-append dir "/" one-name))
            (let ((idx-file (try (hf-download repo-id (rel idx-name)) (catch _ #f))))
              (if idx-file
                  (let* ((idx-json (zoo-json-parse-file idx-file))
                         (wmap     (dict-ref idx-json "weight_map" (make-dict)))
                         (shards   '()))
                    (for-each (lambda (k)
                                (let ((sh (dict-ref wmap k)))
                                  (unless (member sh shards) (set! shards (cons sh shards)))))
                              (dict-keys wmap))
                    (for-each (lambda (sh) (hf-download repo-id (rel sh))) (reverse shards)))
                  (hf-download repo-id (rel one-name)))))
          dir))))

(define (zoo-save-sharded-safetensors dir cfg-dict state-dict . opts)
  "Save `cfg-dict` (`config.json`) and `state-dict` (string -> tensor) into `dir` as 1 or `num-shards`
Hugging Face `.safetensors` files (plus `model.safetensors.index.json` when sharded)."
  (%zoo-ensure-native!)
  (let* ((ocfg   (%nn-parse-opts opts '((num-shards . 1) (weight-prefix . "model"))))
         (nsh    (max 1 (dict-ref ocfg 'num-shards 1)))
         (wpfx   (dict-ref ocfg 'weight-prefix "model")))
    (mkdir-p dir)
    (when cfg-dict
      (write-file (string-append dir "/config.json")
                  (string-append (zoo-json-encode cfg-dict) "\n")))
    (if (= nsh 1)
        (zoo-safetensors-save (string-append dir "/" wpfx ".safetensors") state-dict)
        (let* ((all-keys (dict-keys state-dict))
               (nk       (length all-keys))
               (per      (max 1 (quotient (+ nk nsh -1) nsh)))
               (wmap     (make-dict)))
          (let slp ((s 0) (ks all-keys))
            (when (and (< s nsh) (pair? ks))
              (let ((sh-name (format "~a-~a-of-~a.safetensors" wpfx (+ s 1) nsh))
                    (sh-dict (make-dict)))
                (let klp ((c 0) (cur ks))
                  (if (or (null? cur) (and (< (+ s 1) nsh) (>= c per)))
                      (begin
                        (zoo-safetensors-save (string-append dir "/" sh-name) sh-dict)
                        (slp (+ s 1) cur))
                      (begin
                        (dict-set! sh-dict (car cur) (dict-ref state-dict (car cur)))
                        (dict-set! wmap (car cur) sh-name)
                        (klp (+ c 1) (cdr cur))))))))
          (let ((idx (make-dict)))
            (dict-set! idx "weight_map" wmap)
            (write-file (string-append dir "/" wpfx ".safetensors.index.json")
                        (string-append (zoo-json-encode idx) "\n")))))
    dir))
