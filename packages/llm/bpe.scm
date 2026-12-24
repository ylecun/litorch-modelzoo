;; ============================================================================
;; packages/llm/bpe.scm — Backwards-Compatible Bridge to `modelzoo` Native BPE
;;                        & Extended Chat Templates (ChatML/Llama3/Mistral/Gemma/Phi)
;; ============================================================================

(define (%llm-ensure-native!) (%zoo-ensure-native!))
(define llm-json-parse-file   zoo-json-parse-file)
(define llm-json-parse-string zoo-json-parse-string)
(define llm-safetensors-save  zoo-safetensors-save)

(define (llm-format-chat messages . opts)
  "Format a list of `(role . content)` pairs into a chat prompt string.
Options:
  `'template 'chatml` — `'chatml` (Qwen/SmolLM/DeepSeek), `'llama3`, `'mistral`, `'gemma`, or `'phi`
  `'add-generation-prompt? #t`
  `'thinking? #t` (for Qwen3 ChatML, `#f` inserts empty `<think>\\n\\n</think>\\n\\n`)"
  (let* ((cfg    (%nn-parse-opts opts '((template . chatml)
                                        (add-generation-prompt? . #t)
                                        (thinking? . #t))))
         (tmpl   (dict-ref cfg 'template 'chatml))
         (gen?   (dict-ref cfg 'add-generation-prompt? #t))
         (think? (dict-ref cfg 'thinking? #t)))
    (cond
      ((eq? tmpl 'llama3)
       (let ((parts (list "<|begin_of_text|>")))
         (for-each
           (lambda (m)
             (let ((r (if (symbol? (car m)) (symbol->string (car m)) (car m)))
                   (c (cdr m)))
               (set! parts (cons (format "<|start_header_id|>~a<|end_header_id|>\n\n~a<|eot_id|>" r c) parts))))
           messages)
         (when gen?
           (set! parts (cons "<|start_header_id|>assistant<|end_header_id|>\n\n" parts)))
         (string-join (reverse parts) "")))

      ((eq? tmpl 'mistral)
       (let ((sys-txt "")
             (parts   (list "<s>")))
         (for-each
           (lambda (m)
             (let ((r (if (symbol? (car m)) (symbol->string (car m)) (car m)))
                   (c (cdr m)))
               (cond
                 ((string=? r "system")
                  (set! sys-txt (string-append c "\n\n")))
                 ((string=? r "user")
                  (set! parts (cons (format "[INST] ~a~a [/INST]" sys-txt c) parts))
                  (set! sys-txt ""))
                 ((string=? r "assistant")
                  (set! parts (cons (format " ~a</s>" c) parts))))))
           messages)
         (string-join (reverse parts) "")))

      ((eq? tmpl 'gemma)
       (let ((parts (list "<bos>")))
         (for-each
           (lambda (m)
             (let* ((r-raw (if (symbol? (car m)) (symbol->string (car m)) (car m)))
                    (r     (if (string=? r-raw "assistant") "model" r-raw))
                    (c     (cdr m)))
               (set! parts (cons (format "<start_of_turn>~a\n~a<end_of_turn>\n" r c) parts))))
           messages)
         (when gen?
           (set! parts (cons "<start_of_turn>model\n" parts)))
         (string-join (reverse parts) "")))

      ((eq? tmpl 'phi)
       (let ((parts '()))
         (for-each
           (lambda (m)
             (let ((r (if (symbol? (car m)) (symbol->string (car m)) (car m)))
                   (c (cdr m)))
               (set! parts (cons (format "<|~a|>\n~a<|end|>\n" r c) parts))))
           messages)
         (when gen?
           (set! parts (cons "<|assistant|>\n" parts)))
         (string-join (reverse parts) "")))

      (else
       (let ((parts '()))
         (for-each
           (lambda (m)
             (let ((r (if (symbol? (car m)) (symbol->string (car m)) (car m)))
                   (c (cdr m)))
               (set! parts (cons (format "<|im_start|>~a\n~a<|im_end|>\n" r c) parts))))
           messages)
         (when gen?
           (set! parts (cons (if think?
                                 "<|im_start|>assistant\n"
                                 "<|im_start|>assistant\n<think>\n\n</think>\n\n")
                             parts)))
         (string-join (reverse parts) ""))))))
