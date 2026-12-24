;; ============================================================================
;; packages/detection/boxes.scm — Bounding Box Ops, IoU, GIoU & NMS
;; ============================================================================

(define (box-cxcywh->xyxy boxes)
  "Convert `[..., 4]` boxes from `(cx, cy, w, h)` to `(x1, y1, x2, y2)`."
  (let* ((cx (boxes 'narrow -1 0 1))
         (cy (boxes 'narrow -1 1 1))
         (w  (boxes 'narrow -1 2 1))
         (h  (boxes 'narrow -1 3 1))
         (hw (* w 0.5))
         (hh (* h 0.5)))
    (tensor-cat (list (- cx hw) (- cy hh) (+ cx hw) (+ cy hh)) -1)))

(define (box-xyxy->cxcywh boxes)
  "Convert `[..., 4]` boxes from `(x1, y1, x2, y2)` to `(cx, cy, w, h)`."
  (let* ((x1 (boxes 'narrow -1 0 1))
         (y1 (boxes 'narrow -1 1 1))
         (x2 (boxes 'narrow -1 2 1))
         (y2 (boxes 'narrow -1 3 1)))
    (tensor-cat (list (* (+ x1 x2) 0.5) (* (+ y1 y2) 0.5) (- x2 x1) (- y2 y1)) -1)))

(define (box-area boxes)
  "Compute areas `[...]` for `(x1, y1, x2, y2)` boxes `[..., 4]`."
  (let* ((w (((boxes 'select -1 2) 'sub (boxes 'select -1 0)) 'clamp 0.0 1e9))
         (h (((boxes 'select -1 3) 'sub (boxes 'select -1 1)) 'clamp 0.0 1e9)))
    (* w h)))

(define (box-iou boxes1 boxes2)
  "Pairwise IoU matrix `[N, M]` between `boxes1 [N, 4]` and `boxes2 [M, 4]` in `(x1, y1, x2, y2)` format."
  (let* ((a1   ((box-area boxes1) 'unsqueeze 1))            ; [N, 1]
         (a2   ((box-area boxes2) 'unsqueeze 0))            ; [1, M]
         (lt-x (tensor-maximum ((boxes1 'select -1 0) 'unsqueeze 1) ((boxes2 'select -1 0) 'unsqueeze 0)))
         (lt-y (tensor-maximum ((boxes1 'select -1 1) 'unsqueeze 1) ((boxes2 'select -1 1) 'unsqueeze 0)))
         (rb-x (tensor-minimum ((boxes1 'select -1 2) 'unsqueeze 1) ((boxes2 'select -1 2) 'unsqueeze 0)))
         (rb-y (tensor-minimum ((boxes1 'select -1 3) 'unsqueeze 1) ((boxes2 'select -1 3) 'unsqueeze 0)))
         (iw   ((- rb-x lt-x) 'clamp 0.0 1e9))
         (ih   ((- rb-y lt-y) 'clamp 0.0 1e9))
         (inter (* iw ih))
         (uni  (- (+ a1 a2) inter)))
    (/ inter (+ uni 1e-7))))

(define (generalized-box-iou boxes1 boxes2)
  "Differentiable Generalized IoU (GIoU) matrix `[N, M]` (Rezatofighi et al., 2019; DETR)."
  (let* ((a1   ((box-area boxes1) 'unsqueeze 1))
         (a2   ((box-area boxes2) 'unsqueeze 0))
         (lt-x (tensor-maximum ((boxes1 'select -1 0) 'unsqueeze 1) ((boxes2 'select -1 0) 'unsqueeze 0)))
         (lt-y (tensor-maximum ((boxes1 'select -1 1) 'unsqueeze 1) ((boxes2 'select -1 1) 'unsqueeze 0)))
         (rb-x (tensor-minimum ((boxes1 'select -1 2) 'unsqueeze 1) ((boxes2 'select -1 2) 'unsqueeze 0)))
         (rb-y (tensor-minimum ((boxes1 'select -1 3) 'unsqueeze 1) ((boxes2 'select -1 3) 'unsqueeze 0)))
         (iw   ((- rb-x lt-x) 'clamp 0.0 1e9))
         (ih   ((- rb-y lt-y) 'clamp 0.0 1e9))
         (inter (* iw ih))
         (uni  (+ (- (+ a1 a2) inter) 1e-7))
         (iou  (/ inter uni))
         ;; Smallest enclosing box
         (c-x1 (tensor-minimum ((boxes1 'select -1 0) 'unsqueeze 1) ((boxes2 'select -1 0) 'unsqueeze 0)))
         (c-y1 (tensor-minimum ((boxes1 'select -1 1) 'unsqueeze 1) ((boxes2 'select -1 1) 'unsqueeze 0)))
         (c-x2 (tensor-maximum ((boxes1 'select -1 2) 'unsqueeze 1) ((boxes2 'select -1 2) 'unsqueeze 0)))
         (c-y2 (tensor-maximum ((boxes1 'select -1 3) 'unsqueeze 1) ((boxes2 'select -1 3) 'unsqueeze 0)))
         (cw   ((- c-x2 c-x1) 'clamp 0.0 1e9))
         (ch   ((- c-y2 c-y1) 'clamp 0.0 1e9))
         (ca   (+ (* cw ch) 1e-7)))
    (- iou (/ (- ca uni) ca))))

(define (nms boxes scores iou-thresh)
  "Greedy Non-Maximum Suppression over `boxes [N, 4]` (xyxy) and `scores [N]`.
Returns list of kept integer box indices sorted by descending score."
  (let* ((b-list ((boxes 'to 'float32 'cpu) '->list))
         (s-list ((scores 'to 'float32 'cpu) '->list))
         (N      (length s-list))
         ;; Build (idx score x1 y1 x2 y2 area)
         (items  (let lp ((i 0) (bs b-list) (ss s-list) (acc '()))
                   (if (>= i N)
                       acc
                       (let* ((b  (car bs))
                              (x1 (list-ref b 0)) (y1 (list-ref b 1))
                              (x2 (list-ref b 2)) (y2 (list-ref b 3))
                              (ar (* (max 0.0 (- x2 x1)) (max 0.0 (- y2 y1)))))
                         (lp (+ i 1) (cdr bs) (cdr ss)
                             (cons (list i (car ss) x1 y1 x2 y2 ar) acc))))))
         ;; Insertion sort descending by score
         (sorted (let lp ((xs items) (acc '()))
                   (if (null? xs)
                       acc
                       (let ((cur (car xs)))
                         (lp (cdr xs)
                             (let ins ((ys acc))
                               (cond ((null? ys) (list cur))
                                     ((>= (cadr cur) (cadr (car ys))) (cons cur ys))
                                     (else (cons (car ys) (ins (cdr ys)))))))))))
         (pair-iou (lambda (a b)
                     (let* ((ix1 (max (list-ref a 2) (list-ref b 2)))
                            (iy1 (max (list-ref a 3) (list-ref b 3)))
                            (ix2 (min (list-ref a 4) (list-ref b 4)))
                            (iy2 (min (list-ref a 5) (list-ref b 5)))
                            (inter (* (max 0.0 (- ix2 ix1)) (max 0.0 (- iy2 iy1))))
                            (uni   (+ (- (+ (list-ref a 6) (list-ref b 6)) inter) 1e-7)))
                       (/ inter uni)))))
    (let lp ((rem sorted) (kept '()))
      (if (null? rem)
          (reverse kept)
          (let* ((top  (car rem))
                 (rest (filter (lambda (it) (<= (pair-iou top it) iou-thresh)) (cdr rem))))
            (lp rest (cons (car top) kept)))))))
