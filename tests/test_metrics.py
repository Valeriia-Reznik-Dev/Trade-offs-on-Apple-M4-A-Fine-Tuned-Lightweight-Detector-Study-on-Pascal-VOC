"""
Unit tests for utils_refactor.py metric functions.

All examples use hand-computable values so correctness can be verified
without running a model.

Run:
    python -m pytest tests/test_metrics.py -v
"""

import math
import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils_refactor import (
    box_iou,
    match_detections_to_gt,
    voc07_11pt_ap,
    compute_pr_ap_for_class,
    compute_prf1_at_threshold,
    compute_aggregate_prf1,
)


# ============================================================
#  IoU
# ============================================================

class TestBoxIoU:
    def test_identical_boxes(self):
        box = [0, 0, 10, 10]
        assert box_iou(box, box) == 1.0

    def test_no_overlap(self):
        a = [0, 0, 5, 5]
        b = [10, 10, 20, 20]
        assert box_iou(a, b) == 0.0

    def test_partial_overlap(self):
        a = [0, 0, 10, 10]
        b = [5, 5, 15, 15]
        # intersection: [5,5,10,10] = 5×5 = 25
        # area_a = 100, area_b = 100
        # union = 100 + 100 - 25 = 175
        assert abs(box_iou(a, b) - 25.0 / 175.0) < 1e-9

    def test_contained(self):
        outer = [0, 0, 20, 20]
        inner = [5, 5, 10, 10]
        # intersection = 5×5 = 25; area_outer = 400; area_inner = 25
        # union = 400 + 25 - 25 = 400
        assert abs(box_iou(outer, inner) - 25.0 / 400.0) < 1e-9

    def test_degenerate_box(self):
        a = [5, 5, 5, 5]  # zero area
        b = [0, 0, 10, 10]
        assert box_iou(a, b) == 0.0


# ============================================================
#  Detection matching
# ============================================================

class TestMatchDetections:
    def test_basic_matching(self):
        """Two GT, three dets: first two match GT, third is FP."""
        gt_boxes = [[0, 0, 10, 10], [20, 20, 30, 30]]
        pred_boxes = [[1, 1, 11, 11], [21, 21, 31, 31], [50, 50, 60, 60]]
        pred_scores = [0.9, 0.8, 0.7]

        scores, is_tp, num_gt = match_detections_to_gt(
            pred_boxes, pred_scores, gt_boxes, None, iou_thr=0.5)

        assert num_gt == 2
        assert len(scores) == 3
        # Det 1 (score 0.9) → TP, Det 2 (score 0.8) → TP,
        # Det 3 (score 0.7) → FP
        assert is_tp == [True, True, False]
        assert scores == [0.9, 0.8, 0.7]

    def test_no_detections(self):
        gt_boxes = [[0, 0, 10, 10]]
        scores, is_tp, num_gt = match_detections_to_gt(
            [], [], gt_boxes, None, iou_thr=0.5)
        assert num_gt == 1
        assert scores == []
        assert is_tp == []

    def test_no_gt(self):
        pred_boxes = [[0, 0, 10, 10]]
        pred_scores = [0.9]
        scores, is_tp, num_gt = match_detections_to_gt(
            pred_boxes, pred_scores, [], None, iou_thr=0.5)
        assert num_gt == 0
        assert len(scores) == 1
        assert is_tp == [False]

    def test_difficult_gt_ignored(self):
        """Detection matching a difficult GT is silently dropped."""
        gt_boxes = [[0, 0, 10, 10], [20, 20, 30, 30]]
        gt_difficult = [False, True]
        pred_boxes = [[1, 1, 11, 11], [21, 21, 31, 31]]
        pred_scores = [0.9, 0.8]

        scores, is_tp, num_gt = match_detections_to_gt(
            pred_boxes, pred_scores, gt_boxes, gt_difficult, iou_thr=0.5)

        # Det 1 → TP (matched non-difficult GT 0)
        # Det 2 → ignored (matched difficult GT 1)
        assert num_gt == 1
        assert len(scores) == 1
        assert scores == [0.9]
        assert is_tp == [True]

    def test_greedy_best_match(self):
        """Higher-score detection gets the best GT match."""
        gt_boxes = [[0, 0, 10, 10]]
        # Both detections overlap with GT, but det 1 has higher score
        pred_boxes = [[1, 1, 11, 11], [2, 2, 12, 12]]
        pred_scores = [0.5, 0.9]  # det 2 has higher score

        scores, is_tp, num_gt = match_detections_to_gt(
            pred_boxes, pred_scores, gt_boxes, None, iou_thr=0.3)

        assert num_gt == 1
        # Det with score 0.9 processed first → TP, score 0.5 → FP
        assert scores == [0.9, 0.5]
        assert is_tp == [True, False]

    def test_iou_below_threshold(self):
        """Detection with low IoU is FP even if GT is unmatched."""
        gt_boxes = [[0, 0, 10, 10]]
        pred_boxes = [[50, 50, 60, 60]]
        pred_scores = [0.9]

        scores, is_tp, num_gt = match_detections_to_gt(
            pred_boxes, pred_scores, gt_boxes, None, iou_thr=0.5)

        assert num_gt == 1
        assert is_tp == [False]


# ============================================================
#  VOC07 11-point AP
# ============================================================

class TestVOC07AP:
    def test_perfect_detector(self):
        """All detections are TP → AP = 1.0."""
        # 3 GTs, 3 TPs in order
        recalls = [1 / 3, 2 / 3, 1.0]
        precisions = [1.0, 1.0, 1.0]
        ap = voc07_11pt_ap(recalls, precisions)
        assert abs(ap - 1.0) < 1e-9

    def test_no_detections(self):
        ap = voc07_11pt_ap([], [])
        assert ap == 0.0

    def test_hand_computed_example(self):
        """
        5 detections, 3 GT:
          scores: [0.9, 0.8, 0.7, 0.6, 0.5]
          is_tp:  [T,   F,   T,   F,   T  ]

        Cumulative PR:
          rank 1: TP=1, FP=0, P=1.0,   R=1/3
          rank 2: TP=1, FP=1, P=0.5,   R=1/3
          rank 3: TP=2, FP=1, P=2/3,   R=2/3
          rank 4: TP=2, FP=2, P=0.5,   R=2/3
          rank 5: TP=3, FP=2, P=3/5,   R=1.0

        11-point interpolation:
          t=0.0: max P where R>=0.0 → 1.0
          t=0.1: max P where R>=0.1 → 1.0
          t=0.2: max P where R>=0.2 → 1.0
          t=0.3: max P where R>=0.3 → 1.0  (R=1/3≈0.333>=0.3)
          t=0.4: max P where R>=0.4 → 2/3  (R>=0.4 at ranks 3,4,5)
          t=0.5: max P where R>=0.5 → 2/3
          t=0.6: max P where R>=0.6 → 2/3
          t=0.7: max P where R>=0.7 → 3/5  (only rank 5 has R=1.0)
          t=0.8: 3/5
          t=0.9: 3/5
          t=1.0: 3/5

        AP = (4×1.0 + 3×(2/3) + 4×(3/5)) / 11
           = (4.0 + 2.0 + 2.4) / 11 = 8.4/11 ≈ 0.76364
        """
        recalls = [1 / 3, 1 / 3, 2 / 3, 2 / 3, 1.0]
        precisions = [1.0, 0.5, 2 / 3, 0.5, 3 / 5]
        ap = voc07_11pt_ap(recalls, precisions)
        expected = 8.4 / 11.0
        assert abs(ap - expected) < 1e-6, f"AP={ap}, expected={expected}"


class TestComputePRAPForClass:
    def test_hand_computed(self):
        """Same example as TestVOC07AP.test_hand_computed_example."""
        scores = [0.9, 0.8, 0.7, 0.6, 0.5]
        is_tp = [True, False, True, False, True]
        num_gt = 3

        prec_curve, rec_curve, ap = compute_pr_ap_for_class(
            scores, is_tp, num_gt)

        assert len(prec_curve) == 5
        assert len(rec_curve) == 5
        assert abs(ap - 8.4 / 11.0) < 1e-6

        # Check PR curve values
        assert abs(prec_curve[0] - 1.0) < 1e-9
        assert abs(rec_curve[0] - 1 / 3) < 1e-9
        assert abs(prec_curve[-1] - 3 / 5) < 1e-9
        assert abs(rec_curve[-1] - 1.0) < 1e-9

    def test_unsorted_input(self):
        """Scores given out of order — function should sort internally."""
        scores = [0.5, 0.9, 0.6, 0.7, 0.8]
        is_tp = [True, True, False, True, False]
        num_gt = 3
        # After sorting by score desc: same as hand_computed example
        _, _, ap = compute_pr_ap_for_class(scores, is_tp, num_gt)
        assert abs(ap - 8.4 / 11.0) < 1e-6

    def test_zero_gt(self):
        prec, rec, ap = compute_pr_ap_for_class([0.9], [False], 0)
        assert ap == 0.0
        assert prec == []
        assert rec == []

    def test_no_detections(self):
        prec, rec, ap = compute_pr_ap_for_class([], [], 5)
        assert ap == 0.0


# ============================================================
#  Operating-point P / R / F1
# ============================================================

class TestPRF1AtThreshold:
    def test_basic(self):
        """Filter at threshold=0.6: keep scores [0.9, 0.8, 0.7, 0.6]."""
        scores = [0.9, 0.8, 0.7, 0.6, 0.5]
        is_tp = [True, False, True, False, True]
        num_gt = 3

        result = compute_prf1_at_threshold(scores, is_tp, num_gt,
                                           score_thr=0.6)
        # Kept: 0.9(TP), 0.8(FP), 0.7(TP), 0.6(FP) → TP=2, FP=2
        # FN = 3 - 2 = 1
        assert result["tp"] == 2
        assert result["fp"] == 2
        assert result["fn"] == 1
        assert abs(result["precision"] - 2 / 4) < 1e-9
        assert abs(result["recall"] - 2 / 3) < 1e-9

    def test_high_threshold_no_detections(self):
        scores = [0.3, 0.2]
        is_tp = [True, False]
        num_gt = 1

        result = compute_prf1_at_threshold(scores, is_tp, num_gt,
                                           score_thr=0.5)
        assert result["tp"] == 0
        assert result["fp"] == 0
        assert result["fn"] == 1
        assert result["precision"] == 0.0
        assert result["recall"] == 0.0
        assert result["f1"] == 0.0

    def test_low_threshold_all_detections(self):
        scores = [0.9, 0.8]
        is_tp = [True, True]
        num_gt = 2

        result = compute_prf1_at_threshold(scores, is_tp, num_gt,
                                           score_thr=0.0)
        assert result["tp"] == 2
        assert result["fp"] == 0
        assert result["fn"] == 0
        assert result["precision"] == 1.0
        assert result["recall"] == 1.0
        assert result["f1"] == 1.0


# ============================================================
#  Aggregate P / R / F1  (macro + micro)
# ============================================================

class TestAggregatePRF1:
    def test_macro_micro(self):
        """Two classes, manually computed macro and micro averages."""
        per_class_prf1 = {
            1: {"precision": 0.8, "recall": 0.6, "f1": 0.6857,
                "tp": 6, "fp": 1 + 0, "fn": 4},
            # ^ 6 TP, let's say, but let's use concrete:
            # class 1: TP=4, FP=1, FN=1 → P=4/5=0.8, R=4/5=0.8, F1=0.8
            # class 2: TP=2, FP=3, FN=3 → P=2/5=0.4, R=2/5=0.4, F1=0.4
        }
        # Redo with concrete numbers
        per_class_prf1 = {
            1: {"precision": 0.8, "recall": 0.8, "f1": 0.8,
                "tp": 4, "fp": 1, "fn": 1},
            2: {"precision": 0.4, "recall": 0.4, "f1": 0.4,
                "tp": 2, "fp": 3, "fn": 3},
        }
        per_class_num_gt = {1: 5, 2: 5}

        agg = compute_aggregate_prf1(per_class_prf1, per_class_num_gt)

        # Macro: mean(0.8, 0.4) = 0.6 for P, R, F1
        assert abs(agg["macro"]["precision"] - 0.6) < 1e-9
        assert abs(agg["macro"]["recall"] - 0.6) < 1e-9
        assert abs(agg["macro"]["f1"] - 0.6) < 1e-9
        assert agg["macro"]["n_classes"] == 2

        # Micro: TP=6, FP=4, FN=4 → P=6/10=0.6, R=6/10=0.6
        assert abs(agg["micro"]["precision"] - 0.6) < 1e-9
        assert abs(agg["micro"]["recall"] - 0.6) < 1e-9

    def test_skip_classes_without_gt(self):
        """Class 2 has no GT → macro skips it."""
        per_class_prf1 = {
            1: {"precision": 0.8, "recall": 0.8, "f1": 0.8,
                "tp": 4, "fp": 1, "fn": 1},
            2: {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                "tp": 0, "fp": 5, "fn": 0},
        }
        per_class_num_gt = {1: 5, 2: 0}

        agg = compute_aggregate_prf1(per_class_prf1, per_class_num_gt)

        # Macro: only class 1 included
        assert agg["macro"]["n_classes"] == 1
        assert abs(agg["macro"]["precision"] - 0.8) < 1e-9

        # Micro: TP=4, FP=6, FN=1
        assert agg["micro"]["tp"] == 4
        assert agg["micro"]["fp"] == 6
        assert agg["micro"]["fn"] == 1


# ============================================================
#  Integration: AP invariance to score threshold
# ============================================================

class TestAPInvariance:
    """
    Key scientific property: AP must NOT change when op_score_thr
    changes, because AP uses full ranked detections.
    """
    def test_ap_same_regardless_of_op_threshold(self):
        scores = [0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35]
        is_tp = [True, False, True, True, False, True, False]
        num_gt = 4

        _, _, ap = compute_pr_ap_for_class(scores, is_tp, num_gt)

        # AP is computed from ALL detections.
        # Changing the operating-point threshold for P/R/F1 must not
        # affect the AP value.
        for thr in [0.0, 0.3, 0.5, 0.7, 0.9]:
            prf1 = compute_prf1_at_threshold(scores, is_tp, num_gt, thr)
            # Just verify AP hasn't changed (it's the same list)
            _, _, ap2 = compute_pr_ap_for_class(scores, is_tp, num_gt)
            assert ap == ap2, (
                f"AP changed at op_score_thr={thr}: {ap} vs {ap2}")

        # But P/R/F1 SHOULD change with threshold
        r1 = compute_prf1_at_threshold(scores, is_tp, num_gt, 0.3)
        r2 = compute_prf1_at_threshold(scores, is_tp, num_gt, 0.7)
        assert r1["tp"] != r2["tp"], "P/R/F1 should differ at diff thresholds"
