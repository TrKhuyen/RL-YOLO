"""Test hồi quy cho services.matching (BR3 ghép nhãn, BR4 đọc nhãn). Chạy: pytest do_an/web/tests"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai.types import Box, RunResult  # noqa: E402
from services.matching import LabelError, match, parse_labels  # noqa: E402


def test_parse_labels_converts_to_pixels():
    (b,) = parse_labels("3 0.5 0.5 0.2 0.4", 100, 200)
    assert (b.cls, b.x1, b.y1, b.x2, b.y2) == (3, 40, 60, 60, 140)


def test_parse_labels_skips_blank_lines():
    assert len(parse_labels("\n0 0.5 0.5 0.1 0.1\n\n", 10, 10)) == 1


@pytest.mark.parametrize("text,msg", [
    ("0 0.5 0.5 0.1", "Dòng 1: cần 5"),
    ("a 0.5 0.5 0.1 0.1", "không phải số"),
    ("28 0.5 0.5 0.1 0.1", "ngoài khoảng"),
    ("0 1.5 0.5 0.1 0.1", "[0, 1]"),
    ("0 0.5 0.5 0.1 0.1\n0 0.5 0.5", "Dòng 2"),
])
def test_parse_labels_errors(text, msg):
    with pytest.raises(LabelError, match=msg.replace("[", r"\[").replace("]", r"\]")):
        parse_labels(text, 100, 100)


def _run(*boxes):
    return RunResult(boxes=list(boxes))


def test_match_tp_fp_fn_and_metrics():
    gt = [Box(1, 1, 0, 0, 10, 10), Box(2, 1, 50, 50, 60, 60)]
    run = match(_run(Box(1, .9, 0, 0, 10, 10),          # TP
                     Box(5, .8, 80, 80, 90, 90)), gt)   # nền
    assert (run.tp, run.fp, run.fn) == (1, 1, 1)
    assert run.boxes[0].status == "TP"
    assert run.boxes[1].status == "FP_BACKGROUND"
    assert run.precision == 0.5 and run.recall == 0.5 and run.f1 == 0.5
    assert [g.status for g in run.gt_status] == ["TP", "FN"]


def test_match_wrong_class_when_overlap_other_class():
    run = match(_run(Box(2, .9, 0, 0, 10, 10)), [Box(1, 1, 0, 0, 10, 10)])
    assert run.boxes[0].status == "FP_WRONG_CLASS"
    assert (run.tp, run.fp, run.fn) == (0, 1, 1)


def test_match_one_to_one_higher_conf_wins():
    gt = [Box(1, 1, 0, 0, 10, 10)]
    run = match(_run(Box(1, .6, 0, 0, 10, 10), Box(1, .9, 0, 0, 10, 10)), gt)
    status = {b.conf: b.status for b in run.boxes}
    assert status[.9] == "TP" and status[.6] != "TP"


def test_match_below_iou_threshold_is_fp():
    run = match(_run(Box(1, .9, 0, 0, 10, 10)), [Box(1, 1, 8, 8, 18, 18)])
    assert run.tp == 0 and run.fp == 1 and run.fn == 1


def test_match_empty_inputs_give_none_metrics():
    run = match(_run(), [])
    assert (run.tp, run.fp, run.fn) == (0, 0, 0)
    assert run.precision is None and run.recall is None and run.f1 is None


def test_match_does_not_mutate_input_gt():
    gt = [Box(1, 1, 0, 0, 10, 10)]
    match(_run(Box(1, .9, 0, 0, 10, 10)), gt)
    assert gt[0].status is None
