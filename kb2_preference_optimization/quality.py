"""Class-aware geometric matching for detection diagnostics."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou

def match_boxes(prediction, target, threshold=0.5):
    """Maximum-cardinality class-aware matching; break ties by summed IoU.

    This is a preference/geometry matcher, not COCO's confidence-ordered matcher.
    """
    boxes = prediction['boxes'].detach().float().cpu()
    gt = target['boxes'].detach().float().cpu()
    labels = prediction['labels'].detach().long().cpu()
    gt_labels = target['labels'].detach().long().cpu()
    if not len(boxes) or not len(gt):
        return []
    ious = box_iou(boxes, gt).numpy()
    eligible = (labels[:, None] == gt_labels[None, :]).numpy() & (ious >= threshold)
    # A cardinality bonus larger than any possible total IoU difference.
    bonus = min(len(boxes), len(gt)) + 1
    weights = np.where(eligible, bonus + ious, 0.)
    rows, cols = linear_sum_assignment(-weights)
    return [(int(p), int(g), float(ious[p, g]))
            for p, g in zip(rows, cols) if eligible[p, g]]
