import numpy as np


def _binary_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred_b = pred.astype(bool)
    tgt_b = target.astype(bool)

    pred_sum = int(pred_b.sum())
    tgt_sum = int(tgt_b.sum())

    if pred_sum == 0 and tgt_sum == 0:
        return {"dice": 1.0, "iou": 1.0, "sensitivity": 1.0}
    if tgt_sum == 0 and pred_sum > 0:
        return {"dice": 0.0, "iou": 0.0, "sensitivity": 0.0}

    intersection = int((pred_b & tgt_b).sum())
    union = int((pred_b | tgt_b).sum())

    dice = (2.0 * intersection) / (pred_sum + tgt_sum)
    iou = intersection / union if union > 0 else 0.0
    sensitivity = intersection / tgt_sum if tgt_sum > 0 else 0.0
    return {
        "dice": float(dice),
        "iou": float(iou),
        "sensitivity": float(sensitivity),
    }


def compute_brats_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, dict[str, float]]:
    """Compute Dice, IoU, and Sensitivity for WT, TC, and ET sub-regions."""
    return {
        "WT": _binary_metrics(pred_mask > 0, gt_mask > 0),
        "TC": _binary_metrics(np.isin(pred_mask, [1, 3]), np.isin(gt_mask, [1, 3])),
        "ET": _binary_metrics(pred_mask == 3, gt_mask == 3),
    }