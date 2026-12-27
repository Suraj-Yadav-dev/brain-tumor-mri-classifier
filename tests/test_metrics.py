import numpy as np
from backend.segmentation.metrics import compute_brats_metrics


def test_empty_masks_return_perfect_score():
    empty = np.zeros((16, 16, 16), dtype=np.uint8)
    metrics = compute_brats_metrics(empty, empty)
    assert metrics["WT"]["dice"] == 1.0
    assert metrics["TC"]["dice"] == 1.0
    assert metrics["ET"]["dice"] == 1.0


def test_identical_tumor_masks():
    mask = np.zeros((16, 16, 16), dtype=np.uint8)
    mask[4:10, 4:10, 4:10] = 3
    metrics = compute_brats_metrics(mask, mask)
    assert metrics["WT"]["dice"] == 1.0
    assert metrics["TC"]["dice"] == 1.0
    assert metrics["ET"]["dice"] == 1.0