from pathlib import Path
import numpy as np
import torch

from backend.segmentation.metrics import compute_brats_metrics
from backend.segmentation.pipeline import load_nifti_volume, predict_volume


def evaluate_cases(
    cases: list[dict[str, Path]],
    model: torch.nn.Module,
    device: str = "cpu",
    roi_size: tuple[int, int, int] = (64, 64, 64),
    overlap: float = 0.25,
) -> dict:
    per_case = []

    for case in cases:
        image_path = Path(case["image"])
        label_path = Path(case["label"])

        vol, _, _ = load_nifti_volume(image_path)
        gt, _, _ = load_nifti_volume(label_path)

        pred = predict_volume(
            vol,
            model=model,
            roi_size=roi_size,
            overlap=overlap,
            device=device,
        )
        metrics = compute_brats_metrics(pred, gt.astype(np.uint8))
        per_case.append({
            "case_id": case.get("case_id", image_path.stem),
            "metrics": metrics,
        })

    summary = {}
    for region in ("WT", "TC", "ET"):
        summary[region] = {
            metric: float(np.mean([c["metrics"][region][metric] for c in per_case])) if per_case else 0.0
            for metric in ("dice", "iou", "sensitivity")
        }

    return {"summary": summary, "cases": per_case}
