import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference


def load_nifti_volume(file_path: str) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    img = nib.load(file_path)
    data = np.asarray(img.get_fdata(), dtype=np.float32)
    affine = img.affine
    spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
    return data, affine, spacing


def normalize_nonzero(volume: np.ndarray) -> np.ndarray:
    """Z-score normalize non-zero brain voxels to reduce background bias."""
    mask = volume > 0
    out = np.zeros_like(volume, dtype=np.float32)
    if np.any(mask):
        vals = volume[mask]
        std = vals.std()
        out[mask] = (vals - vals.mean()) / (std if std > 1e-8 else 1.0)
    return out


def predict_volume(
    volume: np.ndarray,
    model: torch.nn.Module,
    roi_size: tuple[int, int, int] = (64, 64, 64),
    overlap: float = 0.25,
    device: str = "cpu",
) -> np.ndarray:
    norm_vol = normalize_nonzero(volume)
    tensor = torch.from_numpy(norm_vol)[None, None, ...].to(device)

    model.eval()
    with torch.no_grad():
        logits = sliding_window_inference(
            inputs=tensor,
            roi_size=roi_size,
            sw_batch_size=2,
            predictor=model,
            overlap=overlap,
        )
        pred_mask = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)
    return pred_mask