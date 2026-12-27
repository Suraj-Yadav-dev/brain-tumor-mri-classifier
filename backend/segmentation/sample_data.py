from pathlib import Path
import nibabel as nib
import numpy as np


def generate_synthetic_case(
    output_dir: str | Path,
    case_id: str = "case_001",
    shape: tuple[int, int, int] = (64, 64, 64),
    seed: int = 42,
) -> dict[str, Path]:
    """Generate a synthetic brain MRI volume (.nii.gz) and ground-truth tumor mask."""
    rng = np.random.default_rng(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    cz, cy, cx = [s // 2 for s in shape]

    brain_mask = (
        ((zz - cz) / (shape[0] * 0.40)) ** 2
        + ((yy - cy) / (shape[1] * 0.40)) ** 2
        + ((xx - cx) / (shape[2] * 0.40)) ** 2
        <= 1.0
    )
    volume = np.where(brain_mask, rng.normal(120.0, 20.0, size=shape), 0.0).astype(np.float32)

    tz, ty, tx = cz + 4, cy - 3, cx + 2
    r2 = (zz - tz) ** 2 + (yy - ty) ** 2 + (xx - tx) ** 2

    mask = np.zeros(shape, dtype=np.uint8)
    mask[r2 <= 11**2] = 2
    mask[r2 <= 7**2] = 1
    mask[r2 <= 4**2] = 3

    volume[mask == 2] += 45.0
    volume[mask == 1] += 25.0
    volume[mask == 3] += 85.0
    volume = np.clip(volume, 0.0, None).astype(np.float32)

    affine = np.eye(4, dtype=np.float32)
    vol_path = out_dir / f"{case_id}_flair.nii.gz"
    seg_path = out_dir / f"{case_id}_seg.nii.gz"

    nib.save(nib.Nifti1Image(volume, affine), str(vol_path))
    nib.save(nib.Nifti1Image(mask, affine), str(seg_path))
    return {"image": vol_path, "label": seg_path}