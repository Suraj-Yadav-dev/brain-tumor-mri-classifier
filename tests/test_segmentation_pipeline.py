from pathlib import Path
import numpy as np
from backend.segmentation.model import build_seg3d_unet
from backend.segmentation.pipeline import load_nifti_volume, normalize_nonzero, predict_volume
from backend.segmentation.sample_data import generate_synthetic_case


def test_nifti_roundtrip_and_inference(tmp_path: Path):
    paths = generate_synthetic_case(tmp_path, case_id="test_01", shape=(32, 32, 32))
    vol, _, _ = load_nifti_volume(paths["image"])
    norm = normalize_nonzero(vol)
    assert norm.shape == (32, 32, 32)
    assert float(norm[vol == 0].max()) == 0.0

    model = build_seg3d_unet()
    pred = predict_volume(vol, model=model, roi_size=(16, 16, 16), overlap=0.0, device="cpu")
    assert pred.shape == vol.shape
    assert pred.dtype == np.uint8