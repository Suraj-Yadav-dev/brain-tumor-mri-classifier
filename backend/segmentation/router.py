from pathlib import Path
import tempfile
import torch
from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.segmentation.metrics import compute_brats_metrics
from backend.segmentation.model import load_seg3d_model
from backend.segmentation.pipeline import load_nifti_volume, predict_volume
from backend.segmentation.surface_mesh import mask_to_surface_mesh

ROOT = Path(__file__).resolve().parents[2]
SEG_CHECKPOINT = ROOT / "models" / "NeuroScan_Seg3D_UNet.pth"

router = APIRouter()
_seg_model = None


def get_seg_model():
    global _seg_model
    if _seg_model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _seg_model = load_seg3d_model(SEG_CHECKPOINT, device=device)
    return _seg_model


@router.get("/status")
def segmentation_status():
    return {
        "ready": True,
        "checkpoint_exists": SEG_CHECKPOINT.exists() and SEG_CHECKPOINT.stat().st_size > 0,
    }


@router.post("/predict")
async def segment_nifti(
    volume_file: UploadFile = File(...),
    label_file: UploadFile | None = File(default=None),
    include_mesh: bool = True,
):
    if not volume_file.filename or not (
        volume_file.filename.endswith(".nii") or volume_file.filename.endswith(".nii.gz")
    ):
        raise HTTPException(status_code=400, detail="Upload a .nii or .nii.gz NIfTI volume.")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        vol_path = tmp_dir / volume_file.filename
        vol_path.write_bytes(await volume_file.read())

        volume, _, spacing = load_nifti_volume(vol_path)
        model = get_seg_model()
        device = next(model.parameters()).device.type
        pred_mask = predict_volume(volume, model=model, device=device)

        response: dict = {
            "shape": list(pred_mask.shape),
            "spacing": list(spacing),
            "voxel_counts": {
                "WT": int((pred_mask > 0).sum()),
                "NCR_NET": int((pred_mask == 1).sum()),
                "ED": int((pred_mask == 2).sum()),
                "ET": int((pred_mask == 3).sum()),
            },
        }

        if label_file is not None:
            gt_path = tmp_dir / (label_file.filename or "gt.nii.gz")
            gt_path.write_bytes(await label_file.read())
            gt_mask, _, _ = load_nifti_volume(gt_path)
            response["metrics"] = compute_brats_metrics(pred_mask, gt_mask.astype("uint8"))

        if include_mesh:
            response["mesh"] = mask_to_surface_mesh(pred_mask, spacing=spacing)

        return response