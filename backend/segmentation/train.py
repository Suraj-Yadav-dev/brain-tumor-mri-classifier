from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch
from monai.losses import DiceCELoss
from torch.utils.data import DataLoader, Dataset

from backend.segmentation.model import build_seg3d_unet
from backend.segmentation.pipeline import load_nifti_volume, normalize_nonzero
from backend.segmentation.sample_data import generate_synthetic_case


class NiftiSegDataset(Dataset):
    """Case-level 3D MRI segmentation dataset with safe patch cropping/padding."""

    def __init__(
        self,
        cases: list[dict[str, Path | str]],
        patch_size: tuple[int, int, int] = (64, 64, 64),
    ):
        self.cases = cases
        self.patch_size = patch_size

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.cases[idx]
        vol, _, _ = load_nifti_volume(item["image"])
        seg, _, _ = load_nifti_volume(item["label"])

        vol = normalize_nonzero(vol)
        seg = seg.astype(np.int64)

        pz, py, px = self.patch_size
        z, y, x = vol.shape

        # Center crop when larger than patch_size
        sz = max(0, (z - pz) // 2)
        sy = max(0, (y - py) // 2)
        sx = max(0, (x - px) // 2)
        vol_crop = vol[sz : sz + pz, sy : sy + py, sx : sx + px]
        seg_crop = seg[sz : sz + pz, sy : sy + py, sx : sx + px]

        # Pad if any dimension is smaller than patch_size
        pad_z = max(0, pz - vol_crop.shape[0])
        pad_y = max(0, py - vol_crop.shape[1])
        pad_x = max(0, px - vol_crop.shape[2])
        if pad_z or pad_y or pad_x:
            pad_width = ((0, pad_z), (0, pad_y), (0, pad_x))
            vol_crop = np.pad(vol_crop, pad_width, mode="constant", constant_values=0.0)
            seg_crop = np.pad(seg_crop, pad_width, mode="constant", constant_values=0)

        return (
            torch.from_numpy(vol_crop.astype(np.float32))[None, ...],
            torch.from_numpy(seg_crop.astype(np.int64))[None, ...],
        )


def deterministic_patient_split(
    cases: list[dict],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Deterministic case/patient-level train/validation split."""
    if len(cases) <= 1:
        return list(cases), []

    rng = np.random.default_rng(seed)
    indices = np.arange(len(cases))
    rng.shuffle(indices)

    val_count = max(1, int(len(cases) * val_ratio))
    val_idx = set(indices[:val_count].tolist())

    train_cases = [cases[i] for i in range(len(cases)) if i not in val_idx]
    val_cases = [cases[i] for i in range(len(cases)) if i in val_idx]
    return train_cases, val_cases


def train_seg3d(
    cases: list[dict[str, Path | str]],
    output_checkpoint: str | Path = "models/NeuroScan_Seg3D_UNet.pth",
    epochs: int = 5,
    batch_size: int = 1,
    lr: float = 1e-3,
    patch_size: tuple[int, int, int] = (64, 64, 64),
    device: str = "cpu",
) -> Path:
    """Train the 3D U-Net segmentation model and save state_dict weights."""
    train_cases, _ = deterministic_patient_split(cases)
    dataset = NiftiSegDataset(train_cases or cases, patch_size=patch_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = build_seg3d_unet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                logits = model(x)
                loss = loss_fn(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())

        avg_loss = running_loss / max(1, len(loader))
        print(f"[Epoch {epoch}/{epochs}] loss={avg_loss:.4f}")

    out_path = Path(output_checkpoint)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    return out_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train NeuroScan 3D U-Net segmentation model.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/samples_3d"))
    parser.add_argument("--output", type=Path, default=Path("models/NeuroScan_Seg3D_UNet.pth"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--synthetic-cases", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    images = sorted(args.data_dir.glob("*_flair.nii.gz"))
    cases: list[dict[str, Path]] = []

    for img_path in images:
        seg_path = args.data_dir / img_path.name.replace("_flair.nii.gz", "_seg.nii.gz")
        if seg_path.exists():
            cases.append({"image": img_path, "label": seg_path})

    if not cases:
        for i in range(1, args.synthetic_cases + 1):
            paths = generate_synthetic_case(args.data_dir, case_id=f"case_{i:03d}", seed=100 + i)
            cases.append(paths)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = train_seg3d(
        cases=cases,
        output_checkpoint=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
    )
    print(f"Saved checkpoint: {ckpt}")


if __name__ == "__main__":
    main()