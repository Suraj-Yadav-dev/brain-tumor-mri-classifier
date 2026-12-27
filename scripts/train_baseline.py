from pathlib import Path
from backend.segmentation.sample_data import generate_synthetic_case
from backend.segmentation.train import train_seg3d


def main() -> None:
    sample_dir = Path("data/samples_3d")
    cases = []
    for idx in range(1, 5):
        case_id = f"case_{idx:03d}"
        paths = generate_synthetic_case(sample_dir, case_id=case_id, seed=100 + idx)
        cases.append({"case_id": case_id, **paths})

    ckpt = train_seg3d(
        cases=cases,
        output_checkpoint=Path("models/NeuroScan_Seg3D_UNet.pth"),
        epochs=2,
        batch_size=1,
        lr=1e-3,
        device="cpu",
    )
    print(f"Saved baseline 3D checkpoint to {ckpt}")


if __name__ == "__main__":
    main()