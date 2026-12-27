from pathlib import Path
from backend.segmentation.sample_data import generate_synthetic_case


def main() -> None:
    out_dir = Path("data/samples_3d")
    for idx in range(1, 4):
        case_id = f"case_{idx:03d}"
        paths = generate_synthetic_case(out_dir, case_id=case_id, seed=40 + idx)
        print(f"Generated {case_id}: {paths['image']} & {paths['label']}")


if __name__ == "__main__":
    main()