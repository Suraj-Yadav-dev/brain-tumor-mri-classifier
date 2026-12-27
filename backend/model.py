from pathlib import Path
import torch
from monai.networks.nets import UNet


def build_seg3d_unet(in_channels: int = 1, out_channels: int = 4) -> UNet:
    """Create a 3D U-Net for background + 3 tumor sub-regions (NCR/NET, ED, ET)."""
    return UNet(
        spatial_dims=3,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    )


def load_seg3d_model(
    checkpoint_path: str | Path | None = None,
    device: str = "cpu",
    in_channels: int = 1,
    out_channels: int = 4,
) -> UNet:
    """Load 3D U-Net checkpoint weights if available; otherwise return initialized model."""
    model = build_seg3d_unet(in_channels=in_channels, out_channels=out_channels).to(device)
    if checkpoint_path:
        path = Path(checkpoint_path)
        if path.exists() and path.stat().st_size > 0:
            state = torch.load(path, map_location=device)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=False)
    model.eval()
    return model