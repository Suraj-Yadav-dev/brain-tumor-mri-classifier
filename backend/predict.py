import base64
import io
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from backend.model import BrainTumorCNN

PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def generate_gradcam(model: BrainTumorCNN, input_tensor: torch.Tensor, target_class: int) -> np.ndarray:
    """Compute a normalized [0, 1] Grad-CAM heatmap from the last conv layer."""
    activations = []
    gradients = []

    target_layer = model.features[8]  # Final Conv2d layer

    def fwd_hook(_, __, output):
        activations.append(output.detach())

    def bwd_hook(_, __, grad_output):
        gradients.append(grad_output[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    try:
        model.zero_grad()
        logits = model(input_tensor)
        score = logits[0, target_class]
        score.backward()

        act = activations[0][0]      # (C, H, W)
        grad = gradients[0][0]       # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = (weights * act).sum(dim=0)
        cam = F.relu(cam)
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam
    finally:
        h1.remove()
        h2.remove()


def _overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> str:
    img_arr = np.array(image.resize((224, 224)).convert("RGB"), dtype=np.float32)
    hm_resized = np.array(Image.fromarray((heatmap * 255).astype(np.uint8)).resize((224, 224)), dtype=np.float32) / 255.0

    # Simple jet-like red/yellow overlay
    colored = np.zeros_like(img_arr)
    colored[..., 0] = np.clip(hm_resized * 2.0, 0, 1) * 255
    colored[..., 1] = np.clip(hm_resized * 2.0 - 0.5, 0, 1) * 255
    colored[..., 2] = np.clip(1.0 - hm_resized * 2.0, 0, 1) * 255

    blended = np.clip((1 - alpha) * img_arr + alpha * colored, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(blended).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def predict_2d_image(image_bytes: bytes, model: BrainTumorCNN, device: str = "cpu") -> dict:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = PREPROCESS(image).unsqueeze(0).to(device)
    tensor.requires_grad_(True)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    cam = generate_gradcam(model, tensor, pred_idx)
    overlay_b64 = _overlay_heatmap(image, cam)

    return {
        "prediction": model.CLASS_NAMES[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {name: float(p) for name, p in zip(model.CLASS_NAMES, probs)},
        "gradcam_overlay": overlay_b64,
    }