import numpy as np
from skimage.measure import marching_cubes


def mask_to_surface_mesh(
    mask: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    label: int | None = None,
) -> dict:
    """Convert a 3D segmentation mask into Three.js-friendly vertices and triangle faces."""
    binary = (mask == label) if label is not None else (mask > 0)
    if not np.any(binary) or min(binary.shape) < 2:
        return {"vertices": [], "faces": [], "vertex_count": 0, "face_count": 0}

    verts, faces, _, _ = marching_cubes(binary.astype(np.float32), level=0.5, spacing=spacing)
    return {
        "vertices": verts.round(3).tolist(),
        "faces": faces.astype(int).tolist(),
        "vertex_count": int(len(verts)),
        "face_count": int(len(faces)),
    }