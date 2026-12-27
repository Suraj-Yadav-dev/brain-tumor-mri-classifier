import numpy as np
from backend.segmentation.surface_mesh import mask_to_surface_mesh


def test_empty_mask_mesh():
    empty = np.zeros((16, 16, 16), dtype=np.uint8)
    mesh = mask_to_surface_mesh(empty)
    assert mesh["vertex_count"] == 0
    assert mesh["face_count"] == 0


def test_sphere_mask_generates_mesh():
    zz, yy, xx = np.ogrid[:24, :24, :24]
    mask = (((zz - 12) ** 2 + (yy - 12) ** 2 + (xx - 12) ** 2) <= 6**2).astype(np.uint8)
    mesh = mask_to_surface_mesh(mask)
    assert mesh["vertex_count"] > 0
    assert mesh["face_count"] > 0