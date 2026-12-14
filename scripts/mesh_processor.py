"""Pure-NumPy/SciPy drop-in replacement for Hunyuan3D-2 C++ mesh_processor.

Eliminates the requirement for Visual Studio C++ Build Tools (cl.exe) on Windows
while matching the vertex-inpainting behavior used by Hunyuan3D's texture pipeline.
"""

import numpy as np
from scipy.sparse import csr_matrix


def meshVerticeInpaint(
    texture,
    mask,
    vtx_pos,
    vtx_uv,
    pos_idx,
    uv_idx,
    method="smooth",
):
    if method != "smooth":
        raise ValueError("Invalid method. Use 'smooth'.")

    texture = np.asarray(texture, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.uint8)
    vtx_pos = np.asarray(vtx_pos, dtype=np.float32)
    vtx_uv = np.asarray(vtx_uv, dtype=np.float32)
    pos_idx = np.asarray(pos_idx, dtype=np.int64)
    uv_idx = np.asarray(uv_idx, dtype=np.int64)

    H, W, C = texture.shape
    vtx_num = vtx_pos.shape[0]

    flat_pos = pos_idx.reshape(-1)
    flat_uv = uv_idx.reshape(-1)

    uv_v = np.clip(np.rint(vtx_uv[flat_uv, 0] * (W - 1)).astype(np.int64), 0, W - 1)
    uv_u = np.clip(np.rint((1.0 - vtx_uv[flat_uv, 1]) * (H - 1)).astype(np.int64), 0, H - 1)

    colored_corner = mask[uv_u, uv_v] > 0

    vtx_mask = np.zeros(vtx_num, dtype=np.float32)
    vtx_color = np.zeros((vtx_num, C), dtype=np.float32)

    colored_vtx = flat_pos[colored_corner]
    vtx_mask[colored_vtx] = 1.0
    vtx_color[colored_vtx] = texture[uv_u[colored_corner], uv_v[colored_corner]]

    uncolored_mask = vtx_mask == 0.0
    if np.any(uncolored_mask):
        src = np.concatenate([pos_idx[:, 0], pos_idx[:, 1], pos_idx[:, 2]])
        dst = np.concatenate([pos_idx[:, 1], pos_idx[:, 2], pos_idx[:, 0]])
        all_src = np.concatenate([src, dst])
        all_dst = np.concatenate([dst, src])

        diff = vtx_pos[all_src] - vtx_pos[all_dst]
        dist = np.sqrt(np.sum(diff * diff, axis=1))
        w = 1.0 / np.maximum(dist, 1e-4)
        w = (w * w).astype(np.float32)

        adj = csr_matrix((w, (all_src, all_dst)), shape=(vtx_num, vtx_num), dtype=np.float32)

        for _ in range(128):
            uncolored_idx = np.flatnonzero(vtx_mask == 0.0)
            if uncolored_idx.size == 0:
                break
            total_w = adj.dot(vtx_mask)
            updatable = (vtx_mask == 0.0) & (total_w > 0.0)
            if not np.any(updatable):
                break
            weighted_color = adj.dot(vtx_color * vtx_mask[:, None])
            vtx_color[updatable] = weighted_color[updatable] / total_w[updatable, None]
            vtx_mask[updatable] = 1.0

    new_texture = texture.copy()
    new_mask = mask.copy()

    valid = vtx_mask[flat_pos] == 1.0
    if np.any(valid):
        new_texture[uv_u[valid], uv_v[valid]] = vtx_color[flat_pos[valid]]
        new_mask[uv_u[valid], uv_v[valid]] = 255

    return new_texture, new_mask
