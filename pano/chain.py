"""Chaining pairwise homographies into one coordinate system. NumPy only.

The lecture covers two images; with more frames we pick a reference frame and bring every frame
into it by composing homographies (composition of transformations = matrix multiplication,
Lecture 7). H_pairs[i] maps frame i to frame i+1.

  frame k before the reference (k < r):  H_k->r = H_{r-1} ... H_{k+1} H_k
  frame k after  the reference (k > r):  H_k->r = H_r^-1 ... H_{k-1}^-1      (H_{i} = i -> i+1)
"""
import numpy as np
from .homography import apply_h_w


def chain_homographies(H_pairs, ref):
    """Returns a list of 3x3 matrices, one per frame, mapping that frame into frame `ref`."""
    n = len(H_pairs) + 1
    out = [None] * n
    out[ref] = np.eye(3)
    for k in range(ref - 1, -1, -1):              # going left: k -> k+1 -> ... -> ref
        out[k] = out[k + 1] @ H_pairs[k]
    for k in range(ref + 1, n):                   # going right: k -> k-1 -> ... -> ref
        out[k] = out[k - 1] @ np.linalg.inv(H_pairs[k - 1])
    return [H / H[2, 2] for H in out]


def reference_index(n, mode):
    """'first' -> 0, 'middle' -> (n - 1) // 2 (E8), or an explicit integer.
    With 4 frames 'middle' is frame 1: our frames sit at about 0, 27, 58 and 75 deg of the sweep,
    and frame 1 is the closest to its centre (37 deg). Frame 2 would put frame 0 near 90 deg from
    the reference, where the plane stretches without limit."""
    if mode == "first":
        return 0
    if mode == "middle":
        return (n - 1) // 2
    return int(mode)


def canvas_for(shapes, Hs, max_extent=(2.0, 1.0), max_pixels=30e6):
    """Bounding box of all warped frames. Returns (T, (width, height)), where T is the translation
    that moves the box to start at (0, 0); the final map of frame k is T @ Hs[k].

    The box is taken over points along each frame's border, keeping only points in front of the
    camera (w > 0). Near 90 deg from the reference a plane stretches without limit, so the box is
    capped at max_extent = (frame widths, frame heights) on each side of the reference frame; the parts beyond the
    cap are cut off (a limit of the planar panorama, discussed in E8)."""
    pts = []
    for (h, w), H in zip(shapes, Hs):
        t = np.linspace(0, 1, 101)
        border = np.concatenate([np.c_[t * (w - 1), 0 * t], np.c_[(w - 1) + 0 * t, t * (h - 1)],
                                 np.c_[t * (w - 1), (h - 1) + 0 * t], np.c_[0 * t, t * (h - 1)]])
        p, wv = apply_h_w(H, border)
        pts.append(p[wv > 0])
    pts = np.concatenate(pts)
    h0, w0 = shapes[0]
    ex, ey = max_extent
    lo = np.array([-ex * w0, -ey * h0]); hi = np.array([(1 + ex) * w0, (1 + ey) * h0])
    pts = np.clip(pts, lo, hi)
    x0, y0 = np.floor(pts.min(0)); x1, y1 = np.ceil(pts.max(0))
    W, Hh = int(x1 - x0 + 1), int(y1 - y0 + 1)
    if W * Hh > max_pixels or W <= 0 or Hh <= 0:
        raise ValueError(f"canvas would be {W} x {Hh}: a homography is probably wrong")
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    return T, (W, Hh)
