"""Warping a frame onto the panorama canvas (Lecture 7, slides 30-35). NumPy only.

  warp_inverse : for every canvas pixel, find where it comes from with H^-1 and interpolate
                 (nearest or bilinear, Lecture 3). No holes.
  warp_forward : send every source pixel to the canvas with H. Nearest: round and write (holes
                 where no pixel lands). Bilinear: split the pixel's colour among the 4 canvas
                 pixels around the landing point ("splatting"), then divide by the summed weights.

Images are float32 (h, w, c) in [0, 1]. Each function returns (canvas image, mask), where mask
marks the canvas pixels that received a value.
"""
import numpy as np
from .homography import apply_h, apply_h_w


def sample(img, x, y, interp="bilinear"):
    """Values of img (h, w, c) at float coordinates x, y (1-D arrays). Returns (values, valid)."""
    h, w = img.shape[:2]
    if interp == "nearest":
        xi = np.rint(x).astype(np.int64); yi = np.rint(y).astype(np.int64)
        valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        return img[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)], valid
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    valid = (x0 >= 0) & (y0 >= 0) & (x0 <= w - 2) & (y0 <= h - 2)
    x0 = np.clip(x0, 0, w - 2); y0 = np.clip(y0, 0, h - 2)
    ax = (x - x0)[:, None]; ay = (y - y0)[:, None]
    v = ((1 - ax) * (1 - ay) * img[y0, x0] + ax * (1 - ay) * img[y0, x0 + 1]
         + (1 - ax) * ay * img[y0 + 1, x0] + ax * ay * img[y0 + 1, x0 + 1])
    return v, valid


def footprint_box(H, shape, size):
    """Canvas box (x0, y0, x1, y1) covering the warped frame, clipped to the canvas."""
    h, w = shape
    c, wc = apply_h_w(H, np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float))
    if np.any(wc <= 0):                              # crosses the horizon: search the whole canvas
        return 0, 0, size[0], size[1]
    x0, y0 = np.maximum(np.floor(c.min(0)).astype(int) - 1, 0)
    x1 = min(int(np.ceil(c[:, 0].max())) + 2, size[0]); y1 = min(int(np.ceil(c[:, 1].max())) + 2, size[1])
    return x0, y0, x1, y1


def warp_inverse(img, H, size, interp="bilinear", rows=256):
    """Inverse warping: canvas pixel (x, y) takes the value of img at H^-1 (x, y).
    Computed a block of `rows` canvas rows at a time, to keep memory small."""
    W, Hh = size
    out = np.zeros((Hh, W, img.shape[2]), np.float32); mask = np.zeros((Hh, W), bool)
    x0, y0, x1, y1 = footprint_box(H, img.shape[:2], size)      # only look inside this box
    Hinv = np.linalg.inv(H)
    xs_row = np.arange(x0, x1)
    for r0 in range(y0, y1, rows):
        r1 = min(r0 + rows, y1)
        xs, ys = np.meshgrid(xs_row, np.arange(r0, r1))
        src, w = apply_h_w(Hinv, np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64))
        src = np.nan_to_num(src, nan=-1e9, posinf=-1e9, neginf=-1e9)
        v, valid = sample(img, src[:, 0], src[:, 1], interp)
        valid &= w > 0      # H^-1 (x, y) has w = 1 / (w of the forward map): w > 0 <=> in front
        blk = np.zeros((len(valid), img.shape[2]), np.float32); blk[valid] = v[valid]
        out[r0:r1, x0:x1] = blk.reshape(r1 - r0, x1 - x0, -1)
        mask[r0:r1, x0:x1] = valid.reshape(r1 - r0, x1 - x0)
    return out, mask


def warp_forward(img, H, size, interp="nearest"):
    """Forward warping: source pixel (x, y) goes to H (x, y) on the canvas."""
    W, Hh = size
    h, w, c = img.shape
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    dst, wf = apply_h_w(H, np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64))
    front = wf > 0                                   # points behind the camera are not drawn
    dst = np.where(front[:, None], np.nan_to_num(dst), -1e9)
    col = img.reshape(-1, c)
    acc = np.zeros((Hh * W, c), np.float32); wsum = np.zeros(Hh * W, np.float32)
    if interp == "nearest":
        xi = np.rint(dst[:, 0]).astype(np.int64); yi = np.rint(dst[:, 1]).astype(np.int64)
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < Hh)
        idx = yi[ok] * W + xi[ok]
        np.add.at(acc, idx, col[ok]); np.add.at(wsum, idx, 1.0)   # overlaps are averaged
    else:
        x0 = np.floor(dst[:, 0]).astype(np.int64); y0 = np.floor(dst[:, 1]).astype(np.int64)
        ax = dst[:, 0] - x0; ay = dst[:, 1] - y0
        for dx, dy, wt in ((0, 0, (1 - ax) * (1 - ay)), (1, 0, ax * (1 - ay)),
                           (0, 1, (1 - ax) * ay), (1, 1, ax * ay)):
            xi, yi = x0 + dx, y0 + dy
            ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < Hh)
            idx = yi[ok] * W + xi[ok]
            np.add.at(acc, idx, col[ok] * wt[ok, None]); np.add.at(wsum, idx, wt[ok])
    mask = wsum > 0
    acc[mask] /= wsum[mask, None]
    return acc.reshape(Hh, W, c).astype(np.float32), mask.reshape(Hh, W)
