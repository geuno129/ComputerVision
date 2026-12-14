"""SIFT descriptor, exactly as in Lecture 6 (slides 86-91). NumPy only.

  1. take a 16x16 window around the key-point in the Gaussian-smoothed image at its scale,
     and compute the gradient orientation of each pixel
  2. magnitude histogram with 36 bins of 10 deg -> its peak is the dominant orientation
  3. rotate so the peak goes to 0 deg (the window is turned to that orientation)
  4. 4x4 sub-regions, each an 8-bin (45 deg) magnitude histogram
  5. concatenate (16 x 8 = 128) and normalize to unit length, f / |f|

This is the baseline for E1b: no Gaussian weighting, hard binning, one orientation per
key-point, and a window of 16x16 pixels of the given image (`spacing` = 1). Improvements are
added in E1b, one at a time, each behind its own option.
"""
import numpy as np

PATCH = 16          # window size in samples
CELLS = 4           # 4x4 sub-regions of 4x4 samples
ORI_BINS = 36       # 10 deg each
DESC_BINS = 8       # 45 deg each


def bilinear(img, x, y):
    """Bilinear interpolation (Lecture 3) of `img` at float coordinates x, y (any shape).
    Pixel values sit at integer coordinates. Points outside the image return NaN."""
    h, w = img.shape
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    ax = x - x0; ay = y - y0
    inside = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < w) & (y0 + 1 < h)
    x0c = np.clip(x0, 0, w - 2); y0c = np.clip(y0, 0, h - 2)
    v = ((1 - ax) * (1 - ay) * img[y0c, x0c] + ax * (1 - ay) * img[y0c, x0c + 1]
         + (1 - ax) * ay * img[y0c + 1, x0c] + ax * ay * img[y0c + 1, x0c + 1])
    return np.where(inside, v, np.nan)


def sample_patches(img, xy, theta, spacing=1.0, size=PATCH + 2):
    """Sample a size x size grid around each key-point, turned by theta (radians).
    Grid point (u, v), centred on the key-point, goes to
        x = cx + spacing * (u cos t - v sin t),   y = cy + spacing * (u sin t + v cos t),
    so the patch's +u axis points along theta. Returns (N, size, size)."""
    c = (np.arange(size) - (size - 1) / 2.0) * spacing
    u, v = np.meshgrid(c, c)                                   # (size, size), v = rows
    ct = np.cos(theta)[:, None, None]; st = np.sin(theta)[:, None, None]
    X = xy[:, 0, None, None] + u * ct - v * st
    Y = xy[:, 1, None, None] + u * st + v * ct
    return bilinear(img, X, Y)


def patch_gradients(p):
    """Central differences [-1 0 1]/2 (Lecture 5, h = 2) inside each patch: the 18x18 sample
    gives gradients on its inner 16x16. Returns magnitude and orientation in [0, 2pi)."""
    gx = (p[:, 1:-1, 2:] - p[:, 1:-1, :-2]) / 2.0
    gy = (p[:, 2:, 1:-1] - p[:, :-2, 1:-1]) / 2.0
    return np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), 2 * np.pi)


def dominant_orientation(img, xy, spacing=1.0):
    """Steps 1-2: 36-bin magnitude histogram of the axis-aligned 16x16 window; the centre of the
    highest bin is the dominant orientation (radians). Also returns the histograms."""
    p = sample_patches(img, xy, np.zeros(len(xy)), spacing)
    mag, ori = patch_gradients(p)
    # samples outside the image are NaN: they add nothing to the histogram (fix 12/14: a key-point
    # near the border made the bin index NaN -> crash; Harris never hit it, its border is 10 px)
    out = ~np.isfinite(mag) | ~np.isfinite(ori)
    mag = np.where(out, 0.0, mag); ori = np.where(out, 0.0, ori)
    b = np.minimum((ori / (2 * np.pi) * ORI_BINS).astype(int), ORI_BINS - 1)
    hist = np.zeros((len(xy), ORI_BINS))
    np.add.at(hist, (np.repeat(np.arange(len(xy)), b[0].size), b.reshape(len(xy), -1).ravel()),
              mag.reshape(len(xy), -1).ravel())
    peak = hist.argmax(axis=1)
    return (peak + 0.5) * (2 * np.pi / ORI_BINS), hist


def describe_sift(img, xy, spacing=1.0):
    """128-D SIFT descriptors of the key-points xy (N, 2) in `img` (Gaussian-smoothed at their scale).

    Returns (desc (K, 128) float32, keep (K,) indices into xy, theta (K,)). Key-points whose
    window runs off the image are dropped.
    """
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if len(xy) == 0:
        return np.zeros((0, 128), np.float32), np.zeros(0, int), np.zeros(0)
    theta, _ = dominant_orientation(img, xy, spacing)
    # step 3: sample the window turned to theta; gradients measured in the turned window are
    # already relative to theta (the peak is shifted to the origin)
    p = sample_patches(img, xy, theta, spacing)
    ok = ~np.isnan(p).reshape(len(xy), -1).any(axis=1)
    p, xy_idx, theta = p[ok], np.nonzero(ok)[0], theta[ok]
    if len(p) == 0:                                                # every window ran off the image
        return np.zeros((0, 128), np.float32), xy_idx, theta
    mag, ori = patch_gradients(p)                                  # (K, 16, 16)
    # step 4: 4x4 cells, 8 orientation bins of 45 deg each, magnitude-weighted (hard binning)
    K = len(p)
    ob = np.minimum((ori / (2 * np.pi) * DESC_BINS).astype(int), DESC_BINS - 1)
    cell = np.arange(PATCH) // (PATCH // CELLS)                    # 0,0,0,0,1,1,1,1,...
    cell_id = cell[:, None] * CELLS + cell[None, :]                # (16, 16) cell index 0..15
    idx = (cell_id[None] * DESC_BINS + ob).reshape(K, -1)          # bin index 0..127
    desc = np.zeros((K, CELLS * CELLS * DESC_BINS))
    np.add.at(desc, (np.repeat(np.arange(K), PATCH * PATCH), idx.ravel()), mag.reshape(K, -1).ravel())
    # step 5: unit length
    n = np.linalg.norm(desc, axis=1, keepdims=True)
    desc = desc / np.maximum(n, 1e-12)
    return desc.astype(np.float32), xy_idx, theta
