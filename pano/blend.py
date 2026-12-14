"""Blending the overlap with an alpha map (Lecture 7, slide 36). NumPy only.

    result = alpha * I1 + (1 - alpha) * I2

I1 is what is already on the panorama, I2 the frame being added. In each row of the overlap,
alpha falls linearly from 1 to 0 across a band of width `band` px centred at the middle of the
overlap (the project's E6 definition), on the side facing I2:
    band = 0       hard seam: each pixel from one frame only
    band = 10, 50, 200
    band = 'full'  the band is the whole overlap of that row (as in class)
"""
import numpy as np


def alpha_map(mask1, mask2, band):
    """alpha (weight of I1) on the overlap of mask1 and mask2, row by row."""
    H, W = mask1.shape
    ov = mask1 & mask2
    alpha = mask1.astype(np.float32)               # I1 only -> 1, I2 only -> 0
    if not ov.any():
        return alpha
    xs = np.arange(W)
    # which side is I2 on? compare the mean column of each image's own pixels
    c1 = xs[None, :].repeat(H, 0)[mask1 & ~mask2].mean() if (mask1 & ~mask2).any() else xs.mean()
    c2 = xs[None, :].repeat(H, 0)[mask2 & ~mask1].mean() if (mask2 & ~mask1).any() else xs.mean()
    sign = 1.0 if c2 >= c1 else -1.0               # +1: I2 lies to the right
    rows = np.nonzero(ov.any(1))[0]
    for y in rows:
        cols = np.nonzero(ov[y])[0]
        x0, x1 = cols.min(), cols.max()
        mid = 0.5 * (x0 + x1)
        b = (x1 - x0 + 1) if band == "full" else float(band)
        t = sign * (cols - mid)                    # distance into I2's side
        if b <= 0:
            a = (t < 0).astype(np.float32)
        else:
            a = np.clip(0.5 - t / b, 0.0, 1.0)
        alpha[y, cols] = a
    return alpha


def blend_alpha(I1, mask1, I2, mask2, band="full"):
    """Add I2 onto the panorama I1. Returns the new panorama, its mask and the alpha map used."""
    alpha = alpha_map(mask1, mask2, band)
    out = alpha[..., None] * I1 + (1 - alpha[..., None]) * I2
    m = mask1 | mask2
    out[~m] = 0
    return out.astype(np.float32), m, alpha
