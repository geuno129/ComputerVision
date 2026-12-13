"""Harris corner detector (Lecture 6, slides 53-60), NumPy only.

The five steps of the lecture, one per block below:
  1. partial derivatives Ix, Iy per pixel (Sobel)
  2. second moment matrix M at each pixel, using the window weights w (Gaussian)
  3. response R = det(M) - alpha * trace(M)^2
  4. thresholding R
  5. non-maximum suppression (local maxima only)
Harris works at one fixed scale (the window size set by sigma_i): it is invariant to translation
and rotation but not to scale, which is what E1a tests.
"""
import numpy as np
from .filters import sobel, gaussian_blur, max_filter


def harris_response(gray, sigma_i=1.5, alpha=0.05):
    """Harris response map R for a float grayscale image."""
    # 1. derivatives
    Ix, Iy = sobel(gray)
    # 2. M = sum_w [[Ix^2, IxIy], [IxIy, Iy^2]] with Gaussian weights w (sigma_i = window size)
    Sxx = gaussian_blur(Ix * Ix, sigma_i)
    Syy = gaussian_blur(Iy * Iy, sigma_i)
    Sxy = gaussian_blur(Ix * Iy, sigma_i)
    # 3. R = det(M) - alpha * trace(M)^2 = l1*l2 - alpha*(l1 + l2)^2, without computing eigenvalues
    det = Sxx * Syy - Sxy * Sxy
    tr = Sxx + Syy
    return det - alpha * tr * tr


def detect_harris(gray, sigma_i=1.5, alpha=0.05, rel_thresh=0.01, nms_radius=3, border=10):
    """Harris key-points.

    gray        : 2-D float image in [0, 1]
    sigma_i     : Gaussian window of M (the fixed scale of the detector)
    alpha       : 0.04-0.06 in the lecture
    rel_thresh  : keep R > rel_thresh * max(R)   (step 4)
    nms_radius  : a key-point must be the maximum of its (2r+1)x(2r+1) neighbourhood (step 5)
    border      : drop points this close to the image edge (their windows run off the image)

    Returns xy (N, 2) float array of (x, y) positions, strongest first, and their responses (N,).
    """
    R = harris_response(gray, sigma_i, alpha)
    # 4. thresholding
    keep = R > rel_thresh * R.max()
    # 5. non-maximum suppression: equal to the local maximum
    keep &= R == max_filter(R, nms_radius)
    keep[:border, :] = keep[-border:, :] = False
    keep[:, :border] = keep[:, -border:] = False
    ys, xs = np.nonzero(keep)
    resp = R[ys, xs]
    order = np.argsort(-resp)
    xy = np.stack([xs[order], ys[order]], axis=1).astype(np.float64)
    return xy, resp[order]
