"""SIFT key-point detector (Lecture 6, slides 72-78), NumPy only.

  1. Gaussian scale space: within an octave, blur the image by sigma, k sigma, k^2 sigma, ...
     (k = 2^(1/s), s + 3 images per octave)
  2. octaves: the image at 2 sigma is downsampled by 2 to start the next octave
  3. difference of Gaussians: DoG_i = G_{i+1} - G_i, an approximation of the Laplacian of Gaussian
  4. key-points: DoG values larger (or smaller) than all 26 neighbours
     (8 in the same scale, 9 in the scale above, 9 in the scale below)
  5. contrast threshold: drop extrema with |DoG| below `contrast` (required by the project; the
     value 0.03 for images in [0, 1] is from Lowe 2004, sec. 4)

Baseline, as in the lecture: no sub-pixel refinement, no edge-response test, no initial
upsampling. Those are E1b improvements, added one at a time behind their own options.

Each key-point keeps its octave and level, so the descriptor can be taken in the Gaussian image
"at the scale of the key-point" (Lecture 6, slide 87).
"""
import numpy as np
from .filters import gaussian_blur


def build_scale_space(gray, n_octaves=4, s=3, sigma0=1.6, sigma_in=0.5):
    """Gaussian images G[o][i] (o: octave, i: 0..s+2) and DoG images D[o][i] (i: 0..s+1).

    sigma_in : blur already in the input image (Lowe 2004 assumes 0.5)
    Returns (G, D, sigmas) where sigmas[i] = sigma0 * k^i is the blur of G[o][i] in that octave's pixels.
    """
    k = 2.0 ** (1.0 / s)
    sigmas = [sigma0 * k ** i for i in range(s + 3)]
    G, D = [], []
    base = gaussian_blur(gray, np.sqrt(max(sigma0 ** 2 - sigma_in ** 2, 0.01)))
    for o in range(n_octaves):
        if min(base.shape) < 16:
            break
        g = [base]
        for i in range(1, s + 3):
            # blur the previous image by the extra amount: sigma_i^2 = sigma_{i-1}^2 + d^2
            d = np.sqrt(sigmas[i] ** 2 - sigmas[i - 1] ** 2)
            g.append(gaussian_blur(g[-1], d))
        G.append(g)
        D.append([g[i + 1] - g[i] for i in range(s + 2)])
        base = g[s][::2, ::2]          # blur 2*sigma0, downsampled by 2 -> blur sigma0 in the new grid
    return G, D, sigmas


def _extrema_26(below, mid, above):
    """True where `mid` is strictly greater (or strictly smaller) than all 26 neighbours."""
    c = mid[1:-1, 1:-1]
    is_max = np.ones_like(c, bool); is_min = np.ones_like(c, bool)
    for layer, skip_centre in ((below, False), (mid, True), (above, False)):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if skip_centre and dy == 0 and dx == 0:
                    continue
                nb = layer[1 + dy:layer.shape[0] - 1 + dy, 1 + dx:layer.shape[1] - 1 + dx]
                is_max &= c > nb
                is_min &= c < nb
    out = np.zeros_like(mid, bool)
    out[1:-1, 1:-1] = is_max | is_min
    return out


def detect_sift(gray, n_octaves=4, s=3, sigma0=1.6, contrast=0.03, border=8):
    """SIFT key-points.

    Returns a dict of arrays, one entry per key-point:
      xy      (N, 2) position in the input image (x, y)
      octave  (N,)   octave index
      level   (N,)   index i of the Gaussian image G[o][i] the key-point was found at
      xy_oct  (N, 2) position in that octave's pixels
      sigma   (N,)   scale in input-image pixels: sigma0 * k^level * 2^octave
      dog     (N,)   DoG value
    and the scale space (G, D) for the descriptor.
    """
    G, D, sigmas = build_scale_space(gray, n_octaves, s, sigma0)
    out = {k: [] for k in ("xy", "octave", "level", "xy_oct", "sigma", "dog")}
    for o, dogs in enumerate(D):
        for i in range(1, len(dogs) - 1):              # need a scale above and below
            ext = _extrema_26(dogs[i - 1], dogs[i], dogs[i + 1])
            ext &= np.abs(dogs[i]) > contrast
            ext[:border, :] = ext[-border:, :] = False
            ext[:, :border] = ext[:, -border:] = False
            ys, xs = np.nonzero(ext)
            scale = 2.0 ** o
            out["xy_oct"].append(np.c_[xs, ys].astype(float))
            out["xy"].append(np.c_[xs, ys] * scale)
            out["octave"].append(np.full(len(xs), o))
            out["level"].append(np.full(len(xs), i))
            out["sigma"].append(np.full(len(xs), sigmas[i] * scale))
            out["dog"].append(dogs[i][ys, xs])
    kp = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}
    if len(kp["xy"]) == 0:
        kp["xy"] = np.zeros((0, 2)); kp["xy_oct"] = np.zeros((0, 2))
    return kp, G, D
