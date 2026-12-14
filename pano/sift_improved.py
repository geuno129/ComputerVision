"""SIFT with the E1b improvements, each behind its own switch. NumPy only.

The lecture versions (sift_detect.py, sift_desc.py) are left untouched. With every switch off,
this file gives the same key-points and descriptors as the lecture version (checked by
tests/check_e1b.py), so each improvement can be added, and removed, one at a time.

All five improvements are beyond the lecture; the source of each is
  D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 60(2), 2004.

  scale_window   (1) descriptor and orientation windows grow with the key-point's scale:
                     sample spacing 0.75 sigma, so a cell is 3 sigma wide (Lowe sec. 6.1).
                     Lecture version: 16 x 16 pixels of the octave image whatever the level.
  ori_refine     (2) orientation histogram weighted by a Gaussian of 1.5 sigma, peak position
                     interpolated with a parabola through the 3 bins, and every other local peak
                     within 80% of the highest gives an extra key-point (Lowe sec. 5).
  desc_interp    (3) descriptor samples weighted by a Gaussian of half the window width, and each
                     sample's magnitude shared among the 2 x 2 x 2 nearest (cell x, cell y,
                     orientation) bins (trilinear interpolation) instead of one (Lowe sec. 6.1).
  subpixel_edge  (4) extremum position refined to sub-pixel/sub-scale by fitting a quadratic
                     (Taylor expansion of the DoG, offset = -H^-1 g), the contrast test applied to
                     the interpolated value, and points on edges removed by the ratio of principal
                     curvatures tr(H)^2 / det(H) < (r+1)^2 / r with r = 10 (Lowe sec. 4, 4.1).
  clamp          (5) after normalizing, values above 0.2 are clipped and the vector normalized
                     again, so a few large gradients cannot dominate (Lowe sec. 6.1).
"""
import numpy as np
from .sift_detect import build_scale_space, _extrema_26
from .sift_desc import bilinear, PATCH, CELLS, ORI_BINS, DESC_BINS

ALL = ("scale_window", "ori_refine", "desc_interp", "subpixel_edge", "clamp")


# ---------------- detection ----------------

def _refine(dogs, i, y, x, contrast, edge_r, max_iter=5):
    """(4) Quadratic fit around a DoG extremum. Returns (x, y, level, value) or None if rejected."""
    n_lv = len(dogs); h, w = dogs[0].shape
    for _ in range(max_iter):
        if not (1 <= i < n_lv - 1 and 1 <= y < h - 1 and 1 <= x < w - 1):
            return None
        D0, D1, D2 = dogs[i - 1], dogs[i], dogs[i + 1]
        g = 0.5 * np.array([D1[y, x + 1] - D1[y, x - 1], D1[y + 1, x] - D1[y - 1, x], D2[y, x] - D0[y, x]])
        dxx = D1[y, x + 1] + D1[y, x - 1] - 2 * D1[y, x]
        dyy = D1[y + 1, x] + D1[y - 1, x] - 2 * D1[y, x]
        dss = D2[y, x] + D0[y, x] - 2 * D1[y, x]
        dxy = 0.25 * (D1[y + 1, x + 1] - D1[y + 1, x - 1] - D1[y - 1, x + 1] + D1[y - 1, x - 1])
        dxs = 0.25 * (D2[y, x + 1] - D2[y, x - 1] - D0[y, x + 1] + D0[y, x - 1])
        dys = 0.25 * (D2[y + 1, x] - D2[y - 1, x] - D0[y + 1, x] + D0[y - 1, x])
        Hm = np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])
        try:
            off = -np.linalg.solve(Hm, g)
        except np.linalg.LinAlgError:
            return None
        if np.all(np.abs(off) < 0.5):
            val = D1[y, x] + 0.5 * g @ off
            if abs(val) < contrast:
                return None
            tr, det = dxx + dyy, dxx * dyy - dxy * dxy
            if det <= 0 or tr * tr / det >= (edge_r + 1) ** 2 / edge_r:
                return None
            return x + off[0], y + off[1], i + off[2], val
        x += int(np.round(off[0])); y += int(np.round(off[1])); i += int(np.round(off[2]))
    return None


def detect(gray, opts=(), n_octaves=4, s=3, sigma0=1.6, contrast=0.03, border=8, edge_r=10.0):
    """Key-points like sift_detect.detect_sift; with 'subpixel_edge' the positions and levels are
    refined and edge points removed. Returns (kp dict, G, D, sigmas)."""
    G, D, sigmas = build_scale_space(gray, n_octaves, s, sigma0)
    k = 2.0 ** (1.0 / s)
    out = {key: [] for key in ("xy", "octave", "level", "xy_oct", "sigma_oct")}
    for o, dogs in enumerate(D):
        for i in range(1, len(dogs) - 1):
            ext = _extrema_26(dogs[i - 1], dogs[i], dogs[i + 1])
            ext &= np.abs(dogs[i]) > (contrast * 0.5 if "subpixel_edge" in opts else contrast)
            ext[:border, :] = ext[-border:, :] = False
            ext[:, :border] = ext[:, -border:] = False
            ys, xs = np.nonzero(ext)
            for x, y in zip(xs, ys):
                if "subpixel_edge" in opts:
                    r = _refine(dogs, i, int(y), int(x), contrast, edge_r)
                    if r is None:
                        continue
                    fx, fy, fl, _ = r
                else:
                    fx, fy, fl = float(x), float(y), float(i)
                if not (border <= fx < dogs[0].shape[1] - border and border <= fy < dogs[0].shape[0] - border):
                    continue
                out["xy_oct"].append((fx, fy)); out["xy"].append((fx * 2 ** o, fy * 2 ** o))
                out["octave"].append(o); out["level"].append(fl)
                out["sigma_oct"].append(sigma0 * k ** fl)
    kp = {key: np.asarray(v, float) for key, v in out.items()}
    if len(kp["xy"]) == 0:
        kp["xy"] = np.zeros((0, 2)); kp["xy_oct"] = np.zeros((0, 2))
    if "subpixel_edge" in opts and len(kp["xy"]):              # one key-point per refined position
        key = np.round(np.c_[kp["xy"], kp["level"] + 10 * kp["octave"]], 3)
        _, first = np.unique(key, axis=0, return_index=True)
        first = np.sort(first)
        kp = {k2: v[first] for k2, v in kp.items()}
    return kp, G, D, sigmas


# ---------------- description ----------------

def _sample(img, xy, theta, spacing, size):
    c = (np.arange(size) - (size - 1) / 2.0)
    u, v = np.meshgrid(c, c)
    sp = np.asarray(spacing, float).reshape(-1, 1, 1)
    ct = np.cos(theta)[:, None, None]; st = np.sin(theta)[:, None, None]
    X = xy[:, 0, None, None] + sp * (u * ct - v * st)
    Y = xy[:, 1, None, None] + sp * (u * st + v * ct)
    return bilinear(img, X, Y), u, v


def _grad(p, spacing):
    sp = np.asarray(spacing, float).reshape(-1, 1, 1)
    gx = (p[:, 1:-1, 2:] - p[:, 1:-1, :-2]) / (2.0 * sp)
    gy = (p[:, 2:, 1:-1] - p[:, :-2, 1:-1]) / (2.0 * sp)
    mag, ori = np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), 2 * np.pi)
    bad = ~np.isfinite(mag) | ~np.isfinite(ori)
    return np.where(bad, 0.0, mag), np.where(bad, 0.0, ori)


def orientations(img, xy, sigma, spacing, opts):
    """Steps 1-2 of the lecture descriptor. Returns (index into xy, theta) - with 'ori_refine'
    one key-point can get several orientations."""
    n = len(xy)
    p, u, v = _sample(img, xy, np.zeros(n), spacing, PATCH + 2)
    mag, ori = _grad(p, spacing)
    if "ori_refine" in opts:                                      # Gaussian of 1.5 sigma, in pixels
        r2 = (u[1:-1, 1:-1] ** 2 + v[1:-1, 1:-1] ** 2)[None] * np.asarray(spacing, float).reshape(-1, 1, 1) ** 2
        mag = mag * np.exp(-r2 / (2 * (1.5 * np.asarray(sigma, float).reshape(-1, 1, 1)) ** 2))
    b = np.minimum((ori / (2 * np.pi) * ORI_BINS).astype(int), ORI_BINS - 1)
    hist = np.zeros((n, ORI_BINS))
    np.add.at(hist, (np.repeat(np.arange(n), b[0].size), b.reshape(n, -1).ravel()), mag.reshape(n, -1).ravel())
    bw = 2 * np.pi / ORI_BINS
    if "ori_refine" not in opts:
        return np.arange(n), (hist.argmax(1) + 0.5) * bw
    idx, th = [], []
    left, right = np.roll(hist, 1, 1), np.roll(hist, -1, 1)
    peak = (hist > left) & (hist > right) & (hist >= 0.8 * hist.max(1, keepdims=True)) & (hist > 0)
    for kk, bb in zip(*np.nonzero(peak)):
        l, c, r = left[kk, bb], hist[kk, bb], right[kk, bb]
        dd = l - 2 * c + r
        off = 0.5 * (l - r) / dd if dd != 0 else 0.0               # parabola through 3 bins
        idx.append(kk); th.append(((bb + 0.5 + off) * bw) % (2 * np.pi))
    return np.asarray(idx, int), np.asarray(th, float)


def describe(img, xy, sigma, opts=()):
    """128-D descriptors. xy (N, 2) and sigma (N,) in the pixels of `img`.
    Returns (desc (K, 128), index into xy (K,))."""
    xy = np.asarray(xy, float).reshape(-1, 2); sigma = np.asarray(sigma, float).reshape(-1)
    if len(xy) == 0:
        return np.zeros((0, 128), np.float32), np.zeros(0, int)
    spacing = 0.75 * sigma if "scale_window" in opts else np.ones(len(xy))
    oi, theta = orientations(img, xy, sigma, spacing, opts)
    if len(oi) == 0:
        return np.zeros((0, 128), np.float32), np.zeros(0, int)
    xy2, sp2 = xy[oi], spacing[oi]
    p, u, v = _sample(img, xy2, theta, sp2, PATCH + 2)
    ok = ~np.isnan(p).reshape(len(p), -1).any(1)
    p, oi, theta, sp2 = p[ok], oi[ok], theta[ok], sp2[ok]
    K = len(p)
    if K == 0:
        return np.zeros((0, 128), np.float32), oi
    mag, ori = _grad(p, sp2)
    nb = CELLS * CELLS * DESC_BINS
    desc = np.zeros((K, nb))
    rows = np.repeat(np.arange(K), PATCH * PATCH)
    if "desc_interp" in opts:
        uu, vv = u[1:-1, 1:-1], v[1:-1, 1:-1]                      # sample offsets from the centre
        mag = mag * np.exp(-(uu ** 2 + vv ** 2) / (2 * (PATCH / 2.0) ** 2))[None]
        cx = (uu + PATCH / 2.0) / (PATCH / CELLS) - 0.5            # continuous cell coordinates
        cy = (vv + PATCH / 2.0) / (PATCH / CELLS) - 0.5
        co = ori / (2 * np.pi) * DESC_BINS - 0.5                   # continuous orientation bin
        x0, y0 = np.floor(cx).astype(int), np.floor(cy).astype(int); fx, fy = cx - x0, cy - y0
        o0 = np.floor(co).astype(int); fo = co - o0
        for dx, wx in ((0, 1 - fx), (1, fx)):
            for dy, wy in ((0, 1 - fy), (1, fy)):
                xi, yi = x0 + dx, y0 + dy
                inside = (xi >= 0) & (xi < CELLS) & (yi >= 0) & (yi < CELLS)
                for do, wo_sign in ((0, 0), (1, 1)):
                    wo = (1 - fo) if do == 0 else fo
                    oo = np.mod(o0 + do, DESC_BINS)
                    wgt = mag * (wx * wy * inside)[None] * wo
                    bin_ = ((np.clip(yi, 0, CELLS - 1) * CELLS + np.clip(xi, 0, CELLS - 1))[None] * DESC_BINS + oo)
                    np.add.at(desc, (rows, bin_.reshape(K, -1).ravel()), wgt.reshape(K, -1).ravel())
    else:
        ob = np.minimum((ori / (2 * np.pi) * DESC_BINS).astype(int), DESC_BINS - 1)
        cell = np.arange(PATCH) // (PATCH // CELLS)
        cell_id = cell[:, None] * CELLS + cell[None, :]
        idx = (cell_id[None] * DESC_BINS + ob).reshape(K, -1)
        np.add.at(desc, (rows, idx.ravel()), mag.reshape(K, -1).ravel())
    desc /= np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-12)
    if "clamp" in opts:
        desc = np.minimum(desc, 0.2)
        desc /= np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-12)
    return desc.astype(np.float32), oi


def features(gray, opts=()):
    """Detect + describe. Returns (xy in input pixels, desc)."""
    kp, G, _, sigmas = detect(gray, opts)
    xy_all, d_all = [], []
    if len(kp["xy"]) == 0:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    lv_img = np.clip(np.round(kp["level"]).astype(int), 0, len(sigmas) - 1)   # nearest Gaussian image
    for o in np.unique(kp["octave"]).astype(int):
        for lv in np.unique(lv_img[kp["octave"] == o]):
            sel = np.nonzero((kp["octave"] == o) & (lv_img == lv))[0]
            d, oi = describe(G[o][lv], kp["xy_oct"][sel], kp["sigma_oct"][sel], opts)
            xy_all.append(kp["xy"][sel[oi]]); d_all.append(d)
    return np.concatenate(xy_all), np.concatenate(d_all)
