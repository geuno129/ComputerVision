"""Homography estimation: DLT inside RANSAC (Lecture 7). NumPy only.

H maps a point of the FIRST frame to the SECOND frame:  [x', y', 1]^T ~ H [x, y, 1]^T
(the same direction as the check-point JSON: (x, y) in frame_000, (x', y') in frame_001).

  dlt()               Lecture 7, slides 40-41: two rows of A per match, A is 2n x 9,
                      h = eigenvector of A^T A with the smallest eigenvalue
  ransac()            Lecture 7, slides 44-64: sample 4 matches, compute H, count inliers
                      (distance of H p to its match < tau), keep the H with the most inliers
  normalize_points()  [beyond the lecture] project hint 1 (Hartley 1997): pixel coordinates in
                      the hundreds make the columns of A differ in scale by ~10^5, which makes
                      A^T A badly conditioned; moving the points to mean 0 and mean distance
                      sqrt(2) fixes that
  refit               [beyond the lecture] project hint 2: the 4 matches RANSAC chose are the
                      best sample, not the best homography; the final H is the DLT on all inliers
"""
import numpy as np


def to_h(xy):
    """(N, 2) -> (N, 3) homogeneous coordinates."""
    return np.c_[xy, np.ones(len(xy))]


def apply_h(H, xy):
    """Map points (N, 2) with H: multiply, then divide by the third coordinate."""
    p = to_h(np.asarray(xy, np.float64)) @ H.T
    return p[:, :2] / p[:, 2:3]


def apply_h_w(H, xy):
    """Like apply_h, but also returns w, the third coordinate before the division.
    w <= 0 means the point is behind the camera of the target frame (it crossed the horizon
    of the plane) and must not be drawn. [beyond the lecture] Hartley & Zisserman, Multiple
    View Geometry, 2nd ed., sec. 21 (oriented projective geometry, "cheirality")."""
    p = to_h(np.asarray(xy, np.float64)) @ H.T
    w = p[:, 2]
    with np.errstate(all="ignore"):
        return p[:, :2] / w[:, None], w


def normalize_points(xy):
    """Similarity T with T xy having mean 0 and mean distance sqrt(2) from the origin."""
    c = xy.mean(axis=0)
    d = np.linalg.norm(xy - c, axis=1).mean()
    s = np.sqrt(2) / max(d, 1e-12)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def dlt(p, q, normalize=True):
    """Homography from n >= 4 matches p -> q (each (n, 2)), by the lecture's A h = 0."""
    p = np.asarray(p, np.float64); q = np.asarray(q, np.float64)
    if normalize:
        Tp, Tq = normalize_points(p), normalize_points(q)
        p, q = apply_h(Tp, p), apply_h(Tq, q)
    x, y = p[:, 0], p[:, 1]; xp, yp = q[:, 0], q[:, 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    # the two rows per match, exactly as on slide 41
    A = np.empty((2 * len(p), 9))
    A[0::2] = np.stack([x, y, o, z, z, z, -xp * x, -xp * y, -xp], 1)
    A[1::2] = np.stack([z, z, z, x, y, o, -yp * x, -yp * y, -yp], 1)
    # h = eigenvector of A^T A with the smallest eigenvalue (eigh sorts eigenvalues ascending)
    w, V = np.linalg.eigh(A.T @ A)
    H = V[:, 0].reshape(3, 3)
    if normalize:
        H = np.linalg.inv(Tq) @ H @ Tp      # undo the normalization: q = Tq^-1 H~ Tp p
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]                     # 8 degrees of freedom: fix h22 = 1
    return H


def transfer_error(H, p, q):
    """Distance in pixels between H p and q, for each match."""
    with np.errstate(all="ignore"):
        d = np.linalg.norm(apply_h(H, p) - q, axis=1)
    return np.where(np.isfinite(d), d, np.inf)


def iterations_needed(inlier_ratio, sample=4, confidence=0.99):
    """[beyond the lecture] Fischler & Bolles 1981: rounds needed so that, with probability
    `confidence`, at least one sample of `sample` matches is all inliers:
        N = log(1 - p) / log(1 - w^s)."""
    w = float(inlier_ratio)
    if w <= 0:
        return np.inf
    if w >= 1:
        return 1
    return int(np.ceil(np.log(1 - confidence) / np.log(1 - w ** sample)))


def ransac(p, q, iters=500, tau=3.0, refit=True, normalize=True, seed=0):
    """RANSAC homography from matches p -> q.

    iters     : number of rounds (E4: 20 / 100 / 500)
    tau       : inlier threshold in pixels (E4: 1 / 3 / 10)
    refit     : True -> final H is the DLT on all inliers; False -> the best 4-point H (E3)
    normalize : coordinate normalization in every DLT (E3)
    seed      : random seed, so every run can be reproduced (E4 uses seeds 0..9)

    Returns H (3x3), inlier mask (n,), and info (dict).
    """
    p = np.asarray(p, np.float64); q = np.asarray(q, np.float64)
    n = len(p)
    if n < 4:
        raise ValueError(f"need at least 4 matches, got {n}")
    rng = np.random.default_rng(seed)
    best_inl, best_H, best_count, best_round = None, None, -1, -1
    for r in range(iters):
        idx = rng.choice(n, 4, replace=False)          # 1. four random matches
        H = dlt(p[idx], q[idx], normalize)             # 2. H from those four
        if not np.all(np.isfinite(H)):
            continue
        inl = transfer_error(H, p, q) < tau            # 3. score: inliers within tau
        c = int(inl.sum())
        if c > best_count:                             # 4. keep the H with the most inliers
            best_inl, best_H, best_count, best_round = inl, H, c, r
    H_final = dlt(p[best_inl], q[best_inl], normalize) if (refit and best_count >= 4) else best_H
    inl_final = transfer_error(H_final, p, q) < tau
    info = {
        "matches": n, "inliers": int(inl_final.sum()), "inlier_ratio": float(inl_final.mean()),
        "inliers_best_sample": best_count, "found_at_round": best_round,
        "iters": iters, "tau": tau, "refit": refit, "normalize": normalize, "seed": seed,
        "iters_needed_p99": iterations_needed(best_count / n),
    }
    return H_final, inl_final, info
