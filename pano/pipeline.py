"""The whole pipeline, step by step, using one function per step from the other modules."""
import glob, os
import numpy as np
import cv2
from .filters import load_gray, gaussian_blur
from .harris import detect_harris
from .sift_desc import describe_sift
from .sift_detect import detect_sift
from .match import match_ratio
from .homography import ransac
from .chain import chain_homographies, reference_index, canvas_for
from .warp import warp_inverse, warp_forward
from .blend import blend_alpha


def load_frames(folder):
    """Colour frames (float32, [0, 1], BGR) and their grayscale versions, in file order."""
    files = sorted(glob.glob(os.path.join(folder, "frame_*.jpg")) + glob.glob(os.path.join(folder, "frame_*.png")))
    if not files:
        raise FileNotFoundError(f"no frame_*.jpg in {folder}")
    color = [cv2.imread(f).astype(np.float32) / 255.0 for f in files]
    gray = [load_gray(f) for f in files]
    return files, color, gray


def features(gray, detector="harris", desc_sigma=1.5):
    """Key-points + descriptors of one frame. Returns (xy (N, 2), desc (N, 128))."""
    if detector == "harris":
        xy, _ = detect_harris(gray)
        d, keep, _ = describe_sift(gaussian_blur(gray, desc_sigma), xy)
        return xy[keep], d
    if detector == "sift":
        kp, G, _ = detect_sift(gray)
        return describe_sift_keypoints(kp, G)
    raise ValueError(f"unknown detector {detector}")


def describe_sift_keypoints(kp, G):
    """Descriptors for SIFT key-points: each one is described in the Gaussian image G[octave][level]
    it was found in, with a 16 x 16 window of that octave's pixels (Lecture 6, slide 87).
    Returns (xy in input-image pixels, desc)."""
    xy_all, d_all = [], []
    for o in np.unique(kp["octave"]).astype(int):
        for lv in np.unique(kp["level"][kp["octave"] == o]).astype(int):
            sel = np.nonzero((kp["octave"] == o) & (kp["level"] == lv))[0]
            d, keep, _ = describe_sift(G[o][lv], kp["xy_oct"][sel])
            xy_all.append(kp["xy"][sel[keep]]); d_all.append(d)
    if not xy_all:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    return np.concatenate(xy_all), np.concatenate(d_all)


def pairwise_homographies(gray, detector="harris", ratio=0.75, iters=500, tau=3.0,
                          refit=True, normalize=True, seed=0):
    """H for every adjacent pair (frame i -> frame i+1) and the statistics of each pair."""
    F = [features(g, detector) for g in gray]
    Hs, stats = [], []
    for i in range(len(gray) - 1):
        (xa, da), (xb, db) = F[i], F[i + 1]
        m, _ = match_ratio(da, db, ratio)
        H, inl, info = ransac(xa[m[:, 0]], xb[m[:, 1]], iters, tau, refit, normalize, seed)
        info.update(pair=f"{i}-{i + 1}", keypoints=[len(xa), len(xb)])
        Hs.append(H); stats.append(info)
    return Hs, stats


def stitch(color, Hs, ref="middle", warp="inverse", interp="bilinear", band="full"):
    """Chain, warp and blend all frames into one panorama. Returns (image, mask, info)."""
    r = reference_index(len(color), ref)
    H_to_ref = chain_homographies(Hs, r)
    T, size = canvas_for([c.shape[:2] for c in color], H_to_ref)
    pano, pmask = None, None
    for k, img in enumerate(color):
        Hk = T @ H_to_ref[k]
        wimg, wmask = (warp_inverse(img, Hk, size, interp) if warp == "inverse"
                       else warp_forward(img, Hk, size, interp))
        if pano is None:
            pano, pmask = wimg, wmask
        else:
            pano, pmask, _ = blend_alpha(pano, pmask, wimg, wmask, band)
    info = {"reference": r, "canvas": list(size), "H_to_ref": [H.tolist() for H in H_to_ref]}
    return pano, pmask, info
