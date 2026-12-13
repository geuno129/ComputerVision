"""Step 4 check: homography with DLT + RANSAC.
  (a) synthetic matches with a known H, noise and 40% outliers -> is H recovered?
  (b) real adjacent frames 0-1, 1-2, 2-3: matches, inliers, and a cross-check against
      cv2.findHomography (allowed only for cross-checking)
  (c) picture: inliers (green) and outliers (red) for 0-1, and frame 1 laid over frame 0
      with the H found (the overlay uses cv2.warpPerspective only as a cross-check view;
      our own warping is step 6)
"""
import sys, os, numpy as np, cv2
sys.path.insert(0, '.'); os.makedirs('results', exist_ok=True)
from pano.filters import load_gray, gaussian_blur
from pano.harris import detect_harris
from pano.sift_desc import describe_sift
from pano.match import match_ratio
from pano.homography import ransac, apply_h

# (a) synthetic
rng = np.random.default_rng(1)
H_true = np.array([[0.9, 0.05, 400], [-0.03, 1.02, 20], [-1e-4, 2e-5, 1.0]])
p = rng.uniform([0, 0], [1280, 720], (200, 2))
q = apply_h(H_true, p) + rng.normal(0, 0.5, (200, 2))
out = rng.random(200) < 0.4
q[out] = rng.uniform([0, 0], [1280, 720], (out.sum(), 2))
H, inl, info = ransac(p, q)
corners = np.array([[0, 0], [1279, 0], [1279, 719], [0, 719]], float)
err = np.linalg.norm(apply_h(H, corners) - apply_h(H_true, corners), axis=1).max()
print('(a) synthetic: %d true inliers, found %d; corner error %.2f px' % ((~out).sum(), info['inliers'], err))

# (b) real frames
def feats(g):
    xy, _ = detect_harris(g)
    d, keep, _ = describe_sift(gaussian_blur(g, 1.5), xy)
    return xy[keep], d

frames = [load_gray(f'frames/set1/frame_{i:03d}.jpg') for i in range(4)]
F = [feats(g) for g in frames]
print('(b) adjacent pairs (ratio 0.75, 500 rounds, tau 3 px, normalized, refit):')
for i in range(3):
    (xa, da), (xb, db) = F[i], F[i + 1]
    m, _ = match_ratio(da, db, 0.75)
    pa, pb = xa[m[:, 0]], xb[m[:, 1]]
    H, inl, info = ransac(pa, pb)
    Hcv, _ = cv2.findHomography(pa, pb, cv2.RANSAC, 3.0)
    d = np.linalg.norm(apply_h(H, corners) - apply_h(Hcv, corners), axis=1).max() if Hcv is not None else np.nan
    print('   %d-%d: %3d matches, %3d inliers (%.0f%%), shift x %+.0f px; vs OpenCV: corners differ by %.1f px'
          % (i, i + 1, len(m), info['inliers'], 100 * info['inlier_ratio'], H[0, 2], d))
    if i == 0:
        A = cv2.cvtColor((frames[0] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        B = cv2.cvtColor((frames[1] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        vis = np.hstack([A, B]); W = A.shape[1]
        for (x0, y0), (x1, y1), good in zip(pa, pb, inl):
            c = (0, 200, 0) if good else (0, 0, 255)
            cv2.line(vis, (int(x0), int(y0)), (int(x1) + W, int(y1)), c, 1, cv2.LINE_AA)
        cv2.imwrite('results/step4_inliers_0-1.jpg', cv2.resize(vis, None, fx=0.6, fy=0.6))
        # cross-check view: frame 0 moved into frame 1's coordinates, shown with frame 1
        T = np.array([[1, 0, 900], [0, 1, 150], [0, 0, 1.0]])
        canvas = (2200, 1000)
        w0 = cv2.warpPerspective(A, T @ H, canvas); w1 = cv2.warpPerspective(B, T, canvas)
        over = np.where(w0 > 0, w0, w1); both = (w0.sum(2) > 0) & (w1.sum(2) > 0)
        over[both] = (w0[both] // 2 + w1[both] // 2)
        cv2.imwrite('results/step4_overlay_0-1_crosscheck.jpg', cv2.resize(over, None, fx=0.6, fy=0.6))
