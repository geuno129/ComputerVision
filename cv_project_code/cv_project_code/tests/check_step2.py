"""Step 2-3 check: Harris + my SIFT descriptor + ratio test.
  (a) descriptors have unit length
  (b) known-answer pairs from test_pairs.py (a preview of E1a for Harris)
  (c) adjacent frames 0-1: matches drawn
"""
import sys, time, numpy as np, cv2
sys.path.insert(0, '.'); import os; os.makedirs('results', exist_ok=True)
from pano.filters import load_gray, gaussian_blur
from pano.harris import detect_harris
from pano.sift_desc import describe_sift
from pano.match import match_ratio
from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES

SIG = 1.5   # Harris works at one scale: describe in the image smoothed at that scale

def feats(g):
    xy, _ = detect_harris(g)
    d, keep, th = describe_sift(gaussian_blur(g, SIG), xy)
    return xy[keep], d

g = load_gray('frames/set1/frame_000.jpg')
t = time.time(); xa, da = feats(g); print('frame_000: %d descriptors in %.2fs' % (len(da), time.time() - t))
n = np.linalg.norm(da, axis=1); print('(a) norm min %.4f max %.4f' % (n.min(), n.max()))
print('(b) known-answer pairs, ratio 0.75:')
for name, (copy, T) in [(f'downscaled {f}x', downscaled_copy(g, f)) for f in FACTORS] + \
                       [(f'rotated {a} deg', rotated_copy(g, a)) for a in ANGLES]:
    xb, db = feats(copy.astype(np.float32))
    m, _ = match_ratio(da, db, 0.75)
    ok = correct_matches(xa, xb, m, T)
    print('   %-16s %4d correct of %4d matches (precision %.0f%%)' % (name, ok.sum(), len(ok), 100 * ok.mean() if len(ok) else 0))

g1 = load_gray('frames/set1/frame_001.jpg'); xb, db = feats(g1)
m, r = match_ratio(da, db, 0.75)
print('(c) frame 0-1: %d / %d matches pass the ratio test' % (len(m), len(da)))
A = cv2.cvtColor((g * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); B = cv2.cvtColor((g1 * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
vis = np.hstack([A, B]); W = A.shape[1]
rng = np.random.default_rng(0)
for i, j in m:
    c = tuple(int(v) for v in rng.integers(60, 255, 3))
    p = tuple(int(v) for v in xa[i]); q = (int(xb[j, 0]) + W, int(xb[j, 1]))
    cv2.line(vis, p, q, c, 1, cv2.LINE_AA); cv2.circle(vis, p, 3, c, 1); cv2.circle(vis, q, 3, c, 1)
cv2.imwrite('results/step2_matches_0-1.jpg', cv2.resize(vis, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
