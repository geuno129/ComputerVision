"""Step 8 check: SIFT detector.
  (a) scale space sizes and key-point counts per octave
  (b) known-answer pairs from test_pairs.py, Harris vs SIFT (a preview of E1a)
  (c) key-points drawn with circles of radius 2 sigma -> results/step8_sift_frame000.jpg
"""
import sys, os, time, numpy as np, cv2
sys.path.insert(0, '.'); os.makedirs('results', exist_ok=True)
from pano.filters import load_gray
from pano.sift_detect import detect_sift
from pano.pipeline import features
from pano.match import match_ratio
from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES

g = load_gray('frames/set1/frame_000.jpg')
t = time.time(); kp, G, D = detect_sift(g); dt = time.time() - t
print('(a) %d octaves: %s' % (len(G), ', '.join('%dx%d' % (x[0].shape[1], x[0].shape[0]) for x in G)))
print('    %d key-points in %.1fs, per octave: %s' % (len(kp['xy']), dt, np.bincount(kp['octave'].astype(int)).tolist()))
print('(b) known-answer pairs, ratio 0.75 (correct / matches, precision):')
print('    %-16s %-22s %-22s' % ('', 'Harris', 'SIFT'))
FA = {d: features(g, d) for d in ('harris', 'sift')}
for name, (copy, T) in [(f'downscaled {f}x', downscaled_copy(g, f)) for f in FACTORS] + \
                       [(f'rotated {a} deg', rotated_copy(g, a)) for a in ANGLES]:
    cells = []
    for det in ('harris', 'sift'):
        xa, da = FA[det]; xb, db = features(copy.astype(np.float32), det)
        m, _ = match_ratio(da, db, 0.75); ok = correct_matches(xa, xb, m, T)
        cells.append('%4d / %4d (%3.0f%%)' % (ok.sum(), len(ok), 100 * ok.mean() if len(ok) else 0))
    print('    %-16s %-22s %-22s' % (name, *cells))
vis = cv2.cvtColor((g * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
cols = [(0, 0, 255), (0, 200, 255), (0, 255, 0), (255, 128, 0)]
for (x, y), s, o in zip(kp['xy'], kp['sigma'], kp['octave'].astype(int)):
    cv2.circle(vis, (int(x), int(y)), max(2, int(2 * s)), cols[o % 4], 1, cv2.LINE_AA)
cv2.imwrite('results/step8_sift_frame000.jpg', vis)
