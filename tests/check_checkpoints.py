"""Check the hand-picked check points before using them in E3.

    python tests/check_checkpoints.py                    # reads checkpoints/check_point_set1.json

  1. the file has 5 points per pair, each [x, y, x', y'] inside the 1280 x 720 frames
  2. draws the points, numbered, on both frames of each pair -> results/checkpoints_<pair>.jpg
     (the same number must sit on the same physical spot in both frames)
  3. the error of each point under the current homography (H from run.py's default settings):
     a point far off (> 15 px) while the others are close was probably clicked in the wrong place.
     This is only a sanity check of the clicks; the check points themselves stay hand-picked.
"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, '.'); os.makedirs('results', exist_ok=True)
from pano.pipeline import load_frames, pairwise_homographies
from pano.homography import apply_h

path = sys.argv[1] if len(sys.argv) > 1 else 'checkpoints/check_point_set1.json'
frames_dir = sys.argv[2] if len(sys.argv) > 2 else 'frames/set1'
cp = json.load(open(path, encoding='utf-8'))
files, color, gray = load_frames(frames_dir)
h, w = gray[0].shape
ok = True
for pair, pts in cp.items():
    i, j = map(int, pair.split('-'))
    pts = np.asarray(pts, float)
    if pts.shape != (5, 4):
        print(f'[{pair}] needs 5 points of [x, y, x2, y2], found shape {pts.shape}'); ok = False; continue
    bad = ~((pts[:, [0, 2]] >= 0) & (pts[:, [0, 2]] < w) & (pts[:, [1, 3]] >= 0) & (pts[:, [1, 3]] < h)).all(1)
    if bad.any() or (pts == 0).all(1).any():
        print(f'[{pair}] points {[int(k) + 1 for k in np.nonzero(bad | (pts == 0).all(1))[0]]} are outside the frame or still 0'); ok = False
print('file format OK' if ok else 'fix the file first')

Hs, _ = pairwise_homographies(gray)
for pair, pts in cp.items():
    i, j = map(int, pair.split('-'))
    pts = np.asarray(pts, float)
    if pts.shape != (5, 4):
        continue
    H = Hs[i]
    err = np.linalg.norm(apply_h(H, pts[:, :2]) - pts[:, 2:], axis=1)
    flags = ['  <- check this point' if e > 15 else '' for e in err]
    print(f'[{pair}] error per point (px): ' + ', '.join(f'{k + 1}: {e:.1f}' for k, e in enumerate(err)) + f'   mean {err.mean():.1f}')
    for k, f in enumerate(flags):
        if f:
            print(f'        point {k + 1} is {err[k]:.0f} px off: is it the same spot in both frames?')
    A = (color[i] * 255).astype(np.uint8).copy(); B = (color[j] * 255).astype(np.uint8).copy()
    for k, (x, y, x2, y2) in enumerate(pts):
        for img, (px, py) in ((A, (x, y)), (B, (x2, y2))):
            cv2.circle(img, (int(round(px)), int(round(py))), 8, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(img, str(k + 1), (int(px) + 10, int(py) - 10), 0, 1.0, (0, 0, 255), 3, cv2.LINE_AA)
    cv2.imwrite(f'results/checkpoints_{pair}.jpg', cv2.resize(np.hstack([A, B]), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
print('pictures: results/checkpoints_<pair>.jpg')
