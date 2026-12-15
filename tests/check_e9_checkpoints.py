"""E9 check points: hand-picked points on Set 2 frames 0-1, scored under the homography that E9 finds.

    python tests/check_e9_checkpoints.py                                  # checkpoints/check_point_set2.json, frames/set2
    python tests/check_e9_checkpoints.py <json> <frames dir>

Point order in the file: points 1-2 on near objects such as the brick flower bed and the tree trunk in
front, points 3-5 on the far background such as distant trees and the fence. Only the "0-1" pair is
read, so points left over for other pairs in the click tool are ignored.

For each detector, Harris and SIFT, the H is found exactly as in E9 (same matching and RANSAC settings),
then every point of frame 0 is moved by H and compared with the clicked point in frame 1.
As a best case, one H is also fitted by DLT to the five clicked points themselves: if even that H leaves
errors of tens of pixels, no single homography can join the two frames. The same fit on the Set 1 check
points is printed as the reference.
Outputs, next to the other E9 results:
    results/E9/E9_checkpoints_table.csv     error per point and per detector
    results/E9/E9_checkpoints_stats.json    the same with the settings and the mean of near and far points
    results/E9/E9_checkpoints.png           the clicked points on both frames, numbered
"""
import sys, os, json
import numpy as np, cv2
sys.path.insert(0, '.')
from pano.pipeline import load_frames
from pano.homography import apply_h, dlt
from experiments import _pairwise, out_dir, save_csv, save_json

path = sys.argv[1] if len(sys.argv) > 1 else 'checkpoints/check_point_set2.json'
frames = sys.argv[2] if len(sys.argv) > 2 else 'frames/set2'
NEAR = [0, 1]          # points 1-2: near objects
FAR = [2, 3, 4]        # points 3-5: far background

pts = np.asarray(json.load(open(path, encoding='utf-8'))['0-1'], float)
files, color, gray = load_frames(frames)
h, w = gray[0].shape
if pts.shape != (5, 4):
    sys.exit(f'"0-1" needs 5 points of [x, y, x2, y2], found shape {pts.shape}')
inside = (pts[:, [0, 2]] >= 0) & (pts[:, [0, 2]] < w) & (pts[:, [1, 3]] >= 0) & (pts[:, [1, 3]] < h)
if not inside.all():
    sys.exit(f'points {[k + 1 for k in np.nonzero(~inside.all(1))[0]]} are outside the {w} x {h} frames')

d = out_dir('E9')
rows, summary = [], {}
for det in ('harris', 'sift'):
    _, P = _pairwise(gray, det)
    H = P[0]['H']
    err = np.linalg.norm(apply_h(H, pts[:, :2]) - pts[:, 2:], axis=1)
    for k, e in enumerate(err):
        rows.append({'detector': det, 'point': k + 1, 'kind': 'near' if k in NEAR else 'far',
                     'x': pts[k, 0], 'y': pts[k, 1], 'x2': pts[k, 2], 'y2': pts[k, 3], 'error_px': round(float(e), 2)})
    summary[det] = {'mean_px': round(float(err.mean()), 2), 'near_mean_px': round(float(err[NEAR].mean()), 2),
                    'far_mean_px': round(float(err[FAR].mean()), 2), 'inliers': int(P[0]['info']['inliers'])}
    print(f'{det:6s} error per point (px): ' + ', '.join(f'{k + 1}: {e:.1f}' for k, e in enumerate(err))
          + f'   mean {err.mean():.1f}, near 1-2 {err[NEAR].mean():.1f}, far 3-5 {err[FAR].mean():.1f}')

shift = np.abs(pts[:, 2] - pts[:, 0])
H5 = dlt(pts[:, :2], pts[:, 2:])
fit = np.linalg.norm(apply_h(H5, pts[:, :2]) - pts[:, 2:], axis=1)
for k, e in enumerate(fit):
    rows.append({'detector': 'fit_on_points', 'point': k + 1, 'kind': 'near' if k in NEAR else 'far',
                 'x': pts[k, 0], 'y': pts[k, 1], 'x2': pts[k, 2], 'y2': pts[k, 3], 'error_px': round(float(e), 2)})
summary['fit_on_points'] = {'mean_px': round(float(fit.mean()), 2), 'near_mean_px': round(float(fit[NEAR].mean()), 2),
                            'far_mean_px': round(float(fit[FAR].mean()), 2)}
summary['horizontal_shift_px'] = [round(float(v), 1) for v in shift]
print('fit    one H fitted to the 5 points, residual (px): ' + ', '.join(f'{k + 1}: {e:.1f}' for k, e in enumerate(fit))
      + f'   mean {fit.mean():.1f}')
print('shift  horizontal move of each point between the frames (px): ' + ', '.join(f'{k + 1}: {v:.0f}' for k, v in enumerate(shift)))
ref = 'checkpoints/check_point_set1.json'
if os.path.exists(ref):
    summary['set1_fit_on_points_mean_px'] = {}
    for pair, v in json.load(open(ref, encoding='utf-8')).items():
        v = np.asarray(v, float)
        r = np.linalg.norm(apply_h(dlt(v[:, :2], v[:, 2:]), v[:, :2]) - v[:, 2:], axis=1).mean()
        summary['set1_fit_on_points_mean_px'][pair] = round(float(r), 2)
    print('ref    the same fit on Set 1 check points, mean residual (px): '
          + ', '.join(f'{k}: {v:.1f}' for k, v in summary['set1_fit_on_points_mean_px'].items()))

save_csv(os.path.join(d, 'E9_checkpoints_table.csv'), rows)
save_json(os.path.join(d, 'E9_checkpoints_stats.json'),
          {'settings': {'checkpoints': path, 'frames': frames, 'near_points': [k + 1 for k in NEAR],
                        'far_points': [k + 1 for k in FAR], 'reference': 'Set 1 check-point error 3-6 px (E1a, E3)'},
           'summary': summary, 'rows': rows})

A = (color[0] * 255).astype(np.uint8).copy(); B = (color[1] * 255).astype(np.uint8).copy()
for k, (x, y, x2, y2) in enumerate(pts):
    for img, (px, py) in ((A, (x, y)), (B, (x2, y2))):
        cv2.circle(img, (int(round(px)), int(round(py))), 9, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(img, str(k + 1), (int(px) + 12, int(py) - 10), 0, 1.0, (0, 0, 255), 3, cv2.LINE_AA)
cv2.imwrite(os.path.join(d, 'E9_checkpoints.png'), cv2.resize(np.hstack([A, B]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
print(f'-> {d}/E9_checkpoints_table.csv, E9_checkpoints_stats.json, E9_checkpoints.png')
