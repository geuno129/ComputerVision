"""E1b check: with every improvement switched off, sift_improved.py must give exactly the lecture
version (sift_detect.py + sift_desc.py through pipeline.features(..., 'sift'))."""
import sys, numpy as np
sys.path.insert(0, '.')
from pano.filters import load_gray
from pano.pipeline import features
from pano import sift_improved as si

g = load_gray('frames/set1/frame_000.jpg')
xa, da = features(g, 'sift')
xb, db = si.features(g, ())
oa, ob = np.lexsort((xa[:, 1], xa[:, 0])), np.lexsort((xb[:, 1], xb[:, 0]))
same_xy = len(xa) == len(xb) and np.allclose(xa[oa], xb[ob])
same_d = same_xy and np.allclose(da[oa], db[ob], atol=1e-5)
print(f'lecture: {len(xa)} key-points, improved-with-all-off: {len(xb)}; positions equal: {same_xy}, descriptors equal: {same_d}')
for o in si.ALL:
    x, d = si.features(g, (o,))
    print(f'  only {o:14s}: {len(x)} descriptors')
x, d = si.features(g, si.ALL); print(f'  all on            : {len(x)} descriptors')
