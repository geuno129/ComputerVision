"""Step 0-1 check: my filters vs OpenCV (cross-check only), and Harris key-points drawn on a frame."""
import sys, time, numpy as np, cv2
sys.path.insert(0, '.'); import os; os.makedirs('results', exist_ok=True)
from pano.filters import load_gray, gaussian_blur, sobel
from pano.harris import detect_harris

g = load_gray('frames/set1/frame_000.jpg')
print('frame', g.shape)
# Gaussian vs OpenCV (same reflect padding = BORDER_REFLECT_101)
mine = gaussian_blur(g, 1.6)
ref = cv2.GaussianBlur(g, (0, 0), 1.6, borderType=cv2.BORDER_REFLECT_101)
print('gaussian max |diff|: %.2e' % np.abs(mine - ref)[5:-5, 5:-5].max())
gx, gy = sobel(g)
rgx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101) / 8
rgy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101) / 8
print('sobel  max |diff|: %.2e %.2e' % (np.abs(gx - rgx).max(), np.abs(gy - rgy).max()))
t = time.time(); xy, r = detect_harris(g); dt = time.time() - t
print('harris: %d points in %.2fs' % (len(xy), dt))
for th in (0.001, 0.005, 0.01, 0.05):
    print('  rel_thresh %.3f -> %d points' % (th, len(detect_harris(g, rel_thresh=th)[0])))
vis = cv2.cvtColor((g * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
for x, y in xy.astype(int):
    cv2.circle(vis, (x, y), 4, (0, 0, 255), 1, cv2.LINE_AA)
cv2.imwrite('results/step1_harris_frame000.jpg', vis)
