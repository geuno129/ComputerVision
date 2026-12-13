"""Basic filters (Lecture 4 Filters and Convolution, Lecture 5 Edges), NumPy only.

All functions take a 2-D float image (grayscale, values in [0, 1]) and return an image of the
same size. Filtering here is correlation (the kernel is not flipped), as in the lecture's
"filtering"; for the symmetric Gaussian it is the same as convolution, and the Sobel kernels
below are written so that gx > 0 where the image gets brighter to the right.
"""
import numpy as np
import cv2


def load_gray(path):
    """Read an image file and return it as float32 grayscale in [0, 1].
    I/O and color conversion use OpenCV (allowed by the project rules)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"could not read {path} (on Windows, avoid non-English folder names)")
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0


def gaussian_kernel1d(sigma):
    """1-D Gaussian weights, radius ceil(3 sigma), summing to 1."""
    r = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return (k / k.sum()).astype(np.float32)


def filter1d(img, k, axis, pad_mode="reflect"):
    """Correlate `img` with the 1-D kernel `k` along `axis` (1: x, 0: y).
    The sliding window is written as a sum of shifted copies: out = sum_i k[i] * img[shifted by i].
    Padding: 'reflect' ([a b c d] -> [b a b c d c]), one of the options in Lecture 4."""
    r = len(k) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode=pad_mode)
    out = np.zeros_like(img, dtype=np.float32)
    n = img.shape[axis]
    for i, w in enumerate(k):
        if w == 0:
            continue
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + n)
        out += w * p[tuple(sl)]
    return out


def filter_separable(img, kx, ky):
    """2-D filtering with a separable kernel ky (column) x kx (row): one 1-D pass per axis.
    Lecture 4: a Gaussian can be decomposed into two 1-D Gaussian kernels."""
    return filter1d(filter1d(img, kx, axis=1), ky, axis=0)


def gaussian_blur(img, sigma):
    """Gaussian smoothing (low-pass filter)."""
    k = gaussian_kernel1d(sigma)
    return filter_separable(img, k, k)


# Sobel = Gaussian-like smoothing [1 2 1]/4 combined with the central difference [-1 0 1]/2 (h = 2)
# (Lecture 5: convolving the smoothing kernel with the difference kernel gives the Sobel filter).
# The two scale factors keep gx, gy in units of intensity per pixel.
_SMOOTH = np.array([1, 2, 1], np.float32) / 4.0
_DIFF = np.array([-1, 0, 1], np.float32) / 2.0


def sobel(img):
    """Image gradients (gx, gy) with the Sobel filters."""
    gx = filter_separable(img, _DIFF, _SMOOTH)    # difference along x, smoothing along y
    gy = filter_separable(img, _SMOOTH, _DIFF)    # smoothing along x, difference along y
    return gx, gy


def gradient_mag_ori(img):
    """Gradient magnitude sqrt(gx^2 + gy^2) and orientation atan2(gy, gx) in radians (Lecture 5)."""
    gx, gy = sobel(img)
    return np.hypot(gx, gy), np.arctan2(gy, gx)


def max_filter(img, radius):
    """Maximum over a (2r+1) x (2r+1) window, used for non-maximum suppression."""
    out = img.copy()
    for axis in (1, 0):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        p = np.pad(out, pad, mode="constant", constant_values=-np.inf)
        n = img.shape[axis]
        acc = np.full_like(img, -np.inf)
        for i in range(2 * radius + 1):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(i, i + n)
            acc = np.maximum(acc, p[tuple(sl)])
        out = acc
    return out
