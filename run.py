"""Entry point. Every result is produced by one command.

    python run.py --panorama                      # Set 1 panorama with the default settings
    python run.py --panorama --frames frames/set2 --name set2

The experiments (E1-E9) are added as their own flags as they are built.
"""
import argparse, json, os, time
import numpy as np
import cv2
from pano.pipeline import load_frames, pairwise_homographies, stitch


def save_image(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8))


def run_panorama(a):
    t = time.time()
    files, color, gray = load_frames(a.frames)
    Hs, stats = pairwise_homographies(gray, a.detector, a.ratio, a.iters, a.tau, seed=a.seed)
    for s in stats:
        print(f"  pair {s['pair']}: {s['keypoints'][0]}/{s['keypoints'][1]} key-points, "
              f"{s['matches']} matches, {s['inliers']} inliers ({100 * s['inlier_ratio']:.0f}%)")
    pano, mask, info = stitch(color, Hs, a.ref, a.warp, a.interp, a.band)
    out = os.path.join(a.out, f"panorama_{a.name}.jpg")
    save_image(out, pano)
    info.update(frames=files, pairs=stats, settings=vars(a), seconds=round(time.time() - t, 1))
    with open(os.path.join(a.out, f"panorama_{a.name}.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"reference frame {info['reference']}, canvas {info['canvas'][0]} x {info['canvas'][1]}, "
          f"{info['seconds']} s -> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--panorama", action="store_true", help="build one panorama")
    p.add_argument("--exp", default=None, help="run one experiment (E1a, E1b, E2, ..., E9) or all")
    p.add_argument("--frames", default="frames/set1")
    p.add_argument("--video", default="set1.mp4", help="Set 1 video, for E7")
    p.add_argument("--name", default="set1")
    p.add_argument("--out", default="results")
    p.add_argument("--detector", default="harris", choices=["harris", "sift"])
    p.add_argument("--ratio", type=float, default=0.75)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--tau", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ref", default="middle", help="first | middle | frame index")
    p.add_argument("--warp", default="inverse", choices=["inverse", "forward"])
    p.add_argument("--interp", default="bilinear", choices=["bilinear", "nearest"])
    p.add_argument("--band", default="full", help="blend band in px (0, 10, 50, 200) or 'full'")
    a = p.parse_args()
    if a.band != "full":
        a.band = float(a.band)
    if a.exp:
        from experiments import EXPERIMENTS, run_all
        kw = dict(frames=a.frames, detector=a.detector, iters=a.iters, tau=a.tau, seed=a.seed, video=a.video)
        if a.exp.lower() == "all":
            run_all(**kw)
        elif a.exp in EXPERIMENTS:
            EXPERIMENTS[a.exp](**kw)
        else:
            raise SystemExit(f"unknown experiment {a.exp}; available: {', '.join(EXPERIMENTS)}, all")
    elif a.panorama:
        run_panorama(a)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
