"""Comparison experiments (project section 2.3). Each one is run by one flag of run.py:

    python run.py --exp E2

Every experiment writes into results/<E>/ :
    <E>_stats.json   every number, with the settings used
    <E>_table.csv    the table for the report
    <E>_*.png        the figures for the report
"""
import json, os, csv
import numpy as np
import cv2
from pano.pipeline import load_frames, features
from pano.match import match_ratio
from pano.homography import ransac, apply_h, iterations_needed

# categorical colours, fixed order (one per frame pair): blue, orange, aqua
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#1a1a1a", "#5c5c5c", "#e3e3e3"


# ---------- helpers shared by the experiments ----------

def out_dir(name):
    d = os.path.join("results", name)
    os.makedirs(d, exist_ok=True)
    return d


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig: opens in Excel
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def load_checkpoints(path="checkpoints/check_point_set1.json"):
    with open(path, encoding="utf-8") as f:
        return {k: np.asarray(v, float) for k, v in json.load(f).items()}


def checkpoint_error(H, pts):
    """Reprojection error (project definition): mean distance in pixels between H applied to the
    points of the first frame and the points marked in the second frame."""
    return float(np.linalg.norm(apply_h(H, pts[:, :2]) - pts[:, 2:], axis=1).mean())


def style_axes(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=9)


def draw_matches(A, B, pa, pb, inl, path, title):
    """Two frames side by side: inliers in green, outliers in red."""
    A8 = (A * 255).astype(np.uint8); B8 = (B * 255).astype(np.uint8)
    vis = np.hstack([A8, B8]); W = A8.shape[1]
    for (x0, y0), (x1, y1), good in zip(pa, pb, inl):
        c = (60, 170, 0) if good else (40, 40, 230)
        cv2.line(vis, (int(x0), int(y0)), (int(x1) + W, int(y1)), c, 1, cv2.LINE_AA)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 44), (255, 255, 255), -1)
    cv2.putText(vis, title, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.imwrite(path, cv2.resize(vis, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))


# ---------- E2: ratio test ----------

def run_e2(frames="frames/set1", detector="harris", iters=500, tau=3.0, seed=0):
    """E2 Ratio test: off / 0.6 / 0.75 / 0.9.
    Reports, per adjacent pair: number of matches, inlier ratio after RANSAC, RANSAC iterations
    needed (Fischler & Bolles, p = 0.99, 4-point samples), the round at which the best model was
    found, and the check-point reprojection error of the resulting H."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = out_dir("E2")
    files, color, gray = load_frames(frames)
    F = [features(g, detector) for g in gray]
    cps = load_checkpoints()
    settings = [None, 0.6, 0.75, 0.9]
    labels = ["off", "0.6", "0.75", "0.9"]
    rows = []
    for r, lab in zip(settings, labels):
        for i in range(len(gray) - 1):
            pair = f"{i}-{i + 1}"
            (xa, da), (xb, db) = F[i], F[i + 1]
            m, _ = match_ratio(da, db, r)
            pa, pb = xa[m[:, 0]], xb[m[:, 1]]
            H, inl, info = ransac(pa, pb, iters, tau, seed=seed)
            rows.append({
                "ratio": lab, "pair": pair, "matches": len(m), "inliers": info["inliers"],
                "inlier_ratio": round(info["inlier_ratio"], 3),
                "iters_needed_p99": info["iters_needed_p99"],
                "best_found_at_round": info["found_at_round"],
                "checkpoint_error_px": round(checkpoint_error(H, cps[pair]), 2) if pair in cps else None,
            })
            if pair == "0-1" and lab in ("off", "0.75"):
                draw_matches(color[i], color[i + 1], pa, pb, inl, os.path.join(d, f"E2_matches_0-1_{lab}.png"),
                             f"ratio test {lab}: {len(m)} matches, {info['inliers']} inliers (green)")
    save_csv(os.path.join(d, "E2_table.csv"), rows)
    save_json(os.path.join(d, "E2_stats.json"), {"settings": {"frames": frames, "detector": detector,
              "iters": iters, "tau": tau, "seed": seed, "confidence": 0.99}, "rows": rows})

    # figure: three small multiples sharing the x axis (one measure per panel, never two y-scales)
    pairs = sorted({r["pair"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    panels = [("matches", "Matches", "count", False),
              ("inlier_ratio", "Inlier ratio after RANSAC", "fraction", False),
              ("iters_needed_p99", "RANSAC iterations needed (p = 0.99)", "iterations (log)", True)]
    x = np.arange(len(labels))
    for ax, (key, title, ylab, logy) in zip(axes, panels):
        for c, pair in zip(SERIES, pairs):
            y = [next(r[key] for r in rows if r["pair"] == pair and r["ratio"] == lab) for lab in labels]
            ax.plot(x, y, color=c, linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=f"pair {pair}")
        ax.set_xticks(x, labels); ax.set_xlabel("ratio threshold", color=INK2, fontsize=9)
        if logy:
            ax.set_yscale("log")
        style_axes(ax, title, ylab)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "E2_plot.png"), dpi=150)
    plt.close(fig)

    # console table
    print(f"E2 ratio test ({detector}, {iters} rounds, tau {tau} px)")
    print(f"{'ratio':>6} {'pair':>5} {'matches':>8} {'inliers':>8} {'ratio_in':>9} {'needed':>9} {'found@':>7} {'cp_err':>7}")
    for r in rows:
        print(f"{r['ratio']:>6} {r['pair']:>5} {r['matches']:>8} {r['inliers']:>8} {r['inlier_ratio']:>9.2f} "
              f"{r['iters_needed_p99']:>9} {r['best_found_at_round']:>7} {str(r['checkpoint_error_px']):>7}")
    print(f"-> {d}/E2_table.csv, E2_stats.json, E2_plot.png, E2_matches_0-1_off.png, E2_matches_0-1_0.75.png")
    return rows


EXPERIMENTS = {"E2": run_e2}
