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

def run_e2(frames="frames/set1", detector="harris", iters=500, tau=3.0, seed=0, **_):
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


# ---------- E1a: Harris vs SIFT detector ----------

def run_e1a(frames="frames/set1", detector=None, iters=500, tau=3.0, seed=0, ratio=0.75, **_):
    """E1a Detector: my Harris (fixed scale) vs my SIFT detector, both with my SIFT descriptor.

    (a) one frame vs its copies downscaled by 1.5x, 2x, 3x (test_pairs.py): the true transform is
        known exactly, a match is correct when it lands within 2 px of it (test_pairs default).
    (b) adjacent frames 0-1, 1-2, 2-3: the true transform is NOT known exactly, so "correct" is
        measured two ways that do not need it: the RANSAC inliers (matches consistent with one
        homography, tau px) and the reprojection error of the resulting H on the 5 hand-picked
        check points (independent of both detectors).
        Tried and dropped on 12/14 (kept here for the log):
          - reference = H fitted to the 5 check points alone: matched them to 0.9-2.4 px but was
            wrong away from them (Harris 0-1: 13% "correct" while RANSAC kept 69%);
          - reference = H from the matches of both detectors together: check-point error 3-8 px,
            worse than Harris alone on 0-1. One homography cannot fit this scene to 3 px everywhere
            (small parallax between the near planter and the far trees), so any single reference
            mislabels good matches in some regions.
    The `detector` argument of run.py is ignored: both detectors are always run.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from test_pairs import downscaled_copy, correct_matches, FACTORS

    d = out_dir("E1a")
    files, color, gray = load_frames(frames)
    cps = load_checkpoints()
    dets = ["harris", "sift"]
    F = {det: [features(g, det) for g in gray] for det in dets}
    rows = []
    for det in dets:
        xa, da = F[det][0]
        for f in FACTORS:                                       # (a) downscaled copies of frame 0
            small, T = downscaled_copy(gray[0], f)
            xb, db = features(small.astype(np.float32), det)
            m, _ = match_ratio(da, db, ratio)
            ok = correct_matches(xa, xb, m, T)
            rows.append({"detector": det, "test": f"downscaled {f}x", "keypoints_a": len(xa), "keypoints_b": len(xb),
                         "matches": len(m), "correct": int(ok.sum()),
                         "precision": round(float(ok.mean()), 3) if len(ok) else 0.0, "ransac_inliers": None,
                         "checkpoint_error_px": None})
        for i in range(len(gray) - 1):                          # (b) adjacent frames
            pair = f"{i}-{i + 1}"
            (xa, da), (xb, db) = F[det][i], F[det][i + 1]
            m, _ = match_ratio(da, db, ratio)
            pa, pb = xa[m[:, 0]], xb[m[:, 1]]
            H, inl, info = ransac(pa, pb, iters, tau, seed=seed)
            rows.append({"detector": det, "test": f"adjacent {pair}", "keypoints_a": len(xa), "keypoints_b": len(xb),
                         "matches": len(m), "correct": info["inliers"],
                         "precision": round(info["inlier_ratio"], 3), "ransac_inliers": info["inliers"],
                         "checkpoint_error_px": round(checkpoint_error(H, cps[pair]), 2)})
    save_csv(os.path.join(d, "E1a_table.csv"), rows)
    save_json(os.path.join(d, "E1a_stats.json"), {"settings": {"frames": frames, "ratio": ratio, "iters": iters,
              "tau": tau, "seed": seed, "downscale_frame": files[0], "tol_downscaled_px": 2.0,
              "adjacent_correct": "RANSAC inliers (tau px); precision = inlier ratio"}, "rows": rows})

    # figure: three panels, one measure each (never two y-scales)
    def series(det, key, tests):
        return [next(r[key] for r in rows if r["detector"] == det and r["test"] == t) for t in tests]
    t_down = [r["test"] for r in rows if r["detector"] == "harris" and r["test"].startswith("down")]
    t_adj = [r["test"] for r in rows if r["detector"] == "harris" and r["test"].startswith("adj")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    panels = [(axes[0], t_down, "correct", "Downscaled copies: correct matches", "count"),
              (axes[1], t_adj, "ransac_inliers", "Adjacent frames: RANSAC inliers", "count"),
              (axes[2], t_adj, "checkpoint_error_px", "Adjacent frames: check-point error", "pixels (lower is better)")]
    w = 0.38
    for ax, tests, key, title, ylab in panels:
        x = np.arange(len(tests)); bars = []
        for k, (det, c) in enumerate(zip(dets, SERIES)):
            bars.append(ax.bar(x + (k - 0.5) * w, series(det, key, tests), w - 0.04, color=c))
        ax.set_xticks(x, [t.replace("downscaled ", "").replace("adjacent ", "frames ") for t in tests], fontsize=9)
        style_axes(ax, title, ylab)
        ax.legend(bars, ["Harris", "SIFT"], frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(d, "E1a_plot.png"), dpi=150); plt.close(fig)

    print(f"E1a detectors (ratio {ratio}). Downscaled copies: correct = within 2 px of the known transform. "
          f"Adjacent frames: correct = RANSAC inliers (tau {tau} px), plus check-point error of the H.")
    print(f"{'detector':>8} {'test':>16} {'kp_a':>6} {'kp_b':>6} {'matches':>8} {'correct':>8} {'precision':>9} {'cp_err':>7}")
    for r in rows:
        print(f"{r['detector']:>8} {r['test']:>16} {r['keypoints_a']:>6} {r['keypoints_b']:>6} {r['matches']:>8} "
              f"{r['correct']:>8} {r['precision']:>9.2f} {str(r['checkpoint_error_px']):>7}")
    print(f"-> {d}/E1a_table.csv, E1a_stats.json, E1a_plot.png")
    return rows



# ---------- shared: default pairwise homographies of a frame folder ----------

def _pairwise(gray, detector="harris", ratio=0.75, iters=500, tau=3.0, seed=0, refit=True, normalize=True):
    F = [features(g, detector) for g in gray]
    out = []
    for i in range(len(gray) - 1):
        (xa, da), (xb, db) = F[i], F[i + 1]
        m, _ = match_ratio(da, db, ratio)
        pa, pb = xa[m[:, 0]], xb[m[:, 1]]
        H, inl, info = ransac(pa, pb, iters, tau, refit, normalize, seed)
        out.append({"pair": f"{i}-{i + 1}", "pa": pa, "pb": pb, "H": H, "inl": inl, "info": info})
    return F, out


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _bars(ax, groups, series_names, values, colors=SERIES):
    """Grouped bars: values[s][g]. Returns the bar containers for a legend."""
    x = np.arange(len(groups)); n = len(series_names); w = 0.8 / n
    bars = []
    for k in range(n):
        bars.append(ax.bar(x + (k - (n - 1) / 2) * w, values[k], w - 0.03, color=colors[k % len(colors)]))
    ax.set_xticks(x, groups, fontsize=9)
    return bars


# ---------- E1b: SIFT improvements ----------

def run_e1b(frames="frames/set1", ratio=0.75, **_):
    """E1b: start from the lecture SIFT and add the five improvements of sift_improved.py one at a
    time (cumulative), then remove each one from the final version (ablation). Tests: frame 0 vs its
    1.5x, 2x, 3x downscaled and 15, 30, 90 deg rotated copies (test_pairs.py, 2 px tolerance)."""
    from pano import sift_improved as si
    from test_pairs import downscaled_copy, rotated_copy, correct_matches, FACTORS, ANGLES
    plt = _plt()
    d = out_dir("E1b")
    files, color, gray = load_frames(frames)
    g = gray[0]
    tests = [(f"{f}x", downscaled_copy(g, f)) for f in FACTORS] + [(f"{a}deg", rotated_copy(g, a)) for a in ANGLES]
    names = {"scale_window": "1 scale window", "ori_refine": "2 orientation", "desc_interp": "3 descriptor interp",
             "subpixel_edge": "4 subpixel + edge", "clamp": "5 clamp 0.2"}
    configs = [("baseline (lecture)", ())]
    for k in range(1, len(si.ALL) + 1):
        configs.append(("+ " + names[si.ALL[k - 1]], si.ALL[:k]))
    ablation = [("all - " + names[o], tuple(x for x in si.ALL if x != o)) for o in si.ALL]
    rows = []
    for stage, cfgs in (("cumulative", configs), ("ablation", ablation)):
        for label, opts in cfgs:
            xa, da = si.features(g, opts)
            r = {"stage": stage, "config": label, "switches": "+".join(opts) or "none", "keypoints": len(xa)}
            for tname, (copy, T) in tests:
                xb, db = si.features(copy.astype(np.float32), opts)
                m, _ = match_ratio(da, db, ratio)
                ok = correct_matches(xa, xb, m, T)
                r[f"{tname}_correct"] = int(ok.sum())
                r[f"{tname}_precision"] = round(float(ok.mean()), 3) if len(ok) else 0.0
            rows.append(r)
            print(f"{stage:>10} {label:26s} " + " ".join(f"{t}:{r[t + '_correct']:>4}/{r[t + '_precision']:.2f}" for t, _ in tests))
    save_csv(os.path.join(d, "E1b_table.csv"), rows)
    save_json(os.path.join(d, "E1b_stats.json"), {"settings": {"frame": files[0], "ratio": ratio, "tolerance_px": 2.0,
              "source": "Lowe 2004, IJCV 60(2)"}, "rows": rows})
    tn = [t for t, _ in tests]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    for ax, stage, title in ((axes[0], "cumulative", "Adding improvements one at a time: correct matches"),
                             (axes[1], "ablation", "Removing each from the final version: correct matches")):
        sel = [r for r in rows if r["stage"] == stage]
        if stage == "ablation":
            sel = [next(r for r in rows if r["stage"] == "cumulative" and r["switches"] == "+".join(si.ALL))] + sel
        pal = ["#9c9c9c", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
        bars = _bars(ax, tn, [r["config"] for r in sel], [[r[f"{t}_correct"] for t in tn] for r in sel], pal)
        style_axes(ax, title, "correct matches")
        ax.legend(bars, ["final (all on)" if (stage == "ablation" and k == 0) else r["config"] for k, r in enumerate(sel)],
                  frameon=False, fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(d, "E1b_plot.png"), dpi=150); plt.close(fig)
    print(f"-> {d}/E1b_table.csv, E1b_stats.json, E1b_plot.png")
    return rows


# ---------- E3: 4-point model vs refit, with and without normalization ----------

def _design_matrix(p, q):
    x, y = p[:, 0], p[:, 1]; xp, yp = q[:, 0], q[:, 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    A = np.empty((2 * len(p), 9))
    A[0::2] = np.stack([x, y, o, z, z, z, -xp * x, -xp * y, -xp], 1)
    A[1::2] = np.stack([z, z, z, x, y, o, -yp * x, -yp * y, -yp], 1)
    return A


def run_e3(frames="frames/set1", detector="harris", iters=500, tau=3.0, seed=0, **_):
    """E3: RANSAC 4-point model vs refit on all inliers, each with and without coordinate
    normalization. Measure: reprojection error on the 5 hand-picked check points of each pair.
    Also stores the condition number of A^T A on the inliers, to explain the normalization."""
    from pano.homography import normalize_points
    plt = _plt()
    d = out_dir("E3")
    files, color, gray = load_frames(frames)
    cps = load_checkpoints()
    F = [features(gg, detector) for gg in gray]
    rows = []
    for i in range(len(gray) - 1):
        pair = f"{i}-{i + 1}"
        (xa, da), (xb, db) = F[i], F[i + 1]
        m, _ = match_ratio(da, db, 0.75)
        pa, pb = xa[m[:, 0]], xb[m[:, 1]]
        for refit in (False, True):
            for norm in (False, True):
                H, inl, info = ransac(pa, pb, iters, tau, refit, norm, seed)
                P, Q = pa[inl], pb[inl]
                if norm:
                    Tp, Tq = normalize_points(P), normalize_points(Q)
                    P, Q = apply_h(Tp, P), apply_h(Tq, Q)
                A = _design_matrix(P, Q); ev = np.linalg.eigvalsh(A.T @ A)
                rows.append({"pair": pair, "model": "refit (all inliers)" if refit else "4-point (best sample)",
                             "normalized": norm, "inliers": info["inliers"],
                             "checkpoint_error_px": round(checkpoint_error(H, cps[pair]), 3),
                             "cond_AtA_inliers": float(f"{ev[-1] / max(ev[1], 1e-300):.3e}")})
    save_csv(os.path.join(d, "E3_table.csv"), rows)
    save_json(os.path.join(d, "E3_stats.json"), {"settings": {"detector": detector, "iters": iters, "tau": tau, "seed": seed,
              "cond": "largest / second-smallest eigenvalue of A^T A built from the inliers"}, "rows": rows})
    pairs = sorted({r["pair"] for r in rows})
    combos = [("4-point (best sample)", False), ("4-point (best sample)", True), ("refit (all inliers)", False), ("refit (all inliers)", True)]
    labels = ["4-point, raw", "4-point, normalized", "refit, raw", "refit, normalized"]
    vals = [[next(r["checkpoint_error_px"] for r in rows if r["pair"] == p and r["model"] == mo and r["normalized"] == n) for p in pairs] for mo, n in combos]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars = _bars(ax, [f"frames {p}" for p in pairs], labels, vals, ["#84b9f3", "#257de0", "#f9b48c", "#f47230"])
    style_axes(ax, "Check-point reprojection error by homography fit", "pixels (lower is better)")
    ax.legend(bars, labels, frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(d, "E3_plot.png"), dpi=150); plt.close(fig)
    print("E3 homography fit: check-point error (px)")
    for r in rows:
        print(f"  {r['pair']}  {r['model']:22s} normalized={str(r['normalized']):5s} inliers={r['inliers']:4d} "
              f"error={r['checkpoint_error_px']:7.2f}  cond(A^T A)={r['cond_AtA_inliers']:.2e}")
    print(f"-> {d}/E3_table.csv, E3_stats.json, E3_plot.png")
    return rows


# ---------- E4: RANSAC iterations and threshold ----------

def run_e4(frames="frames/set1", detector="harris", runs=10, **_):
    """E4: RANSAC with 20 / 100 / 500 rounds x tau = 1 / 3 / 10 px, each run 10 times (seeds 0-9).
    Measures per pair: inliers (mean, std) and the check-point error (mean, std) of the final H."""
    plt = _plt()
    d = out_dir("E4")
    files, color, gray = load_frames(frames)
    cps = load_checkpoints()
    F = [features(gg, detector) for gg in gray]
    M = []
    for i in range(len(gray) - 1):
        (xa, da), (xb, db) = F[i], F[i + 1]
        m, _ = match_ratio(da, db, 0.75)
        M.append((f"{i}-{i + 1}", xa[m[:, 0]], xb[m[:, 1]]))
    rows = []
    for iters in (20, 100, 500):
        for tau in (1.0, 3.0, 10.0):
            for pair, pa, pb in M:
                inl_n, err = [], []
                for s in range(runs):
                    H, inl, info = ransac(pa, pb, iters, tau, seed=s)
                    inl_n.append(info["inliers"]); err.append(checkpoint_error(H, cps[pair]))
                rows.append({"iters": iters, "tau_px": tau, "pair": pair, "matches": len(pa),
                             "inliers_mean": round(float(np.mean(inl_n)), 2), "inliers_std": round(float(np.std(inl_n)), 2),
                             "cp_error_mean_px": round(float(np.mean(err)), 2), "cp_error_std_px": round(float(np.std(err)), 2),
                             "cp_error_max_px": round(float(np.max(err)), 2)})
    save_csv(os.path.join(d, "E4_table.csv"), rows)
    save_json(os.path.join(d, "E4_stats.json"), {"settings": {"detector": detector, "runs": runs, "seeds": list(range(runs))}, "rows": rows})
    pairs = [p for p, _, _ in M]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharex=True)
    for c, tau in enumerate((1.0, 3.0, 10.0)):
        for rr, (key, sd, title, ylab) in enumerate((("inliers_mean", "inliers_std", "Inliers", "count"),
                                                     ("cp_error_mean_px", "cp_error_std_px", "Check-point error", "pixels"))):
            ax = axes[rr, c]
            for col, pair in zip(SERIES, pairs):
                sel = [r for r in rows if r["tau_px"] == tau and r["pair"] == pair]
                ax.errorbar([str(r["iters"]) for r in sel], [r[key] for r in sel], yerr=[r[sd] for r in sel],
                            color=col, marker="o", markersize=6, linewidth=2, capsize=4, label=f"pair {pair}")
            style_axes(ax, f"{title}, tau = {tau:g} px", ylab)
            if rr == 1:
                ax.set_xlabel("RANSAC rounds (bars: std over 10 runs)", color=INK2, fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(d, "E4_plot.png"), dpi=150); plt.close(fig)
    print("E4 RANSAC (10 runs each): inliers mean +- std | check-point error mean +- std (px)")
    for r in rows:
        print(f"  rounds {r['iters']:>3} tau {r['tau_px']:>4g}  {r['pair']}  inliers {r['inliers_mean']:7.1f} +- {r['inliers_std']:5.1f} | "
              f"error {r['cp_error_mean_px']:7.2f} +- {r['cp_error_std_px']:6.2f}  (max {r['cp_error_max_px']})")
    print(f"-> {d}/E4_table.csv, E4_stats.json, E4_plot.png")
    return rows


# ---------- E5: warping ----------

def run_e5(frames="frames/set1", detector="harris", **_):
    """E5: forward vs inverse warping, nearest vs bilinear. Holes = canvas pixels inside a frame's
    warped outline (polygon of its 4 warped corners) that received no value. Counted per frame."""
    from pano.chain import chain_homographies, reference_index, canvas_for
    from pano.warp import warp_inverse, warp_forward
    from pano.homography import apply_h_w
    import time
    d = out_dir("E5")
    files, color, gray = load_frames(frames)
    _, P = _pairwise(gray, detector)
    Hs = [p["H"] for p in P]
    r = reference_index(len(color), "middle")
    Hr = chain_homographies(Hs, r)
    T, size = canvas_for([c.shape[:2] for c in color], Hr)
    rows, crops = [], {}
    for k, img in enumerate(color):
        Hk = T @ Hr[k]
        h, w = img.shape[:2]
        c, wc = apply_h_w(Hk, np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float))
        outline = np.zeros((size[1], size[0]), np.uint8)
        if np.all(wc > 0):
            cv2.fillPoly(outline, [np.round(c).astype(np.int32)], 1)
        outline = outline.astype(bool)
        for method in ("forward", "inverse"):
            for interp in ("nearest", "bilinear"):
                t = time.time()
                wimg, mask = (warp_forward if method == "forward" else warp_inverse)(img, Hk, size, interp)
                dt = time.time() - t
                er = cv2.erode(outline.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)   # ignore the 1-px rim
                holes = int((er & ~mask).sum())
                rows.append({"frame": k, "method": method, "interp": interp, "outline_px": int(er.sum()),
                             "holes": holes, "hole_fraction": round(holes / max(er.sum(), 1), 5), "seconds": round(dt, 2)})
                if k == 0:
                    crops[(method, interp)] = (wimg, mask, c)
    save_csv(os.path.join(d, "E5_table.csv"), rows)
    save_json(os.path.join(d, "E5_stats.json"), {"settings": {"detector": detector, "reference": r, "canvas": list(size),
              "holes": "pixels inside the eroded warped outline with no value"}, "rows": rows})
    # figure: the same crop of frame 0 (its most stretched part, the outer edge) for the 4 methods
    wimg, mask, c = crops[("inverse", "bilinear")]
    xs, ys = c[:, 0], c[:, 1]
    cx, cy = int(np.clip(xs.min() + 220, 120, size[0] - 120)), int(np.clip((ys.min() + ys.max()) / 2, 120, size[1] - 120))
    tiles = []
    for (method, interp) in (("forward", "nearest"), ("forward", "bilinear"), ("inverse", "nearest"), ("inverse", "bilinear")):
        wimg, mask, _ = crops[(method, interp)]
        t = (np.clip(wimg[cy - 90:cy + 90, cx - 120:cx + 120], 0, 1) * 255).astype(np.uint8).copy()
        holes = ~mask[cy - 90:cy + 90, cx - 120:cx + 120]
        t[holes] = (255, 0, 255)                                         # holes in magenta
        t = cv2.resize(t, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(t, (0, 0), (t.shape[1], 30), (255, 255, 255), -1)
        cv2.putText(t, f"{method} + {interp}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
        tiles.append(t)
    sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    cv2.imwrite(os.path.join(d, "E5_crops_frame0.png"), sheet)
    print("E5 warping: holes inside each frame's warped outline (magenta in E5_crops_frame0.png)")
    for r_ in rows:
        print(f"  frame {r_['frame']}  {r_['method']:8s} {r_['interp']:8s} holes {r_['holes']:>8} "
              f"({100 * r_['hole_fraction']:.2f}% of {r_['outline_px']})  {r_['seconds']} s")
    print(f"-> {d}/E5_table.csv, E5_stats.json, E5_crops_frame0.png")
    return rows


# ---------- E6: blending band ----------

def run_e6(frames="frames/set1", detector="harris", **_):
    """E6: blend band 0 (hard seam) / 10 / 50 / 200 px / whole overlap. Saves each panorama, crops
    of the same seam region side by side, and a seam-step measure: the mean absolute colour jump
    between the pixels 1 px left and right of each overlap's centre line (a hard seam shows as a jump)."""
    from pano.chain import chain_homographies, reference_index, canvas_for
    from pano.warp import warp_inverse
    from pano.blend import blend_alpha
    d = out_dir("E6")
    files, color, gray = load_frames(frames)
    _, P = _pairwise(gray, detector)
    Hr = chain_homographies([p["H"] for p in P], reference_index(len(color), "middle"))
    T, size = canvas_for([c.shape[:2] for c in color], Hr)
    warped = [warp_inverse(img, T @ Hr[k], size) for k, img in enumerate(color)]
    bands = [0, 10, 50, 200, "full"]
    rows, panos, seams = [], {}, []
    for band in bands:
        pano, pm = warped[0]
        steps = []
        for k in range(1, len(warped)):
            wimg, wm = warped[k]
            ov = pm & wm
            new, nm, alpha = blend_alpha(pano, pm, wimg, wm, band)
            ys = np.nonzero(ov.any(1))[0]
            if band == 0 and len(seams) < len(warped) - 1:
                yy = ys[len(ys) // 2]; xx = np.nonzero(ov[yy])[0]
                seams.append((int((xx.min() + xx.max()) // 2), int(yy)))
            for y in ys[::4]:
                xx = np.nonzero(ov[y])[0]; mid = int((xx.min() + xx.max()) // 2)
                if 1 <= mid < size[0] - 1:
                    steps.append(float(np.abs(new[y, mid + 1] - new[y, mid - 1]).mean()))
            pano, pm = new, nm
        name = f"band_{band}"
        cv2.imwrite(os.path.join(d, f"E6_panorama_{name}.jpg"), np.clip(pano * 255 + 0.5, 0, 255).astype(np.uint8))
        panos[band] = pano
        rows.append({"band": str(band), "seam_step_mean": round(float(np.mean(steps)) * 255, 2)})
    # crops around each seam, one row per band
    sheet_rows = []
    for band in bands:
        tiles = []
        for (sx, sy) in seams:
            x0, y0 = max(sx - 150, 0), max(sy - 110, 0)
            t = (np.clip(panos[band][y0:y0 + 220, x0:x0 + 300], 0, 1) * 255).astype(np.uint8).copy()
            t = cv2.copyMakeBorder(t, 0, 220 - t.shape[0], 0, 300 - t.shape[1], cv2.BORDER_CONSTANT)
            tiles.append(t)
        row = np.hstack(tiles)
        lab = np.full((row.shape[0], 120, 3), 255, np.uint8)
        cv2.putText(lab, f"band {band}", (8, row.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2, cv2.LINE_AA)
        sheet_rows.append(np.hstack([lab, row]))
    cv2.imwrite(os.path.join(d, "E6_seams.png"), np.vstack(sheet_rows))
    save_csv(os.path.join(d, "E6_table.csv"), rows)
    save_json(os.path.join(d, "E6_stats.json"), {"settings": {"detector": detector, "seam_centres_canvas_px": seams,
              "seam_step": "mean |colour(x+1) - colour(x-1)| at the overlap centre line, 0-255 scale"}, "rows": rows})
    print("E6 blending: seam step at the overlap centre line (0-255; a hard seam shows as a jump)")
    for r_ in rows:
        print(f"  band {r_['band']:>5}: {r_['seam_step_mean']}")
    print(f"-> {d}/E6_table.csv, E6_seams.png (rows = bands, columns = the 3 seams), E6_panorama_band_*.jpg")
    return rows


# ---------- E7: frame interval ----------

def run_e7(video="set1.mp4", detector="harris", steps=(5, 15, 30, 60), **_):
    """E7: frames every 5 / 15 / 30 / 60 video frames between the check-point frames.
    The check points were picked on source frames 4, 335, 727, 930 (frames/set1/summary.json).
    For each segment (4->335, 335->727, 727->930) and each interval N, the frames
    start, start+N, ..., end are taken from the video (same reduction as extract_frames.py),
    their pairwise homographies are chained into start->end, and that chained H is scored on the
    segment's check points. The last segment ends at the last frame (930): its error is the
    accumulated error at the last frame. Frames are saved under frames/E7/every<N>/."""
    import sys
    from extract_frames import downsample
    plt = _plt()
    d = out_dir("E7")
    if not os.path.exists(video):
        print(f"E7 needs the Set 1 video: {video} not found. Put set1.mp4 in this folder or pass --video.")
        return []
    with open("frames/set1/summary.json", encoding="utf-8") as f:
        src = json.load(f)["selection"]["chosen_src_frames"]
    cps = load_checkpoints()
    segs = [(f"{i}-{i + 1}", src[i], src[i + 1]) for i in range(len(src) - 1)]
    want = set()
    for _, a, b in segs:
        for n in steps:
            want |= set(range(a, b, n)) | {b}
    cap = cv2.VideoCapture(video); frames_ = {}; i = 0
    while True:
        ok, fr = cap.read()
        if not ok or i > max(want):
            break
        if i in want:
            small = downsample(fr, 1280)
            frames_[i] = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            for n in steps:
                if any(i in set(range(a, b, n)) | {b} for _, a, b in segs):
                    p = os.path.join("frames", "E7", f"every{n}"); os.makedirs(p, exist_ok=True)
                    cv2.imwrite(os.path.join(p, f"src_{i:04d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
        i += 1
    cap.release()
    feats = {}
    def feat(k):
        if k not in feats:
            feats[k] = features(frames_[k], detector)
        return feats[k]
    rows = []
    for n in steps:
        for seg, a, b in segs:
            idx = list(range(a, b, n)) + [b]
            Hc = np.eye(3); inl_list = []
            for s0, s1 in zip(idx[:-1], idx[1:]):
                (xa, da), (xb, db) = feat(s0), feat(s1)
                m, _ = match_ratio(da, db, 0.75)
                H, inl, info = ransac(xa[m[:, 0]], xb[m[:, 1]], 500, 3.0, seed=0)
                Hc = H @ Hc; inl_list.append(info["inliers"])
            rows.append({"every": n, "segment": seg, "src_from": a, "src_to": b, "pairs_chained": len(idx) - 1,
                         "inliers_mean": round(float(np.mean(inl_list)), 1), "inliers_min": int(np.min(inl_list)),
                         "accumulated_error_px": round(checkpoint_error(Hc / Hc[2, 2], cps[seg]), 2)})
            print(f"  every {n:>2}  segment {seg} ({a}->{b}): {len(idx) - 1:>3} pairs, inliers mean {rows[-1]['inliers_mean']:6.1f} "
                  f"min {rows[-1]['inliers_min']:4d}, accumulated check-point error {rows[-1]['accumulated_error_px']:7.2f} px")
    save_csv(os.path.join(d, "E7_table.csv"), rows)
    save_json(os.path.join(d, "E7_stats.json"), {"settings": {"video": video, "detector": detector, "steps": list(steps),
              "source_frames": src, "frames_saved": "frames/E7/every<N>/"}, "rows": rows})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, title, ylab in ((axes[0], "inliers_mean", "Inliers per pair (mean)", "count"),
                                 (axes[1], "accumulated_error_px", "Accumulated check-point error of the chain", "pixels (log)")):
        for col, (seg, _, _) in zip(SERIES, segs):
            sel = [r for r in rows if r["segment"] == seg]
            ax.plot([str(r["every"]) for r in sel], [r[key] for r in sel], color=col, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, linewidth=2,
                    label=f"segment {seg}" + (" (ends at last frame)" if seg == segs[-1][0] else ""))
        if key == "accumulated_error_px":
            ax.set_yscale("log")
        ax.set_xlabel("frame interval N", color=INK2, fontsize=9)
        style_axes(ax, title, ylab)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(d, "E7_plot.png"), dpi=150); plt.close(fig)
    print(f"-> {d}/E7_table.csv, E7_stats.json, E7_plot.png")
    return rows


# ---------- E8: reference frame ----------

def run_e8(frames="frames/set1", detector="harris", **_):
    """E8: reference = first frame vs middle frame. Measures: canvas size, and for every frame its
    area on the canvas divided by its own area (how much the plane stretches it); a frame that
    reaches past 90 deg from the reference (w <= 0) or past the canvas cap is flagged."""
    from pano.chain import chain_homographies, reference_index, canvas_for
    from pano.warp import warp_inverse
    from pano.blend import blend_alpha
    from pano.homography import apply_h_w
    d = out_dir("E8")
    files, color, gray = load_frames(frames)
    _, P = _pairwise(gray, detector)
    Hs = [p["H"] for p in P]
    rows = []
    for mode in ("first", "middle"):
        r = reference_index(len(color), mode)
        Hr = chain_homographies(Hs, r)
        T, size = canvas_for([c.shape[:2] for c in color], Hr)
        pano, pm = None, None
        for k, img in enumerate(color):
            h, w = img.shape[:2]
            wimg, wm = warp_inverse(img, T @ Hr[k], size)
            _, wc = apply_h_w(Hr[k], np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float))
            rows.append({"reference": f"{mode} (frame {r})", "frame": k, "canvas_w": size[0], "canvas_h": size[1],
                         "area_ratio": round(float(wm.sum()) / (h * w), 2), "crosses_90deg": bool(np.any(wc <= 0))})
            pano, pm = (wimg, wm) if pano is None else blend_alpha(pano, pm, wimg, wm, "full")[:2]
        cv2.imwrite(os.path.join(d, f"E8_panorama_ref_{mode}.jpg"), np.clip(pano * 255 + 0.5, 0, 255).astype(np.uint8))
        prev = cv2.resize(np.clip(pano * 255, 0, 255).astype(np.uint8), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(d, f"E8_preview_ref_{mode}.jpg"), prev)
    save_csv(os.path.join(d, "E8_table.csv"), rows)
    save_json(os.path.join(d, "E8_stats.json"), {"settings": {"detector": detector,
              "canvas_cap": "2 frame widths / 1 frame height on each side of the reference (chain.canvas_for)",
              "area_ratio": "pixels the frame covers on the canvas / its own pixels (cut at the cap)"}, "rows": rows})
    print("E8 reference frame: canvas size and area ratio of each frame")
    for r_ in rows:
        print(f"  ref {r_['reference']:18s} canvas {r_['canvas_w']} x {r_['canvas_h']}  frame {r_['frame']}: "
              f"area x{r_['area_ratio']}" + ("  (crosses 90 deg)" if r_["crosses_90deg"] else ""))
    print(f"-> {d}/E8_table.csv, E8_panorama_ref_first.jpg, E8_panorama_ref_middle.jpg (+ previews)")
    return rows


# ---------- E9: parallax (Set 2) ----------

def run_e9(frames="frames/set2", detector="harris", **_):
    """E9: the same pipeline on Set 2 (walking sideways, near object). For each detector: matches,
    inliers, and every match drawn coloured by its distance to the RANSAC homography (green < 3 px,
    yellow < 20 px, red beyond), so it shows where one homography cannot fit (near vs far).
    Also the overlay of the two frames with that H."""
    from pano.pipeline import stitch
    d = out_dir("E9")
    if frames == "frames/set1":
        frames = "frames/set2"
    files, color, gray = load_frames(frames)
    rows = []
    for det in ("harris", "sift"):
        F, P = _pairwise(gray, det)
        p = P[0]; info = p["info"]
        err = transfer_err = np.linalg.norm(apply_h(p["H"], p["pa"]) - p["pb"], axis=1)
        A8 = (color[0] * 255).astype(np.uint8); B8 = (color[1] * 255).astype(np.uint8)
        vis = np.hstack([A8, B8]); W = A8.shape[1]
        for (x0, y0), (x1, y1), e in zip(p["pa"], p["pb"], err):
            c = (60, 170, 0) if e < 3 else ((0, 200, 255) if e < 20 else (40, 40, 230))
            cv2.line(vis, (int(x0), int(y0)), (int(x1) + W, int(y1)), c, 1, cv2.LINE_AA)
            cv2.circle(vis, (int(x0), int(y0)), 4, c, 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(d, f"E9_matches_{det}.png"), cv2.resize(vis, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        rows.append({"detector": det, "keypoints_a": len(F[0][0]), "keypoints_b": len(F[1][0]), "matches": info["matches"],
                     "inliers": info["inliers"], "inlier_ratio": round(info["inlier_ratio"], 3),
                     "matches_within_3px": int((err < 3).sum()), "matches_3_to_20px": int(((err >= 3) & (err < 20)).sum()),
                     "matches_over_20px": int((err >= 20).sum())})
        try:
            pano, _, _ = stitch(color, [p["H"]], "first")
            cv2.imwrite(os.path.join(d, f"E9_overlay_{det}.jpg"), np.clip(pano * 255 + 0.5, 0, 255).astype(np.uint8))
        except ValueError as ex:
            rows[-1]["overlay"] = f"failed: {ex}"
    save_csv(os.path.join(d, "E9_table.csv"), rows)
    save_json(os.path.join(d, "E9_stats.json"), {"settings": {"frames": frames}, "rows": rows})
    print("E9 Set 2 (parallax)")
    for r_ in rows:
        print(f"  {r_['detector']:6s} key-points {r_['keypoints_a']}/{r_['keypoints_b']}, matches {r_['matches']}, inliers {r_['inliers']} "
              f"({100 * r_['inlier_ratio']:.0f}%); distance to H: <3 px {r_['matches_within_3px']}, 3-20 px {r_['matches_3_to_20px']}, "
              f">20 px {r_['matches_over_20px']}" + (f"  overlay {r_['overlay']}" if 'overlay' in r_ else ""))
    print(f"-> {d}/E9_table.csv, E9_matches_<detector>.png, E9_overlay_<detector>.jpg")
    return rows


EXPERIMENTS = {"E1a": run_e1a, "E1b": run_e1b, "E2": run_e2, "E3": run_e3, "E4": run_e4,
               "E5": run_e5, "E6": run_e6, "E7": run_e7, "E8": run_e8, "E9": run_e9}


def run_all(**kw):
    """Every experiment in order, with the final code (the numbers in the report)."""
    for name, fn in EXPERIMENTS.items():
        print(f"\n===== {name} =====")
        fn(**kw)
