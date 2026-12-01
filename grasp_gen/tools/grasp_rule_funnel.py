#!/usr/bin/env python
"""
grasp_rule_funnel.py
--------------------
Replay the 3D grasp pipeline and *record every step of the rule ladder*,
so the effect of each rule on the candidate set becomes visible.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = ROOT / "Files"
for _p in (str(ROOT), str(AGENT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import main as entry  # noqa: E402  (reuse load_geometry / prepare_pipeline_points)
from grasp2d import load_config  # noqa: E402
from grasp3d import (  # noqa: E402
    GRASP_RULES,
    VIEW_COLORS,
    preprocess_depth,
    render_multi_angle_3d,
)
from view_plot import ALL_VIEWS as VIEWS, build_view, get_view_axes


PRE_STAGES = (
    ("P01", "3D pose reconstruction"),
    ("P02", "Gripper + annotation geometry built"),
)
POOL = "POOL"
FINAL = "FINAL"
QUOTA = "QUOTA"

STAGE_TITLES = {
    POOL: "2D candidate pool",
    FINAL: "Final grasp proposals",
    QUOTA: "Not evaluated (view quota full)",
    "R00": "Validator exception (treated as reject)",
}
STAGE_TITLES.update(dict(PRE_STAGES))
STAGE_TITLES.update(dict(GRASP_RULES))

POOL_GROUP = (POOL,) + tuple(sid for sid, _ in PRE_STAGES)

# Both mesh and pointcloud branches now use the unified KD-tree rule ladder
ACTIVE_RULE_IDS = tuple(rid for rid, _ in GRASP_RULES)
MESH_RULES = ACTIVE_RULE_IDS
CLOUD_RULES = ACTIVE_RULE_IDS

_PALETTE = plt.get_cmap("tab20")


def _darken_light(rgba, lum_threshold=0.55, factor=0.68):
    r, g, b, a = (float(c) for c in rgba)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if lum > lum_threshold:
        r, g, b = r * factor, g * factor, b * factor
    return (r, g, b, a)


_RULE_PALETTE_IDS = [i for i in range(20) if i not in (4, 5)]
_RULE_PALETTE_EXTRA = [(0.13, 0.75, 0.85, 1.0), (0.00, 0.45, 0.55, 1.0)]


def _rule_color(idx):
    """Colour for the ``idx``-th rule (0-based), never a survivor green."""
    if idx < len(_RULE_PALETTE_IDS):
        return _darken_light(_PALETTE(_RULE_PALETTE_IDS[idx]))
    return _RULE_PALETTE_EXTRA[(idx - len(_RULE_PALETTE_IDS)) % len(_RULE_PALETTE_EXTRA)]


RULE_COLORS = {rid: _rule_color(i) for i, (rid, _) in enumerate(GRASP_RULES)}
RULE_COLORS["P01"] = (0.46, 0.46, 0.50, 1.0)
RULE_COLORS["P02"] = (0.24, 0.24, 0.28, 1.0)
RULE_COLORS["POOL"] = (0.62, 0.62, 0.62, 1.0)
RULE_COLORS["QUOTA"] = (0.78, 0.78, 0.78, 1.0)
RULE_COLORS[FINAL] = (0.05, 0.80, 0.28, 1.0)
OK_COLOR = RULE_COLORS[FINAL]


def _bgr(rgba):
    """matplotlib RGBA (0..1) -> OpenCV BGR uint8 tuple."""
    r, g, b = (int(round(float(c) * 255.0)) for c in rgba[:3])
    return (b, g, r)


def _hex(rgba):
    return "#%02x%02x%02x" % tuple(int(round(float(c) * 255.0)) for c in rgba[:3])


def _branch_rules(kind):
    return MESH_RULES if kind == "mesh" else CLOUD_RULES


def _fmt_mm(value_m):
    if value_m is None:
        return "-"
    return f"{float(value_m) * 1000.0:.1f}"


# ---------------------------------------------------------------------------
# 1. Replay the pipeline and record the fate of every candidate
# ---------------------------------------------------------------------------
def _evaluate_candidate(
    *,
    grasp_item,
    view_name,
    view_data,
    clean_depth,
    cfg,
    kdtree,
    cloud_pts,
    all_view_looks,
    accepted_in_view,
    top_k,
    evaluate_all=False,
    build_geom=True,
):
    """Record the fate of one 2D candidate via main.evaluate_candidate_3d."""
    cx, cy, theta, w = grasp_item["grasp"]
    rec = {
        "view": view_name,
        "rank": int(grasp_item["rank"]),
        "cx": float(cx),
        "cy": float(cy),
        "theta": float(theta),
        "w": float(w),
        "hole_aware": bool(grasp_item.get("hole_Aware", False)),
        "stage": None,
        "detail": "",
        "failed_rules": [],
        "w_3d": None,
        "z_center": None,
        "center_world": None,
        "n_world": None,
        "segments_world": None,
        "grasp_geometry": None,
    }

    if not evaluate_all and accepted_in_view >= top_k:
        rec["stage"] = QUOTA
        rec["detail"] = f"view already holds {top_k} grasps - candidate never evaluated"
        return rec

    verdict = entry.evaluate_candidate_3d(
        grasp_item,
        view_name=view_name,
        view_data=view_data,
        clean_depth=clean_depth,
        cfg=cfg,
        kdtree=kdtree,
        cloud_pts=cloud_pts,
        all_view_looks=all_view_looks,
        evaluate_all=evaluate_all,
        build_geom=build_geom,
    )
    rec["stage"] = verdict["stage"]
    rec["detail"] = verdict["detail"]
    failed_dict = verdict.get("failed_rules") or {}
    rec["failed_rules"] = [rid for rid, _ in GRASP_RULES if rid in failed_dict]
    if not rec["failed_rules"] and rec["stage"] in dict(GRASP_RULES):
        rec["failed_rules"] = [rec["stage"]]

    pose = verdict["pose"]
    if pose is not None:
        rec["w_3d"] = float(pose["w_3d"])
        rec["z_center"] = float(pose["z_center"])
    if verdict["center_world"] is not None:
        rec["center_world"] = [float(v) for v in verdict["center_world"]]
    if verdict["n_world"] is not None:
        rec["n_world"] = [float(v) for v in verdict["n_world"]]
    rec["segments_world"] = verdict["segments_world"]
    rec["grasp_geometry"] = verdict["grasp_geometry"]
    return rec


def collect_records(
    input_file,
    config_file=None,
    mask_method=None,
    views=VIEWS,
    no_align=False,
    provider_kwargs=None,
    cfg_overrides=None,
    mode="object",
    evaluate_all=False,
    build_geom=True,
):
    """Run the object-mode pipeline once, capturing a trace per candidate."""
    cfg = load_config(config_file)
    for key, value in dict(cfg_overrides or {}).items():
        if value is not None:
            setattr(cfg, key, value)

    mask_method = mask_method or getattr(cfg, "mask_method", "silhouette")
    p_kwargs = dict(provider_kwargs or {})
    if no_align:
        p_kwargs["no_align"] = True
    entry.set_random_seeds(int(getattr(cfg, "random_seed", 42)))

    print(f"\n[1/4] Loading geometry: {input_file}")
    kind, geometry = entry.load_geometry(input_file)
    extent = geometry.get_max_bound() - geometry.get_min_bound()
    if np.max(extent) > 2.0:
        geometry.scale(0.001, center=(0, 0, 0))
        print("  -> millimetre CAD units detected; scaled to metres (x0.001)")
    points, colors = entry.prepare_pipeline_points(kind, geometry)
    print(f"  -> {kind}, {len(points)} projection points, mask method '{mask_method}'")

    mode = mode or getattr(cfg, "mode", "auto")
    if mode == "scene" or (
        mode == "auto" and entry.is_scene_point_cloud(points, ply_path=input_file)
    ):
        raise SystemExit(
            f"'{input_file}' is handled by main.run_pipeline's tabletop-scene "
            "branch (run_scene_pipeline), which this object-mode tracer does not "
            "reproduce. Re-run main.py with --mode object to compare."
        )

    camera_angle_rad = 0.0
    if not p_kwargs.get("no_align", False):
        camera_angle_rad = float(entry.get_xy_rotation_angle(geometry))

    collision_ctx = entry.build_object_collision_context(geometry, points, cfg)
    kdtree = collision_ctx["kdtree"]
    cloud_pts = collision_ctx.get("cloud_pts", np.asarray(points, dtype=np.float64))

    provider = entry.build_mask_provider(mask_method, p_kwargs, cfg)
    all_view_looks = {v: get_view_axes(v, angle_rad=camera_angle_rad)[2] for v in views}

    candidate_k = getattr(cfg, "candidate_pool_size", 12)
    top_k = int(getattr(cfg, "top_k", 6))

    print(
        f"[2/4] Replaying the rule ladder "
        f"({kind} branch: {', '.join(_branch_rules(kind))})"
    )
    records = []
    view_frames = {}
    for view_name in views:
        print(f"\n--- {view_name.upper()} view " + "-" * 46)
        try:
            view_data = build_view(
                points,
                colors,
                view=view_name,
                cfg=cfg,
                angle_rad=camera_angle_rad,
                clean_outliers=False,
            )
        except TypeError:
            view_data = build_view(
                points,
                colors,
                view=view_name,
                cfg=cfg,
                angle_rad=camera_angle_rad,
            )

        rgb, candidates = entry.generate_dual_mask_grasps_for_view(
            input_file,
            view_name=view_name,
            view_data=view_data,
            config_path=config_file,
            mask_method=mask_method,
            provider_kwargs=p_kwargs,
            provider=provider,
            cfg=cfg,
            points=points,
            colors=colors,
            angle_rad=camera_angle_rad,
            candidate_k=candidate_k,
        )
        clean_depth = preprocess_depth(
            view_data["depth"],
            ground_tol=getattr(cfg, "ground_tol", 0.003),
            kernel_size=getattr(cfg, "morph_kernel_size", 5),
            bilateral_d=getattr(cfg, "bilateral_d", 9),
            bilateral_sigma_color=getattr(cfg, "bilateral_sigma_color", 0.02),
            bilateral_sigma_space=getattr(cfg, "bilateral_sigma_space", 5),
        )
        view_frames[view_name] = {"rgb": rgb, "mask": view_data["mask"]}

        accepted_in_view = 0
        for item in candidates:
            rec = _evaluate_candidate(
                grasp_item=item,
                view_name=view_name,
                view_data=view_data,
                clean_depth=clean_depth,
                cfg=cfg,
                kdtree=kdtree,
                cloud_pts=cloud_pts,
                all_view_looks=all_view_looks,
                accepted_in_view=accepted_in_view,
                top_k=top_k,
                evaluate_all=evaluate_all,
                build_geom=build_geom,
            )
            if rec["stage"] == FINAL:
                accepted_in_view += 1
            records.append(rec)
        kept = sum(1 for r in records if r["view"] == view_name and r["stage"] == FINAL)
        print(f"  {view_name:<12} {len(candidates):>3} candidates -> {kept:>3} final grasps")

    return {
        "records": records,
        "kind": kind,
        "geometry": geometry,
        "cfg": cfg,
        "mask_method": mask_method,
        "view_frames": view_frames,
        "views": list(views),
        "world_points": np.asarray(points, dtype=float),
        "camera_angle_rad": camera_angle_rad,
        "points_count": int(len(points)),
    }


# ---------------------------------------------------------------------------
# 2. Aggregate the traces into funnel / per-rule / per-view summaries
# ---------------------------------------------------------------------------
def summarise(records, views):
    """Cumulative funnel + per-rule + per-view elimination counts."""
    evaluated = [r for r in records if r["stage"] != QUOTA]
    skipped = len(records) - len(evaluated)
    counts = Counter(r["stage"] for r in evaluated)

    ordered_ids = [POOL] + [sid for sid, _ in PRE_STAGES] + [rid for rid, _ in GRASP_RULES]
    stages = []
    remaining = len(evaluated)
    stages.append({
        "id": POOL,
        "title": STAGE_TITLES[POOL],
        "entering": remaining,
        "eliminated": 0,
        "remaining": remaining,
    })
    for sid in ordered_ids[1:]:
        entering = remaining
        eliminated = int(counts.get(sid, 0))
        remaining -= eliminated
        stages.append({
            "id": sid,
            "title": STAGE_TITLES[sid],
            "entering": entering,
            "eliminated": eliminated,
            "remaining": remaining,
        })

    per_view = {}
    for view_name in views:
        view_recs = [r for r in records if r["view"] == view_name]
        view_eval = [r for r in view_recs if r["stage"] != QUOTA]
        view_counts = Counter(r["stage"] for r in view_eval)
        per_view[view_name] = {
            "candidates": len(view_recs),
            "evaluated": len(view_eval),
            "skipped": len(view_recs) - len(view_eval),
            "hole_aware_candidates": sum(1 for r in view_recs if r.get("hole_aware")),
            "final": int(view_counts.get(FINAL, 0)),
            "eliminations": {sid: int(view_counts.get(sid, 0)) for sid in ordered_ids[1:]},
        }

    return {
        "total_candidates": len(records),
        "evaluated": len(evaluated),
        "skipped_by_quota": skipped,
        "hole_aware_candidates": sum(1 for r in records if r.get("hole_aware")),
        "final": int(counts.get(FINAL, 0)),
        "stages": stages,
        "stage_order": ordered_ids,
        "counts": {sid: int(counts.get(sid, 0)) for sid in ordered_ids[1:]},
        "per_view": per_view,
    }


# ---------------------------------------------------------------------------
# 3. Plots
# ---------------------------------------------------------------------------
def _save(fig, path):
    fig.savefig(
        path,
        dpi=int(fig.dpi) if fig.dpi else 130,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)
    print(f"  -> {path}")
    return path


def plot_funnel(summary, model_name, kind, path):
    """Left: cumulative survivors per stage. Right: eliminations per stage."""
    stages = summary["stages"]
    total = stages[0]["entering"]
    final = stages[-1]["remaining"]

    labels = [f"{s['id']}  {s['title']}" for s in stages]
    remaining = np.array([s["remaining"] for s in stages], dtype=float)
    colors = [_hex(RULE_COLORS.get(s["id"], (0.5, 0.5, 0.5, 1.0))) for s in stages]
    y = np.arange(len(stages))[::-1]

    fig = plt.figure(figsize=(16.0, 9.2), dpi=130)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.30)

    ax = fig.add_subplot(gs[0, 0])
    ax.barh(y, remaining, color=colors, edgecolor="black", linewidth=0.45, height=0.70)
    ax.plot(remaining, y, color="black", linewidth=0.8, alpha=0.35, zorder=1)
    for yi, s in zip(y, stages):
        alive = s["remaining"]
        txt = f"{alive}"
        if s["eliminated"]:
            pct = 100.0 * s["eliminated"] / s["entering"] if s["entering"] else 0.0
            txt += f"   (-{s['eliminated']}, {pct:.0f}% of {s['entering']})"
        ax.text(alive + max(total, 1) * 0.012, yi, txt, va="center", fontsize=8.4, color="black")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.set_xlim(0, max(total, 1) * 1.34)
    ax.set_xlabel("candidates still alive")
    ax.set_title(
        f"{total} 2D candidates -> {final} final 3D grasps\n"
        f"cumulative survivors after each stage",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.30, linestyle=":")
    ax.axvline(total, color="grey", linewidth=0.8, linestyle="--", alpha=0.7)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax2 = fig.add_subplot(gs[0, 1])
    real = [(s, c) for s, c in zip(stages, colors) if s["eliminated"]]
    if not real:
        ax2.text(0.5, 0.5, "no candidate was eliminated", ha="center", va="center", fontsize=12)
        ax2.axis("off")
    else:
        yy = np.arange(len(real))[::-1]
        vals = [s["eliminated"] for s, _ in real]
        ax2.barh(yy, vals, color=[c for _, c in real], edgecolor="black", linewidth=0.45, height=0.68)
        for yi, (s, _) in zip(yy, real):
            ax2.text(
                s["eliminated"] + max(vals) * 0.02,
                yi,
                f"{s['eliminated']}  "
                f"({100.0 * s['eliminated'] / max(s['entering'], 1):.0f}% of entering)",
                va="center",
                fontsize=8.2,
            )
        ax2.set_yticks(yy)
        ax2.set_yticklabels([s["id"] for s, _ in real], fontsize=9.0, fontweight="bold")
        ax2.set_xlim(0, max(vals) * 1.42)
        ax2.set_xlabel("candidates eliminated by this stage")
        ax2.set_title("Where candidates die", fontsize=11.5, fontweight="bold")
        ax2.grid(axis="x", alpha=0.30, linestyle=":")
        for spine in ("top", "right"):
            ax2.spines[spine].set_visible(False)

    fig.text(
        0.01,
        0.01,
        f"active rules: {', '.join(_branch_rules(kind))}   |   "
        f"{summary['skipped_by_quota']} candidates never evaluated because "
        f"the per-view top_k quota was already full",
        fontsize=8.0,
        color="#444444",
    )
    fig.suptitle(
        f"3D grasp validator rule funnel - {model_name}",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    return _save(fig, path)


def _concat_panels(panels, gap=8, bg=(28, 28, 30)):
    if not panels:
        return np.full((10, 10, 3), bg, np.uint8)
    h = max(p.shape[0] for p in panels)
    parts = []
    for i, p in enumerate(panels):
        if p.shape[0] < h:
            p = cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=bg)
        if i:
            parts.append(np.full((h, gap, 3), bg, np.uint8))
        parts.append(p)
    return np.hstack(parts)


def _stack_panels(panels, gap=8, bg=(28, 28, 30)):
    if not panels:
        return np.full((10, 10, 3), bg, np.uint8)
    w = max(p.shape[1] for p in panels)
    parts = []
    for i, p in enumerate(panels):
        if p.shape[1] < w:
            p = cv2.copyMakeBorder(p, 0, 0, 0, w - p.shape[1], cv2.BORDER_CONSTANT, value=bg)
        if i:
            parts.append(np.full((gap, w, 3), bg, np.uint8))
        parts.append(p)
    return np.vstack(parts)


def _banner(width, title, subtitle=None, height=46):
    img = np.full((height, width, 3), (22, 22, 26), np.uint8)
    cv2.putText(
        img,
        title,
        (10, 22 if subtitle else height // 2 + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    if subtitle:
        cv2.putText(
            img,
            subtitle,
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (170, 170, 175),
            1,
            cv2.LINE_AA,
        )
    return img


def _draw_view_panel(rgb, mask, recs, view_name, survivors_only, scale=2):
    panel = cv2.resize(
        np.asarray(rgb, dtype=np.uint8),
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )
    if survivors_only:
        panel = cv2.addWeighted(panel, 0.55, np.full_like(panel, 255), 0.45, 0.0)

    if mask is not None:
        m = (np.asarray(mask) > 0).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            cv2.drawContours(panel, [c * scale], -1, (150, 150, 150), 1, cv2.LINE_AA)

    kept = 0
    for rec in sorted(recs, key=lambda r: 0 if r["stage"] == FINAL else 1):
        alive = rec["stage"] == FINAL
        if survivors_only and not alive:
            continue
        kept += int(alive)
        ang = np.radians(rec["theta"])
        hx = 0.5 * rec["w"] * np.cos(ang)
        hy = 0.5 * rec["w"] * np.sin(ang)
        p1 = (int(round((rec["cx"] - hx) * scale)), int(round((rec["cy"] - hy) * scale)))
        p2 = (int(round((rec["cx"] + hx) * scale)), int(round((rec["cy"] + hy) * scale)))
        color = _bgr(OK_COLOR) if alive else _bgr(RULE_COLORS.get(rec["stage"], RULE_COLORS["POOL"]))
        cv2.line(panel, p1, p2, color, 3, cv2.LINE_AA)
        for pt in (p1, p2):
            cv2.circle(panel, pt, 4, color, -1, cv2.LINE_AA)
        label = str(rec["rank"])
        cv2.putText(
            panel, label, (p1[0] + 4, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 2, cv2.LINE_AA
        )
        cv2.putText(
            panel, label, (p1[0] + 4, p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA
        )

    hdr = np.full((30, panel.shape[1], 3), (38, 38, 44), np.uint8)
    if survivors_only:
        text = f"{view_name.upper()}   survivors: {kept}"
    else:
        text = f"{view_name.upper()}   candidates: {len(recs)}   kept: {kept}"
    cv2.putText(hdr, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 238), 1, cv2.LINE_AA)
    cv2.line(hdr, (0, 29), (hdr.shape[1] - 1, 29), (70, 70, 78), 1)
    return np.vstack([hdr, panel])


def _footer(width, text, height=24):
    img = np.full((height, width, 3), (22, 22, 26), np.uint8)
    cv2.putText(img, text, (10, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (185, 185, 190), 1, cv2.LINE_AA)
    return img


def _legend_strip(entries, width, cols=4, item_h=22):
    if not entries:
        return np.full((item_h + 10, width, 3), (28, 28, 30), np.uint8)
    rows = int(np.ceil(len(entries) / float(cols)))
    img = np.full((rows * item_h + 10, width, 3), (28, 28, 30), np.uint8)
    slot = width // cols
    for i, (label, color) in enumerate(entries):
        r, c = divmod(i, cols)
        x = 10 + c * slot
        y = 8 + r * item_h + item_h // 2
        cv2.rectangle(img, (x, y - 6), (x + 16, y + 7), color, -1)
        cv2.rectangle(img, (x, y - 6), (x + 16, y + 7), (0, 0, 0), 1)
        cv2.putText(img, label, (x + 24, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (225, 225, 228), 1, cv2.LINE_AA)
    return img


def plot_elimination_map(view_frames, records, model_name, kind, path, scale=2):
    """All views x 2 rows: every candidate coloured by its fate / survivors only."""
    row_all, row_kept = [], []
    total_kept, total_cand = 0, 0
    legend_counts = Counter(r["stage"] for r in records)
    for view_name in view_frames:
        frame = view_frames[view_name]
        recs = [r for r in records if r["view"] == view_name]
        total_cand += len(recs)
        total_kept += sum(1 for r in recs if r["stage"] == FINAL)
        row_all.append(_draw_view_panel(frame["rgb"], frame["mask"], recs, view_name, False, scale))
        row_kept.append(_draw_view_panel(frame["rgb"], frame["mask"], recs, view_name, True, scale))

    grid_w = _concat_panels(row_all).shape[1]
    order = [POOL] + [sid for sid, _ in PRE_STAGES] + [rid for rid, _ in GRASP_RULES]
    entries = []
    for sid in order:
        n = legend_counts.get(sid, 0)
        if sid in (POOL, FINAL) or n == 0:
            continue
        entries.append((f"{sid} {STAGE_TITLES[sid]}  x{n}", _bgr(RULE_COLORS[sid])))
    entries.append((f"FINAL surviving grasp  x{total_kept}", _bgr(OK_COLOR)))
    if legend_counts.get(QUOTA):
        entries.append((f"QUOTA not evaluated  x{legend_counts[QUOTA]}", _bgr(RULE_COLORS[QUOTA])))

    banner1 = _banner(
        grid_w,
        "Row 1 - every 2D candidate, coloured by the stage that killed it",
        "green = kept as a final 3D grasp; each bar is the 2D gripper closing direction",
    )
    banner2 = _banner(
        grid_w,
        "Row 2 - only the candidates that survive the whole rule ladder",
        f"{total_kept} of {total_cand} candidates survive",
    )

    out = _stack_panels(
        [
            banner1,
            _concat_panels(row_all),
            banner2,
            _concat_panels(row_kept),
            _legend_strip(entries, grid_w),
            _footer(
                grid_w,
                f"{model_name}   |   active rules: "
                f"{', '.join(_branch_rules(kind))}   |   "
                f"thresholds live in Files/grasp3d.py (GRASP_RULES)",
            ),
        ],
        gap=6,
    )
    cv2.imwrite(str(path), out)
    print(f"  -> {path}")
    return path


# ---------------------------------------------------------------------------
# 3b. Stage gallery - every grasp alive after each rule (3D, one panel/stage)
# ---------------------------------------------------------------------------
GALLERY_BG = "#101014"
GALLERY_REMOVED = (0.22, 0.86, 0.95)
GALLERY_CELL = (3.05, 2.85)
GALLERY_ZOOM = 1.10


def _gallery_stage_ids(kind):
    return [POOL] + [rid for rid, _ in GRASP_RULES] + [FINAL]


def _gallery_stage_title(sid):
    if sid == POOL:
        return "2D pool -> 3D pose -> gripper (P01, P02)"
    title = STAGE_TITLES.get(sid, "")
    return title.split(": ", 1)[-1] if ": " in title else title


def _panel_of(stage, pos):
    if stage in pos:
        return stage
    if stage in POOL_GROUP and POOL in pos:
        return POOL
    return None


def stage_membership(records, stage_ids):
    seq = [sid for sid in stage_ids if sid != FINAL] + [FINAL]
    pos = {sid: i for i, sid in enumerate(seq)}
    members = {}
    for sid in seq:
        alive, killed = [], []
        for rec in records:
            stage = rec["stage"]
            if stage == QUOTA:
                continue
            panel = _panel_of(stage, pos)
            if panel is None:
                continue
            if sid == FINAL:
                if stage == FINAL:
                    alive.append(rec)
                continue
            if pos[panel] > pos[sid]:
                alive.append(rec)
            elif pos[panel] == pos[sid]:
                killed.append(rec)
        members[sid] = (alive, killed)
    return members


def _plot_gripper_3d(ax, segments, color, lw=1.5, alpha=0.95, ls="-"):
    n = len(segments)
    for i, (a, b) in enumerate(segments):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        wrist = i == n - 1 and n >= 4
        ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            [a[2], b[2]],
            color=color,
            lw=lw * 0.60 if wrist else lw,
            alpha=alpha * 0.55 if wrist else alpha,
            linestyle=ls,
            solid_capstyle="round",
            clip_on=True,
        )


def _auto_gallery_cols(n_stages, lo=4, hi=5):
    best = None
    for c in range(lo, hi + 1):
        rows = int(np.ceil(n_stages / float(c)))
        score = (rows * c - n_stages, rows, -c)
        if best is None or score < best[0]:
            best = (score, c)
    return best[1]


def plot_stage_gallery(data, summary, model_name, path, cols=0, show_removed=True):
    records = data["records"]
    stage_ids = _gallery_stage_ids(data["kind"])
    members = stage_membership(records, stage_ids)
    if cols <= 0:
        cols = _auto_gallery_cols(len(stage_ids))

    pts = np.asarray(data["world_points"], dtype=float)
    if len(pts) > 4000:
        idx = np.random.default_rng(0).choice(len(pts), 4000, replace=False)
        pts = pts[idx]

    lo = np.percentile(pts, 0.5, axis=0)
    hi = np.percentile(pts, 99.5, axis=0)
    inlier_mask = np.all((pts >= lo) & (pts <= hi), axis=1)
    if np.count_nonzero(inlier_mask) >= 20:
        pts = pts[inlier_mask]
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
    pad = 0.18 * float(np.max(hi - lo))
    lo, hi = lo - pad, hi + pad
    box = np.maximum(hi - lo, 1e-6)

    rows = int(np.ceil(len(stage_ids) / float(cols)))
    cell_w, cell_h = GALLERY_CELL
    fig = plt.figure(figsize=(cols * cell_w, rows * cell_h + 1.45), facecolor=GALLERY_BG)

    for i, sid in enumerate(stage_ids):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        ax.set_facecolor(GALLERY_BG)
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],
            s=0.9,
            c="#c3cddb",
            alpha=0.50,
            linewidths=0,
            depthshade=False,
            clip_on=True,
        )

        alive, killed = members[sid]
        for rec in alive:
            segs = rec.get("segments_world")
            if segs:
                _plot_gripper_3d(
                    ax, segs, VIEW_COLORS.get(rec["view"], (1.0, 0.0, 1.0)), lw=1.45, alpha=0.95
                )
        if show_removed:
            for rec in killed:
                segs = rec.get("segments_world")
                if segs:
                    _plot_gripper_3d(
                        ax, segs, GALLERY_REMOVED, lw=1.45, alpha=0.85, ls=(0, (2.2, 1.5))
                    )
                if rec.get("center_world"):
                    c = np.asarray(rec["center_world"], dtype=float)
                    ax.scatter(
                        [c[0]],
                        [c[1]],
                        [c[2]],
                        marker="x",
                        s=26,
                        c=[GALLERY_REMOVED],
                        linewidths=1.3,
                        depthshade=False,
                        clip_on=True,
                    )

        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(lo[2], hi[2])
        try:
            ax.set_box_aspect(box, zoom=GALLERY_ZOOM)
        except TypeError:
            ax.set_box_aspect(box)
        ax.view_init(elev=24, azim=-58)
        ax.set_axis_off()

        if sid == FINAL:
            head = _hex(OK_COLOR)
        elif killed:
            head = "#f7f7fa"
        else:
            head = "#98a0aa"
        tally = f"{sid}   {len(alive)} alive"
        if killed:
            tally += f"   (-{len(killed)})"
        ax.set_title(tally, fontsize=10.4, color=head, fontweight="bold", pad=17)
        ax.text2D(
            0.5,
            1.008,
            _gallery_stage_title(sid),
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="#7fe3f2" if killed else "#8d949d",
        )

    handles = [
        Line2D([], [], color=VIEW_COLORS.get(v, (1, 0, 1)), lw=2.4, label=f"{v} view")
        for v in data["views"]
    ]
    if show_removed:
        handles.append(
            Line2D(
                [],
                [],
                color=GALLERY_REMOVED,
                lw=1.8,
                linestyle=(0, (2.2, 1.5)),
                label="removed by this rule (dashed x)",
            )
        )
    handles.append(Line2D([], [], color="#a3adbb", lw=6, alpha=0.45, label="surface points"))
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=min(len(handles), 6),
        frameon=False,
        fontsize=8.5,
        labelcolor="#e8eaee",
        bbox_to_anchor=(0.5, 0.010),
    )
    fig.suptitle(
        f"{model_name} - every grasp that is still alive after each rule",
        fontsize=13.5,
        fontweight="bold",
        color="#f2f2f4",
        y=0.985,
    )
    fig.text(
        0.5,
        0.052,
        f"{summary['total_candidates']} 2D candidates  ->  "
        f"{summary['final']} final 3D grasps   |   "
        f"active rules: {', '.join(_branch_rules(data['kind']))}",
        ha="center",
        fontsize=9,
        color="#b9bec6",
    )
    fig.subplots_adjust(left=0.005, right=0.995, top=0.905, bottom=0.075, wspace=0.01, hspace=0.05)
    return _save(fig, path)


def plot_matrix(summary, model_name, kind, path):
    """View x stage heatmap of eliminations (plus a survivors row)."""
    views = list(summary["per_view"].keys())
    stage_ids = [sid for sid, _ in PRE_STAGES] + [rid for rid, _ in GRASP_RULES]
    stage_ids = [
        sid
        for sid in stage_ids
        if any(summary["per_view"][v]["eliminations"].get(sid, 0) for v in views)
        or sid in ("P01", "P02")
    ]
    matrix = np.array(
        [[summary["per_view"][v]["eliminations"].get(sid, 0) for sid in stage_ids] for v in views],
        dtype=float,
    )
    kept = np.array([[summary["per_view"][v]["final"]] for v in views], dtype=float)
    cands = np.array([[summary["per_view"][v]["candidates"]] for v in views], dtype=float)

    fig, (ax, ax_r) = plt.subplots(
        1,
        2,
        figsize=(max(11.0, 1.55 * len(stage_ids) + 4.2), max(4.3, 0.52 * len(views) + 1.5)),
        dpi=130,
        gridspec_kw={"width_ratios": [max(4.0, len(stage_ids)), 1.25]},
    )

    cmap = plt.get_cmap("YlOrRd")
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=max(1.0, matrix.max()))
    ax.set_xticks(np.arange(len(stage_ids)))
    ax.set_xticklabels(stage_ids, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(views)))
    ax.set_yticklabels(
        [f"{v}\n({int(c)} cand)" for v, c in zip(views, cands[:, 0])], fontsize=8.5
    )
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            n = int(matrix[i, j])
            if n:
                ax.text(
                    j,
                    i,
                    str(n),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if n > 0.55 * matrix.max() else "#222222",
                    fontweight="bold",
                )
    ax.set_title(f"Eliminations per view x rule - {model_name}", fontsize=11, fontweight="bold")
    ax.set_xticks(np.arange(-0.5, len(stage_ids), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(views), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015)
    cbar.set_label("candidates eliminated", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)

    ax_r.barh(
        np.arange(len(views))[::-1], kept[:, 0], color=_hex(OK_COLOR), edgecolor="black", linewidth=0.5
    )
    for yi, (v, k) in enumerate(zip(views, kept[:, 0])):
        ax_r.text(
            k + max(kept[:, 0].max() * 0.03, 0.05),
            len(views) - 1 - yi,
            f"{int(k)}/{int(cands[yi, 0])}",
            va="center",
            fontsize=8.5,
        )
    ax_r.set_yticks(np.arange(len(views))[::-1])
    ax_r.set_yticklabels(views, fontsize=8.5)
    ax_r.set_xlim(0, max(kept[:, 0].max() * 1.35, 1.0))
    ax_r.set_xlabel("final grasps", fontsize=8.5)
    ax_r.set_title("Survivors per view", fontsize=11, fontweight="bold")
    for spine in ("top", "right"):
        ax_r.spines[spine].set_visible(False)
    ax_r.grid(axis="x", alpha=0.3, linestyle=":")

    fig.text(
        0.01,
        0.005,
        f"active rules: {', '.join(_branch_rules(kind))}",
        fontsize=8,
        color="#444444",
    )
    fig.tight_layout()
    return _save(fig, path)


def plot_scene_3d(geometry, records, model_name, path):
    """Multi-angle render of the surviving grasps in world space."""
    geoms = [
        r["grasp_geometry"]
        for r in records
        if r["stage"] == FINAL and r["grasp_geometry"] is not None
    ]
    if not geoms:
        print("  -> no surviving grasps; skipping 3D render")
        return None
    try:
        render_multi_angle_3d(
            geometry, geoms, output_path=str(path), title=f"{model_name} - surviving grasps"
        )
    except Exception as exc:
        print(f"  -> 3D render failed ({exc}); skipping")
        return None
    print(f"  -> {path}")
    return path


# ---------------------------------------------------------------------------
# 4. Reports
# ---------------------------------------------------------------------------
CSV_FIELDS = [
    "view",
    "rank",
    "cx_px",
    "cy_px",
    "theta_deg",
    "w_px",
    "w_3d_mm",
    "center_x_m",
    "center_y_m",
    "center_z_m",
    "n_world_x",
    "n_world_y",
    "n_world_z",
    "survived",
    "first_killing_stage",
    "all_failed_rules",
    "stage_title",
    "hole_aware",
    "detail",
]


def write_csv(records, path):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for rec in records:
            c = rec["center_world"] or (None, None, None)
            n = rec["n_world"] or (None, None, None)
            writer.writerow({
                "view": rec["view"],
                "rank": rec["rank"],
                "cx_px": f"{rec['cx']:.2f}",
                "cy_px": f"{rec['cy']:.2f}",
                "theta_deg": f"{rec['theta']:.2f}",
                "w_px": f"{rec['w']:.2f}",
                "w_3d_mm": _fmt_mm(rec["w_3d"]),
                "center_x_m": "" if c[0] is None else f"{c[0]:.6f}",
                "center_y_m": "" if c[1] is None else f"{c[1]:.6f}",
                "center_z_m": "" if c[2] is None else f"{c[2]:.6f}",
                "n_world_x": "" if n[0] is None else f"{n[0]:.4f}",
                "n_world_y": "" if n[1] is None else f"{n[1]:.4f}",
                "n_world_z": "" if n[2] is None else f"{n[2]:.4f}",
                "survived": int(rec["stage"] == FINAL),
                "first_killing_stage": rec["stage"],
                "all_failed_rules": " ".join(rec.get("failed_rules") or []),
                "stage_title": STAGE_TITLES.get(rec["stage"], ""),
                "hole_aware": int(rec.get("hole_aware", False)),
                "detail": rec["detail"],
            })
    print(f"  -> {path}")
    return path


def write_json(summary, records, model_info, path):
    payload = {
        "model": model_info,
        "totals": {
            "candidates": summary["total_candidates"],
            "evaluated": summary["evaluated"],
            "skipped_by_view_quota": summary["skipped_by_quota"],
            "hole_aware_candidates": summary["hole_aware_candidates"],
            "final": summary["final"],
            "acceptance_rate_pct": round(
                100.0 * summary["final"] / max(summary["evaluated"], 1), 2
            ),
        },
        "active_rule_branch": list(_branch_rules(model_info["kind"])),
        "stages": summary["stages"],
        "per_view": summary["per_view"],
        "stage_survivors": {
            sid: [f"{r['view']}#{r['rank']}" for r in alive]
            for sid, (alive, _killed) in stage_membership(
                records, _gallery_stage_ids(model_info["kind"])
            ).items()
        },
        "rule_titles": dict(GRASP_RULES),
        "candidate_traces": [
            {
                "view": r["view"],
                "rank": r["rank"],
                "w_3d_mm": None if r["w_3d"] is None else round(r["w_3d"] * 1000.0, 2),
                "center_world": r["center_world"],
                "survived": r["stage"] == FINAL,
                "first_killing_stage": r["stage"],
                "failed_rules": list(r.get("failed_rules") or []),
                "hole_aware": bool(r.get("hole_aware")),
                "detail": r["detail"],
                "gripper_segments": (
                    None
                    if r["segments_world"] is None
                    else [
                        [
                            [round(float(v), 5) for v in seg[0]],
                            [round(float(v), 5) for v in seg[1]],
                        ]
                        for seg in r["segments_world"]
                    ]
                ),
            }
            for r in records
        ],
    }
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"  -> {path}")
    return path


def write_markdown(summary, records, model_info, path, artifacts):
    kind = model_info["kind"]
    active = _branch_rules(kind)
    lines = [
        f"# Grasp rule funnel - {model_info['model']}",
        "",
        f"- input: `{model_info['input']}`",
        f"- geometry: {kind} ({model_info['points']} projection points)",
        f"- mask method: {model_info['mask_method']}",
        f"- views: {', '.join(model_info['views'])}",
        f"- active rules: {', '.join(active)}",
        f"- candidates: **{summary['total_candidates']}** "
        f"({summary['evaluated']} evaluated, {summary['skipped_by_quota']} never "
        f"evaluated because the per-view top_k quota was already full)",
        f"- hole-aware candidates: {summary['hole_aware_candidates']} "
        "(grasps found on the hole-open silhouette in views that contain a "
        "structural hole, e.g. a mug handle)",
        f"- final grasps: **{summary['final']}** "
        f"({100.0 * summary['final'] / max(summary['evaluated'], 1):.1f}% of evaluated)",
        "",
        "## Pipeline funnel",
        "",
        "| stage | description | entering | eliminated | remaining | % eliminated |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for st in summary["stages"]:
        pct = 100.0 * st["eliminated"] / st["entering"] if st["entering"] else 0.0
        lines.append(
            f"| {st['id']} | {st['title']} | {st['entering']} | "
            f"{st['eliminated']} | {st['remaining']} | {pct:.1f}% |"
        )

    if artifacts.get("stage gallery"):
        lines += [
            "",
            "## Grasps alive after each rule",
            "",
            f"`{Path(artifacts['stage gallery']).name}` renders one 3D panel per "
            "stage with **every grasp still alive after that stage** (colour = "
            "source view).",
        ]

    lines += [
        "",
        "## Eliminations per rule",
        "",
        "| rule | description | eliminated | % of evaluated pool | active here |",
        "|---|---|---:|---:|:--:|",
    ]
    for rid, title in GRASP_RULES:
        n = summary["counts"].get(rid, 0)
        pct = 100.0 * n / max(summary["evaluated"], 1)
        lines.append(
            f"| {rid} | {title} | {n} | {pct:.1f}% | "
            f"{'yes' if rid in active else 'no'} |"
        )

    lines += [
        "",
        "## Per view",
        "",
        "| view | candidates | evaluated | skipped | final | top killers |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for view_name, pv in summary["per_view"].items():
        killers = sorted(
            ((sid, n) for sid, n in pv["eliminations"].items() if n), key=lambda kv: -kv[1]
        )[:3]
        killer_txt = ", ".join(f"{sid} x{n}" for sid, n in killers) or "-"
        lines.append(
            f"| {view_name} | {pv['candidates']} | {pv['evaluated']} | "
            f"{pv['skipped']} | {pv['final']} | {killer_txt} |"
        )

    lines += ["", "## First rejections per rule (up to 3 examples)", ""]
    for rid, title in GRASP_RULES:
        hits = [r for r in records if r["stage"] == rid]
        if not hits:
            continue
        n_hits = len(hits)
        lines.append(f"**{rid} - {title}** ({n_hits} candidate{'s' if n_hits != 1 else ''})")
        lines.append("")
        for r in hits[:3]:
            lines.append(f"- `{r['view']}` rank {r['rank']}: {r['detail']}")
        lines.append("")

    lines += ["## Artifacts", ""]
    for label, p in artifacts.items():
        if p:
            lines.append(f"- {label}: `{p}`")
    lines.append("")

    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"  -> {path}")
    return path


# ---------------------------------------------------------------------------
# 5. Console output + CLI
# ---------------------------------------------------------------------------
def print_summary(summary, kind):
    active = _branch_rules(kind)
    print("\n" + "=" * 84)
    print(f"RULE FUNNEL  -  active rules: {', '.join(active)}")
    print("=" * 84)
    print(f"{'stage':<6} {'description':<46} {'in':>4} {'out':>4} {'killed':>7}")
    print("-" * 84)
    for st in summary["stages"]:
        print(
            f"{st['id']:<6} {st['title'][:46]:<46} "
            f"{st['entering']:>4} {st['remaining']:>4} {st['eliminated']:>7}"
        )
    print("-" * 84)
    print(
        f"final grasps: {summary['final']}   "
        f"never evaluated (per-view top_k quota): {summary['skipped_by_quota']}"
    )
    print("=" * 84)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Trace the 3D grasp rule funnel for one model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", "-i", required=True, help="Input 3D model (.ply, .obj, .stl, ...).")
    parser.add_argument("--config", "-c", default=None, help="Optional JSON config (default: Files/config.py).")
    parser.add_argument("--mask-method", "-m", default=None, help="Segmentation backend. Default: 'silhouette'.")
    parser.add_argument("--mode", choices=("auto", "scene", "object"), default="object")
    parser.add_argument("--prompt", default=None, help="Text prompt for dino_sam.")
    parser.add_argument("--box-threshold", type=float, default=None)
    parser.add_argument("--text-threshold", type=float, default=None)
    parser.add_argument("--max-objects", type=int, default=None)
    parser.add_argument("--mask-files", nargs="*", default=None)
    parser.add_argument("--single-object", action="store_true")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-width", type=float, default=None)
    parser.add_argument("--prune-distance", type=float, default=None)
    parser.add_argument("--prune-angle", type=float, default=None)
    parser.add_argument("--geometry-angle-tolerance", type=float, default=None)
    parser.add_argument("--middle-points-dist", type=float, default=None)
    parser.add_argument("--best-diversity-dist", type=float, default=None)
    parser.add_argument("--best-diversity-angle", type=float, default=None)
    parser.add_argument("--mask-cleanup", default=None, choices=("none", "light", "heavy"))
    parser.add_argument("--grasp-radius", type=float, default=None)
    parser.add_argument("--grasp-style", choices=("tube", "line"), default=None)
    parser.add_argument("--views", default=",".join(VIEWS), help=f"Comma separated views. Default: {','.join(VIEWS)}")
    parser.add_argument("--no-align", action="store_true", help="Skip the XY principal-axis alignment of the model.")
    parser.add_argument("--evaluate-all", action="store_true", help="Evaluate all rules per candidate without early exit (ablation mode).")
    parser.add_argument("--output-dir", "-o", default=None, help="Output directory. Default: <project>/output")
    parser.add_argument("--no-2d", action="store_true", help="Skip the 2D elimination contact sheet.")
    parser.add_argument("--no-3d", action="store_true", help="Skip the Open3D multi-angle render.")
    parser.add_argument("--no-gallery", action="store_true", help="Skip the stage gallery.")
    parser.add_argument("--gallery-cols", type=int, default=0, help="Columns of the stage gallery grid.")
    parser.add_argument("--no-gallery-removed", action="store_true", help="Hide the grasps each rule just removed.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = (ROOT / input_path).resolve()
    if not input_path.exists():
        raise SystemExit(f"input not found: {input_path}")

    model_name = input_path.stem
    out_dir = Path(args.output_dir) if args.output_dir else (ROOT / "output")
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    views = tuple(v.strip() for v in args.views.split(",") if v.strip())

    provider_kwargs = {}
    if args.prompt is not None:
        provider_kwargs["prompt"] = args.prompt
    if args.box_threshold is not None:
        provider_kwargs["box_threshold"] = args.box_threshold
    if args.text_threshold is not None:
        provider_kwargs["text_threshold"] = args.text_threshold
    if args.max_objects is not None:
        provider_kwargs["max_objects"] = args.max_objects
    if args.mask_files:
        provider_kwargs["files"] = args.mask_files
        provider_kwargs["mask_paths"] = args.mask_files
    if args.single_object:
        provider_kwargs["single_object"] = True
    if args.no_align:
        provider_kwargs["no_align"] = True

    cfg_overrides = {
        "top_k": args.top_k,
        "min_width": args.min_width,
        "prune_distance": args.prune_distance,
        "prune_angle": args.prune_angle,
        "geometry_angle_tolerance": args.geometry_angle_tolerance,
        "middle_points_dist": args.middle_points_dist,
        "best_diversity_dist": args.best_diversity_dist,
        "best_diversity_angle": args.best_diversity_angle,
        "mask_cleanup": args.mask_cleanup,
        "grasp_tube_radius": args.grasp_radius,
        "grasp_annotation_style": args.grasp_style,
    }

    data = collect_records(
        str(input_path),
        config_file=args.config,
        mask_method=args.mask_method,
        views=views,
        no_align=args.no_align,
        provider_kwargs=provider_kwargs,
        cfg_overrides=cfg_overrides,
        mode=args.mode,
        evaluate_all=bool(args.evaluate_all),
        build_geom=not bool(args.no_3d),
    )
    summary = summarise(data["records"], data["views"])
    print_summary(summary, data["kind"])

    model_info = {
        "model": model_name,
        "input": str(input_path),
        "kind": data["kind"],
        "points": int(data["points_count"]),
        "mask_method": data["mask_method"],
        "views": list(data["views"]),
        "aligned": not args.no_align,
        "camera_angle_deg": round(float(np.degrees(data["camera_angle_rad"])), 3),
        "final_grasps": summary["final"],
    }

    print("\n[3/4] Writing plots")
    base = out_dir / f"{model_name}_rule_funnel"
    artifacts = {}
    artifacts["funnel plot"] = plot_funnel(
        summary, model_name, data["kind"], Path(str(base) + ".png")
    )
    artifacts["elimination map"] = None
    if not args.no_2d:
        artifacts["elimination map"] = plot_elimination_map(
            data["view_frames"],
            data["records"],
            model_name,
            data["kind"],
            out_dir / f"{model_name}_rule_elimination_2d.png",
        )
    artifacts["rule x view matrix"] = plot_matrix(
        summary, model_name, data["kind"], out_dir / f"{model_name}_rule_matrix.png"
    )
    artifacts["stage gallery"] = None
    if not args.no_gallery:
        artifacts["stage gallery"] = plot_stage_gallery(
            data,
            summary,
            model_name,
            out_dir / f"{model_name}_rule_stage_gallery.png",
            cols=max(0, int(args.gallery_cols)),
            show_removed=not bool(args.no_gallery_removed),
        )
    artifacts["3D survivors"] = None
    if not args.no_3d:
        artifacts["3D survivors"] = plot_scene_3d(
            data["geometry"],
            data["records"],
            model_name,
            out_dir / f"{model_name}_rule_funnel_3d.png",
        )

    print("\n[4/4] Writing reports")
    artifacts["csv trace"] = write_csv(data["records"], Path(str(base) + ".csv"))
    artifacts["json summary"] = write_json(
        summary, data["records"], model_info, Path(str(base) + ".json")
    )
    artifacts["markdown report"] = write_markdown(
        summary, data["records"], model_info, Path(str(base) + ".md"), artifacts
    )
    return summary


if __name__ == "__main__":
    main()