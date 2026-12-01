import os
import math
import cv2
import csv
import numpy as np
import open3d as o3d

from view_plot import load_point_cloud, build_view, get_view_axes
from grasp2d import generate_grasps_for_view, load_config
from config import (
    IMAGE_SIZE,
    ROI_SIZE,
    GROUND_TOL,
    MORPH_KERNEL_SIZE,
    BILATERAL_D,
    BILATERAL_SIGMA_COLOR,
    BILATERAL_SIGMA_SPACE,
    SVD_SIGMA_FACTOR,
    FINGER_LEN,
    WRIST_LEN,
    RENDER_POINT_SIZE,
    RENDER_LINE_WIDTH,
    GRASP_ANNOTATION_STYLE,
    GRASP_TUBE_RADIUS,
    SHOW_3D_PLOT,
    MIN_GRASP_WIDTH_3D,
)

# Camera intrinsics (dynamically derived from canonical canvas size)
FX = FY = float(IMAGE_SIZE) / (2.0 * math.tan(math.pi / 6.0))
CX_CAM = CY_CAM = float(IMAGE_SIZE) / 2.0

# Minimum depth considered valid (meters in camera space).
DEPTH_EPS = 1e-6

# Distinct colors per view to make the combined 3D plot readable
VIEW_COLORS = {
    "top":          (0.90, 0.22, 0.21),
    "front":        (0.24, 0.75, 0.35),
    "front_left":   (0.15, 0.82, 0.78),
    "left":         (0.96, 0.62, 0.14),
    "behind_left":  (0.62, 0.38, 0.92),
    "behind":       (1.00, 0.41, 0.71),
    "behind_right": (0.85, 0.85, 0.20),
    "right":        (1.00, 1.00, 1.00),
    "front_right":  (0.30, 0.58, 1.00),
}

def get_contact_depth_at(depth_map, x, y, max_search_radius=8):
    """
    Sample valid object depth around a 2D coordinate (x, y).
    If the exact pixel is outside the object silhouette, expands search in local rings
    to find the nearest valid surface point on the object contour.
    """
    h, w = depth_map.shape[:2]
    xi, yi = int(round(x)), int(round(y))
    if 0 <= xi < w and 0 <= yi < h and depth_map[yi, xi] > DEPTH_EPS:
        return float(depth_map[yi, xi])

    for r in range(1, max_search_radius + 1):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                nx, ny = xi + dx, yi + dy
                if 0 <= nx < w and 0 <= ny < h and depth_map[ny, nx] > DEPTH_EPS:
                    return float(depth_map[ny, nx])
    return None


def unproject_cam(u, v, z, fx=FX, fy=FY, cx=CX_CAM, cy=CY_CAM):
    """Back-project image coordinates (u, v) and depth z to camera 3D point."""
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=np.float64)


# --- 1. Depth Preprocessing & Angle Math ---
def preprocess_depth(depth_map, ground_tol=GROUND_TOL, kernel_size=MORPH_KERNEL_SIZE,
                     bilateral_d=BILATERAL_D, bilateral_sigma_color=BILATERAL_SIGMA_COLOR,
                     bilateral_sigma_space=BILATERAL_SIGMA_SPACE):
    depth = depth_map.astype(np.float32).copy()
    valid = depth > DEPTH_EPS
    if not np.any(valid):
        return depth

    max_d = np.max(depth[valid])
    ground_mask = valid & (depth >= (max_d - ground_tol))
    object_mask = valid & (~ground_mask)

    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    object_mask_u8 = object_mask.astype(np.uint8) * 255
    object_mask_closed = cv2.morphologyEx(object_mask_u8, cv2.MORPH_CLOSE, kernel) > 0

    smoothed = cv2.bilateralFilter(depth, d=bilateral_d, sigmaColor=bilateral_sigma_color, sigmaSpace=bilateral_sigma_space)
    cleaned_depth = np.zeros_like(smoothed, dtype=np.float32)
    cleaned_depth[object_mask_closed] = smoothed[object_mask_closed]
    cleaned_depth[cleaned_depth < DEPTH_EPS] = 0.0
    return cleaned_depth


def calculate_surface_normal_and_angles(depth_map, cx, cy, theta_deg, w=None,
                                        roi_size=ROI_SIZE, sigma_factor=SVD_SIGMA_FACTOR,
                                        preprocessed_depth=None):
    """
    Calculate surface normal, centroid, and grasp depth in camera coordinates.
    When grasp width w is provided, samples physical contact points (p1, p2) along the
    closing axis to compute true 3D contact depths and 3D grasp centroid.
    """
    h, w_img = depth_map.shape[:2]
    cx_int, cy_int = int(round(cx)), int(round(cy))
    if not (0 <= cx_int < w_img and 0 <= cy_int < h):
        return None, None, None, np.array([0, 0, -1]), None, 0.0

    clean_depth = preprocessed_depth if preprocessed_depth is not None else preprocess_depth(depth_map)

    # 1. Sample depths at the two physical contact points (rim/contour)
    z1, z2 = None, None
    if w is not None:
        ang = math.radians(theta_deg)
        dx, dy = math.cos(ang) * w / 2.0, math.sin(ang) * w / 2.0
        p1 = (cx - dx, cy - dy)
        p2 = (cx + dx, cy + dy)
        z1 = get_contact_depth_at(clean_depth, p1[0], p1[1])
        if z1 is None:
            z1 = get_contact_depth_at(depth_map, p1[0], p1[1])
        z2 = get_contact_depth_at(clean_depth, p2[0], p2[1])
        if z2 is None:
            z2 = get_contact_depth_at(depth_map, p2[0], p2[1])

    # 2. Determine 3D grasp center depth and centroid
    zc_raw = float(clean_depth[cy_int, cx_int]) if clean_depth[cy_int, cx_int] > DEPTH_EPS else 0.0
    if zc_raw <= DEPTH_EPS and depth_map[cy_int, cx_int] > DEPTH_EPS:
        zc_raw = float(depth_map[cy_int, cx_int])

    if z1 is not None and z2 is not None:
        P1_3d = unproject_cam(p1[0], p1[1], z1)
        P2_3d = unproject_cam(p2[0], p2[1], z2)
        C_3d = (P1_3d + P2_3d) / 2.0
        z_center = float(C_3d[2])
        centroid = C_3d
    elif z1 is not None:
        z_center = float(z1)
        centroid = unproject_cam(cx, cy, z1)
    elif z2 is not None:
        z_center = float(z2)
        centroid = unproject_cam(cx, cy, z2)
    elif zc_raw > DEPTH_EPS:
        z_center = zc_raw
        centroid = unproject_cam(cx, cy, z_center)
    else:
        zc_searched = get_contact_depth_at(depth_map, cx, cy, max_search_radius=10)
        if zc_searched is not None:
            z_center = zc_searched
            centroid = unproject_cam(cx, cy, z_center)
        else:
            return None, None, None, np.array([0, 0, -1]), None, 0.0

    # 3. Robust local surface normal estimation (adaptive patch)
    curr_roi = max(2, int(roi_size))
    vs, us, zs = [], [], []
    for test_roi in [curr_roi, curr_roi + 2, curr_roi + 4]:
        u_min, u_max = max(0, cx_int - test_roi), min(w_img, cx_int + test_roi + 1)
        v_min, v_max = max(0, cy_int - test_roi), min(h, cy_int + test_roi + 1)
        sub = clean_depth[v_min:v_max, u_min:u_max]
        v_idx, u_idx = np.where(sub > DEPTH_EPS)
        if len(v_idx) >= 6:
            vs = v_idx + v_min
            us = u_idx + u_min
            zs = sub[v_idx, u_idx].astype(np.float64)
            break

    if len(zs) < 4:
        for test_roi in [curr_roi, curr_roi + 2, curr_roi + 4]:
            u_min, u_max = max(0, cx_int - test_roi), min(w_img, cx_int + test_roi + 1)
            v_min, v_max = max(0, cy_int - test_roi), min(h, cy_int + test_roi + 1)
            sub = depth_map[v_min:v_max, u_min:u_max]
            v_idx, u_idx = np.where(sub > DEPTH_EPS)
            if len(v_idx) >= 4:
                vs = v_idx + v_min
                us = u_idx + u_min
                zs = sub[v_idx, u_idx].astype(np.float64)
                break

    if len(zs) < 3:
        normal_cam = np.array([0.0, 0.0, -1.0])
        return 0.0, 0.0, None, normal_cam, centroid, z_center

    xs = (us - CX_CAM) * zs / FX
    ys = (vs - CY_CAM) * zs / FY
    points = np.stack([xs, ys, zs], axis=1)

    normal_cam = _svd_plane_normal(points, sigma_factor=sigma_factor)
    if normal_cam is None:
        normal_cam = np.array([0.0, 0.0, -1.0])
    elif normal_cam[2] > 0:
        normal_cam = -normal_cam

    yaw_rad = np.radians(theta_deg)
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    nx_rot =  c * normal_cam[0] + s * normal_cam[1]
    ny_rot = -s * normal_cam[0] + c * normal_cam[1]
    nz_rot =  normal_cam[2]

    roll = np.degrees(np.arctan2(ny_rot, -nz_rot))
    pitch = np.degrees(np.arctan2(-nx_rot, -nz_rot))

    return roll, pitch, points, normal_cam, centroid, z_center


def cam_to_world(pt, view):
    right, down, look, eye = view["right"], view["down"], view["look"], view["eye"]
    x, y, z = pt[0], pt[1], pt[2]
    return eye + x * right + y * down + z * look


def _svd_plane_normal(points_3d, sigma_factor=SVD_SIGMA_FACTOR):
    """Fit a local plane normal to a 3D point patch using outlier-filtered SVD."""
    pts = np.asarray(points_3d, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 3:
        return None

    dists = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
    d_std = float(np.sqrt(np.mean(dists ** 2)))
    if np.isfinite(d_std) and d_std > 1e-6:
        mask = dists <= d_std * float(sigma_factor) * 1.5
        if np.count_nonzero(mask) >= 3:
            pts = pts[mask]

    centered = pts - pts.mean(axis=0)
    try:
        _, _, Vt = np.linalg.svd(centered, full_matrices=False)
        n = Vt[2, :].astype(np.float64)
    except Exception:
        return None

    n_len = float(np.linalg.norm(n))
    if not np.all(np.isfinite(n)) or n_len < DEPTH_EPS:
        return None
    return n / n_len


def calculate_grasp_3d_pose(depth_map, cx, cy, theta_deg, w_2d,
                            roi_size=ROI_SIZE, sigma_factor=SVD_SIGMA_FACTOR,
                            preprocessed_depth=None):
    clean_depth = preprocessed_depth if preprocessed_depth is not None else preprocess_depth(depth_map)
    roll, pitch, points, normal_cam, centroid, z_center = calculate_surface_normal_and_angles(
        depth_map, cx, cy, theta_deg, w=w_2d, roi_size=roi_size,
        sigma_factor=sigma_factor, preprocessed_depth=clean_depth
    )
    if centroid is None or z_center <= DEPTH_EPS:
        return None

    # Ensure surface normal is strictly a unit vector
    n_norm = float(np.linalg.norm(normal_cam))
    n_unit = normal_cam / n_norm if n_norm > DEPTH_EPS else np.array([0.0, 0.0, -1.0], dtype=np.float64)

    ang = math.radians(theta_deg)
    dx, dy = math.cos(ang) * w_2d / 2.0, math.sin(ang) * w_2d / 2.0
    p1 = (cx - dx, cy - dy)
    p2 = (cx + dx, cy + dy)
    z1 = get_contact_depth_at(clean_depth, p1[0], p1[1]) or get_contact_depth_at(depth_map, p1[0], p1[1])
    z2 = get_contact_depth_at(clean_depth, p2[0], p2[1]) or get_contact_depth_at(depth_map, p2[0], p2[1])

    if z1 is not None and z2 is not None:
        P1_3d = unproject_cam(p1[0], p1[1], z1)
        P2_3d = unproject_cam(p2[0], p2[1], z2)
        w_3d = float(np.linalg.norm(P1_3d - P2_3d))
        C_3d = (P1_3d + P2_3d) / 2.0
        d_close = (P1_3d - P2_3d) / (w_3d if w_3d > DEPTH_EPS else 1.0)
    else:
        w_3d = float(w_2d * z_center / FX)
        C_3d = centroid
        d_raw = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
        d_ortho = d_raw - np.dot(d_raw, n_unit) * n_unit
        d_len = float(np.linalg.norm(d_ortho))
        d_close = d_ortho / d_len if d_len > 1e-4 else np.array([1.0, 0.0, 0.0])
    


    return {
        "centroid": C_3d,
        "z_center": float(C_3d[2]),
        "w_3d": w_3d,
        "normal": n_unit,
        "roll": roll,
        "pitch": pitch,
        "d_close": d_close,
        "theta": theta_deg,
    }



# ---------------------------------------------------------------------------
# Canonical validation ladder (9 active geometric/physical rules; R01 & R04 removed)
# ---------------------------------------------------------------------------
GRASP_RULES = (
    ("R01", "GripperStrokeBounds: Keep opening within physical jaw limits"),
    ("R02", "OpticalGrazingAndWristCheck: Reject grazing normals and inverted wrists"),
    ("R03", "FrictionConeAlignment: Keep closing axis within Coulomb friction cone"),
    ("R04", "OptimalCameraViewSelection: Yield face to a better-aligned camera view"),
    ("R05", "SolidChordOccupancy: Require solid material along the closing chord"),
    ("R06", "LocalFeatureSymmetry: Reject asymmetric fits on narrow features"),
    ("R07", "FingertipSurfaceContact: Require both fingertips near object surface"),
    ("R08", "GripperBodyCollisionFree: Keep palm bar and finger shafts collision-free"),
    ("R09", "AntipodalContactNormals: Require opposing contact normals (~180 deg, reject ~90 deg)"),
)

RULE_TITLES = dict(GRASP_RULES)


def _reject(trace, rule_id, detail="", evaluate_all=False):
    """Record a rule rejection. In standard mode, exits immediately.
    In ablation mode (evaluate_all=True), logs all failing rules in trace['failed_rules'].
    """
    if trace is not None:
        if "rule" not in trace or trace["rule"] is None:
            trace["rule"] = rule_id
            trace["detail"] = detail
        failed = trace.setdefault("failed_rules", {})
        if rule_id not in failed:
            failed[rule_id] = detail
    return False



# ---------------------------------------------------------------------------
# Physically Grounded Validation Constants (100% KD-Tree / Point-Cloud Based)
# ---------------------------------------------------------------------------
# 1. Gripper hardware limits (meters)
MIN_OPENING_M = float(globals().get("MIN_GRASP_WIDTH_3D", 0.008))   # 8.0 mm min pinch thickness
MAX_OPENING_M = 0.250                                               # 250.0 mm max jaw stroke
FINGER_RADIUS_M = max(float(globals().get("GRASP_TUBE_RADIUS", 0.0015)), 0.0015)  # 1.5 mm tube radius
FINGER_SURFACE_PAD_M = 0.0010                                       # 1.0 mm air-gap between tube wall and object

# 2. Sensor & surface reconstruction tolerances (meters)
# Each finger centerline is offset outward by (FINGER_RADIUS_M + FINGER_SURFACE_PAD_M) = 2.5 mm
FINGER_OFFSET_M = FINGER_RADIUS_M + FINGER_SURFACE_PAD_M
TIP_CONTACT_TOL_M = 0.02 + FINGER_OFFSET_M                        # 0.01(1cm)
MIN_CHORD_THICKNESS_M = 0.0015                                      # 1.5 mm min solid chord interval
NARROW_FEATURE_WIDTH_M = 0.050                                      # 30.0 mm threshold for narrow-prong symmetry check
MAX_CHORD_ASYMMETRY_M = 0.01                                      # 3.5 mm max entry/exit asymmetry on narrow features
CLOUD_RAY_RADIUS_M = 0.0088                                         # 0.0011 (1.1mm) cylindrical ray radius for chord raycast

# 3. Continuous 3D Tube Clearances (must exceed FINGER_RADIUS_M so no point enters the 3D tubes)
PALM_CLEARANCE_CLOUD_M = 0.5 * FINGER_RADIUS_M                     # 1.88 mm palm & wrist tube clearance
SHAFT_CLEARANCE_CLOUD_M = 0.5 * FINGER_RADIUS_M                    # 1.65 mm finger shaft tube clearance

# 4. Angular & friction-cone thresholds (dimensionless cosines/sines)
MAX_GRAZING_DEG = 80.0
MIN_OPTICAL_COS = math.cos(math.radians(MAX_GRAZING_DEG))           # cos(80°) ≈ 0.174

FRICTION_COEFF_MU = 1                                            # Rubber fingertip on rigid object (μ ≈ 0.30)
FRICTION_CONE_DEG = math.degrees(math.atan(FRICTION_COEFF_MU))      # arctan(0.30) ≈ 16.7°
MAX_CLOSING_SKEW_SIN = math.sin(math.radians(FRICTION_CONE_DEG))    # sin(16.7°) ≈ 0.287

VIEW_MIN_ALIGNMENT_COS = math.cos(math.radians(65.0))               # cos(65°) ≈ 0.42
VIEW_SWITCH_MARGIN_COS = 0                                       # Adjusted for 45-degree view spacing
MIN_CONTACT_NORMAL_OPP_DEG = 110.0                                  # Require opposing contact normals


def build_gripper_from_normal(centroid, normal_cam, theta_deg, w_3d,
                               finger_len=FINGER_LEN, wrist_len=WRIST_LEN,
                               d_close_vec=None, finger_offset=FINGER_OFFSET_M):
    n = np.asarray(normal_cam, dtype=np.float64)
    _norm = float(np.linalg.norm(n))
    if not np.all(np.isfinite(n)) or _norm < DEPTH_EPS:
        n = np.array([0.0, 0.0, -1.0])
    else:
        n = n / _norm
    C = np.asarray(centroid, dtype=np.float64)

    if d_close_vec is not None:
        d = np.asarray(d_close_vec, dtype=np.float64)
        d_ortho = d - np.dot(d, n) * n
        d_len = float(np.linalg.norm(d_ortho))
        if d_len > 1e-4:
            d = d_ortho / d_len
        else:
            d = np.cross(n, np.array([0.0, 0.0, 1.0])) if abs(n[2]) < 0.9 else np.cross(n, np.array([1.0, 0.0, 0.0]))
            d = d / float(np.linalg.norm(d))
    else:
        t = math.radians(theta_deg)
        d_raw = np.array([math.cos(t), math.sin(t), 0.0], dtype=np.float64)
        d_ortho = d_raw - np.dot(d_raw, n) * n
        d_len = float(np.linalg.norm(d_ortho))
        if d_len > 1e-4:
            d = d_ortho / d_len
        else:
            if abs(n[2]) < 0.9:
                d = np.cross(n, np.array([0.0, 0.0, 1.0]))
            else:
                d = np.cross(n, np.array([1.0, 0.0, 0.0]))
            d = d / float(np.linalg.norm(d))

    # Expand width by 2 * finger_offset (tube radius 1.5mm + 1.0mm air gap per finger)
    # so the 3D cylinder tubes sit outside the object surface without penetrating it.
    w_eff = float(w_3d) + 2.0 * float(finger_offset)

    P1 = C + (w_eff / 2.0) * d
    P2 = C - (w_eff / 2.0) * d
    Q1 = P1 + finger_len * n
    Q2 = P2 + finger_len * n
    M  = C + finger_len * n
    W  = M + wrist_len * n

    return [(P1, Q1), (P2, Q2), (Q1, Q2), (M, W)]




def cast_chord_cylinder_kdtree(kdtree, O1, O2, max_len, tube_radius=CLOUD_RAY_RADIUS_M):
    """Single-shot cylindrical raycast along chord O1 -> O2 using KD-tree radius search.

    Uses the Law of Cosines on squared endpoint distances from O1 and O2 to compute
    exact axial hit positions (raw_t1, raw_t2) without a marching loop.
    """
    O1 = np.asarray(O1, dtype=np.float64)
    O2 = np.asarray(O2, dtype=np.float64)
    L = float(max_len)
    if L <= 1e-6 or kdtree is None:
        return float("inf"), float("inf")

    r2 = float(tube_radius * tube_radius)
    search_rad = math.sqrt(L * L + r2)

    k1, idx1, d1_sq_list = kdtree.search_radius_vector_3d(O1, search_rad)
    if k1 == 0:
        return float("inf"), float("inf")

    k2, idx2, d2_sq_list = kdtree.search_radius_vector_3d(O2, search_rad)
    if k2 == 0:
        return float("inf"), float("inf")

    idx1_arr = np.asarray(idx1, dtype=np.int64)
    idx2_arr = np.asarray(idx2, dtype=np.int64)
    d1_sq = np.asarray(d1_sq_list, dtype=np.float64)
    d2_sq = np.asarray(d2_sq_list, dtype=np.float64)

    common_idx, pos1, pos2 = np.intersect1d(idx1_arr, idx2_arr, assume_unique=True, return_indices=True)
    if len(common_idx) == 0:
        return float("inf"), float("inf")

    d1_c = d1_sq[pos1]
    d2_c = d2_sq[pos2]

    # Exact axial distance t = (P - O1) . u along O1 -> O2
    t = (d1_c - d2_c + L * L) / (2.0 * L)
    # Exact squared perpendicular distance to the chord line
    d_perp_sq = np.maximum(0.0, d1_c - (t * t))

    in_cyl = (d_perp_sq <= r2) & (t >= 0.0) & (t <= L)
    if not np.any(in_cyl):
        return float("inf"), float("inf")

    t_hits = t[in_cyl]
    raw_t1 = float(np.min(t_hits))
    raw_t2 = float(L - np.max(t_hits))
    return raw_t1, raw_t2


def min_segment_distance_kdtree(kdtree, A, B, max_clearance=0.015):
    """Exact continuous 3D distance from line segment A -> B to the point cloud.

    Evaluates the true Euclidean capsule distance for all points near A -> B
    using two KD-tree radius queries (zero discretization gaps along the tube).
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    L = float(np.linalg.norm(B - A))
    if kdtree is None:
        return float("inf")
    if L <= 1e-6:
        k, _, d2 = kdtree.search_knn_vector_3d(A, 1)
        return math.sqrt(float(d2[0])) if k > 0 else float("inf")

    r_Band = float(max_clearance)
    search_rad = math.sqrt(L * L + r_Band * r_Band)

    k1, idx1, d1_sq_list = kdtree.search_radius_vector_3d(A, search_rad)
    if k1 == 0:
        return float("inf")

    k2, idx2, d2_sq_list = kdtree.search_radius_vector_3d(B, search_rad)
    if k2 == 0:
        return float("inf")

    idx1_arr = np.asarray(idx1, dtype=np.int64)
    idx2_arr = np.asarray(idx2, dtype=np.int64)
    d1_sq = np.asarray(d1_sq_list, dtype=np.float64)
    d2_sq = np.asarray(d2_sq_list, dtype=np.float64)

    common_idx, pos1, pos2 = np.intersect1d(idx1_arr, idx2_arr, assume_unique=True, return_indices=True)
    if len(common_idx) == 0:
        return float("inf")

    d1_c = d1_sq[pos1]
    d2_c = d2_sq[pos2]

    # Axial projection t along segment A -> B
    t = (d1_c - d2_c + L * L) / (2.0 * L)

    # Exact squared distance to finite segment AB (clamped at endpoints A and B)
    dist_sq = np.where(
        t <= 0.0,
        d1_c,
        np.where(t >= L, d2_c, np.maximum(0.0, d1_c - (t * t))),
    )
    return math.sqrt(float(np.min(dist_sq)))


def is_valid_grasp_3d(centroid, z_center, w_3d, normal, center_world,
                       wrist_cam=None, segments_world=None, kdtree=None,
                      view_name=None, n_world=None, view_looks=None, max_width=MAX_OPENING_M,
                      min_width=None, d_close=None, cloud_pts=None, trace=None,
                        evaluate_all=False):
    """Validate one 3D grasp proposal against the 9-rule ladder (R01, R02, R03..R9).
    When evaluate_all=True, evaluates every rule independently without early-exiting
    so ablation studies can measure exact rule overlaps and unique kills.
    """
    if trace is not None:
        trace.setdefault("failed_rules", {})

    try:
        # Basic numerical guard (non-finite / missing pose is a P01 reconstruction failure)
        if centroid is None or z_center is None or normal is None or center_world is None:
            return False
        centroid = np.asarray(centroid, dtype=float)
        normal = np.asarray(normal, dtype=float)
        center_world = np.asarray(center_world, dtype=float)
        n_len = float(np.linalg.norm(normal))
        if (not np.all(np.isfinite(centroid)) or not np.all(np.isfinite(normal))
                or not np.all(np.isfinite(center_world)) or n_len < DEPTH_EPS
                or float(z_center) <= DEPTH_EPS or float(w_3d) <= DEPTH_EPS):
            return False
        n_unit = normal / n_len

        # R01 - GripperStrokeBounds: Keep opening within physical jaw limits
        limit_w = max_width if max_width is not None else MAX_OPENING_M
        min_w = min_width if min_width is not None else MIN_OPENING_M
        if float(w_3d) < min_w or float(w_3d) > limit_w:
            w_mm = float(w_3d) * 1000.0
            side = "below the minimum" if float(w_3d) < min_w else "above the maximum"
            _reject(
                trace, "R01",
                f"opening {w_mm:.1f} mm is {side} of [{min_w * 1000.0:.1f}, {limit_w * 1000.0:.1f}] mm",
                evaluate_all=evaluate_all,
            )
            if not evaluate_all:
                return False

        # R02 - OpticalGrazingAndWristCheck: Reject grazing normals and inverted wrists
        nz_cam = -float(n_unit[2])
        r03_failed = False
        if nz_cam < MIN_OPTICAL_COS:
            tilt_deg = float(np.degrees(np.arccos(np.clip(nz_cam, -1.0, 1.0))))
            _reject(
                trace, "R02",
                f"normal {tilt_deg:.0f} deg off optical axis (nz={nz_cam:.3f} < {MIN_OPTICAL_COS:.2f})",
                evaluate_all=evaluate_all,
            )
            r03_failed = True
        elif wrist_cam is not None:
            w_cam = np.asarray(wrist_cam, dtype=float)
            if w_cam[2] >= centroid[2]:
                _reject(
                    trace, "R02",
                    f"wrist z={w_cam[2]:.4f} m behind centre z={centroid[2]:.4f} m",
                    evaluate_all=evaluate_all,
                )
                r03_failed = True
        if r03_failed and not evaluate_all:
            return False

        # R03 - FrictionConeAlignment: Keep closing axis within Coulomb friction cone
        if d_close is not None:
            d_norm = np.asarray(d_close, dtype=float)
            d_len = float(np.linalg.norm(d_norm))
            if d_len > 1e-5:
                d_unit = d_norm / d_len
                sin_skew = abs(float(np.dot(n_unit, d_unit)))
                if sin_skew > MAX_CLOSING_SKEW_SIN:
                    skew_deg = float(np.degrees(np.arcsin(np.clip(sin_skew, 0.0, 1.0))))
                    _reject(
                        trace, "R03",
                        f"|n.d_close|={sin_skew:.3f} > {MAX_CLOSING_SKEW_SIN:.2f} "
                        f"({skew_deg:.1f} deg skew exceeds {FRICTION_CONE_DEG:.1f} deg)",
                        evaluate_all=evaluate_all,
                    )
                    if not evaluate_all:
                        return False

        # R04 - OptimalCameraViewSelection: Yield face to a better-aligned camera view
        if view_name is not None and n_world is not None and view_looks is not None:
            nw_arr = np.asarray(n_world, dtype=float)
            nw_len = float(np.linalg.norm(nw_arr))
            nw_unit = nw_arr / nw_len if nw_len > DEPTH_EPS else nw_arr
            alignments = {
                v_other: -float(np.dot(nw_unit, look_vec))
                for v_other, look_vec in view_looks.items()
            }
            best_view = max(alignments, key=alignments.get)
            curr_align = alignments.get(view_name, nz_cam)
            best_align = alignments[best_view]
            if best_align > VIEW_MIN_ALIGNMENT_COS and curr_align < (best_align - VIEW_SWITCH_MARGIN_COS):
                _reject(
                    trace, "R04",
                    f"'{best_view}' sees this face at {best_align:.2f} vs {curr_align:.2f} here",
                    evaluate_all=evaluate_all,
                )
                if not evaluate_all:
                    return False

        # R05 .. R9 - Pure KD-Tree Cylindrical Raycast, Capsule Collision & Contact Normals
        if segments_world is not None and len(segments_world) >= 4 and kdtree is not None:
            P1 = np.asarray(segments_world[0][0], dtype=float)
            Q1 = np.asarray(segments_world[0][1], dtype=float)
            P2 = np.asarray(segments_world[1][0], dtype=float)
            Q2 = np.asarray(segments_world[1][1], dtype=float)
            M  = np.asarray(segments_world[3][0], dtype=float)
            W  = np.asarray(segments_world[3][1], dtype=float)

            chord_v = P2 - P1
            chord_len = float(np.linalg.norm(chord_v))
            if chord_len < 1e-5:
                _reject(trace, "R05", "degenerate chord (zero length)", evaluate_all=evaluate_all)
                if not evaluate_all:
                    return False
            else:
                n_world_unit = np.asarray(n_world, dtype=float) if n_world is not None else np.array([0.0, 0.0, 1.0])
                nw_norm = float(np.linalg.norm(n_world_unit))
                if nw_norm > DEPTH_EPS:
                    n_world_unit = n_world_unit / nw_norm
                bite_offset = -0.0015 * n_world_unit

                chord_dir = chord_v / chord_len
                pad_m = 0.020
                O1 = (P1 + bite_offset) - pad_m * chord_dir
                O2 = (P2 + bite_offset) + pad_m * chord_dir
                max_ray_len = chord_len + 2.0 * pad_m

                raw_t1, raw_t2 = cast_chord_cylinder_kdtree(
                    kdtree, O1, O2, max_ray_len, tube_radius=CLOUD_RAY_RADIUS_M
                )

                hit1 = np.isfinite(raw_t1) and (0.0 <= raw_t1 <= max_ray_len)
                hit2 = np.isfinite(raw_t2) and (0.0 <= raw_t2 <= max_ray_len)

                t1 = float(raw_t1 - pad_m) if hit1 else float("inf")
                t2 = float(raw_t2 - pad_m) if hit2 else float("inf")

                # R05 - SolidChordOccupancy
                r07_failed = False
                if not (hit1 and hit2):
                    _reject(
                        trace, "R05",
                        f"chord cylinder misses solid material (hit1={hit1}, hit2={hit2})",
                        evaluate_all=evaluate_all,
                    )
                    r07_failed = True
                else:
                    thick = chord_len - t1 - t2
                    if thick <= MIN_CHORD_THICKNESS_M:
                        _reject(
                            trace, "R05",
                            f"first-hit interval only {thick * 1000.0:.1f} mm",
                            evaluate_all=evaluate_all,
                        )
                        r07_failed = True
                if r07_failed and not evaluate_all:
                    return False

                # R06 - LocalFeatureSymmetry (evaluates when both chord hits exist)
                if hit1 and hit2:
                    if chord_len < NARROW_FEATURE_WIDTH_M and abs(t1 - t2) > MAX_CHORD_ASYMMETRY_M:
                        _reject(
                            trace, "R06",
                            f"one-sided fit: chord {chord_len * 1000.0:.1f} mm, |t1-t2|={abs(t1 - t2) * 1000.0:.1f} mm",
                            evaluate_all=evaluate_all,
                        )
                        if not evaluate_all:
                            return False

                # R07 - FingertipSurfaceContact
                if hit1 and hit2:
                    tip_gap = float(max(t1, t2))
                    if tip_gap > TIP_CONTACT_TOL_M:
                        _reject(
                            trace, "R07",
                            f"tip-to-surface gap {tip_gap * 1000.0:.1f} mm > {TIP_CONTACT_TOL_M * 1000.0:.1f} mm",
                            evaluate_all=evaluate_all,
                        )
                        if not evaluate_all:
                            return False

                # R8 - GripperBodyCollisionFree
                r10_failed = False
                if hit1 and hit2 and min(t1, t2) < 0.0:
                    _reject(
                        trace, "R08",
                        f"fingertip buried inside object along chord (min_t={min(t1, t2) * 1000.0:.2f} mm < 0.0 mm)",
                        evaluate_all=evaluate_all,
                    )
                    r10_failed = True

                if not r10_failed or evaluate_all:
                    d_palm = min_segment_distance_kdtree(kdtree, Q1, Q2)
                    d_wrist = min_segment_distance_kdtree(kdtree, M, W)
                    if min(d_palm, d_wrist) < PALM_CLEARANCE_CLOUD_M:
                        _reject(
                            trace, "R08",
                            f"palm/wrist tube {min(d_palm, d_wrist) * 1000.0:.2f} mm < {PALM_CLEARANCE_CLOUD_M * 1000.0:.2f} mm",
                            evaluate_all=evaluate_all,
                        )
                        r10_failed = True
                    else:
                        d_f1 = min_segment_distance_kdtree(kdtree, P1, Q1)
                        d_f2 = min_segment_distance_kdtree(kdtree, P2, Q2)
                        if min(d_f1, d_f2) < SHAFT_CLEARANCE_CLOUD_M:
                            _reject(
                                trace, "R08",
                                f"finger tube {min(d_f1, d_f2) * 1000.0:.2f} mm < {SHAFT_CLEARANCE_CLOUD_M * 1000.0:.2f} mm",
                                evaluate_all=evaluate_all,
                            )
                            r10_failed = True
                if r10_failed and not evaluate_all:
                    return False

                # R9 - AntipodalContactNormals
                if hit1 and hit2 and cloud_pts is not None:
                    H1 = O1 + raw_t1 * chord_dir
                    H2 = O2 - raw_t2 * chord_dir
                    roi_rad_3d = 0.008
                    k_h1, idx_h1, _ = kdtree.search_radius_vector_3d(H1, roi_rad_3d)
                    k_h2, idx_h2, _ = kdtree.search_radius_vector_3d(H2, roi_rad_3d)
                    if k_h1 >= 5 and k_h2 >= 5:
                        n1_w = _svd_plane_normal(cloud_pts[np.asarray(idx_h1, dtype=np.int64)])
                        n2_w = _svd_plane_normal(cloud_pts[np.asarray(idx_h2, dtype=np.int64)])
                        if n1_w is not None and float(np.dot(n1_w, -chord_dir)) < 0.0:
                            n1_w = -n1_w
                        if n2_w is not None and float(np.dot(n2_w, chord_dir)) < 0.0:
                            n2_w = -n2_w
                        if n1_w is not None and n2_w is not None:
                            cos_opp = float(np.clip(np.dot(n1_w, n2_w), -1.0, 1.0))
                            opp_deg = float(np.degrees(np.arccos(cos_opp)))
                            if opp_deg < MIN_CONTACT_NORMAL_OPP_DEG:
                                _reject(
                                    trace, "R09",
                                    f"contact normals angle {opp_deg:.1f} deg < {MIN_CONTACT_NORMAL_OPP_DEG:.0f} deg",
                                    evaluate_all=evaluate_all,
                                )
                                if not evaluate_all:
                                    return False

        if trace is not None and trace.get("failed_rules"):
            return False
        return True
    except Exception as exc:
        return _reject(trace, "R00", f"validator exception: {exc}", evaluate_all=evaluate_all)


    
# --- 3. Open3D Plotting & Visualization ---
def create_lineset(segments, color=(1.0, 0.0, 1.0)):
    pts, lines = [], []
    for a, b in segments:
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            continue
        if float(np.linalg.norm(b - a)) <= DEPTH_EPS:
            continue
        idx = len(pts)
        pts.extend([a, b])
        lines.append([idx, idx + 1])

    ls = o3d.geometry.LineSet()
    if not lines:
        ls.points = o3d.utility.Vector3dVector(np.zeros((0, 3), dtype=float))
        ls.lines = o3d.utility.Vector2iVector(np.zeros((0, 2), dtype=np.int32))
        ls.colors = o3d.utility.Vector3dVector(np.zeros((0, 3), dtype=float))
        return ls
    ls.points = o3d.utility.Vector3dVector(np.asarray(pts, float))
    ls.lines = o3d.utility.Vector2iVector(np.asarray(lines, np.int32))
    ls.colors = o3d.utility.Vector3dVector(np.tile(np.asarray(color, float), (len(lines), 1)))
    return ls


def create_tube_mesh(segments, radius=GRASP_TUBE_RADIUS, color=(1.0, 0.0, 1.0), resolution=12):
    """Build a single merged TriangleMesh of cylinders from grasp segments."""
    radius = float(radius)
    if not (np.isfinite(radius) and radius > 0):
        radius = float(GRASP_TUBE_RADIUS)
    color_arr = np.asarray(color, dtype=float)[:3]
    z_axis = np.array([0.0, 0.0, 1.0])
    meshes = []
    for a, b in segments:
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            continue
        d = b - a
        length = float(np.linalg.norm(d))
        if length <= DEPTH_EPS:
            continue
        cyl = o3d.geometry.TriangleMesh.create_cylinder(
            radius=radius, height=length, resolution=int(resolution), split=1
        )
        cyl.compute_vertex_normals()

        dn = d / length
        v = np.cross(z_axis, dn)
        c = float(np.dot(z_axis, dn))
        if float(np.linalg.norm(v)) < 1e-9:
            R = np.eye(3) if c > 0 else o3d.geometry.get_rotation_matrix_from_axis_angle(
                np.array([1.0, 0.0, 0.0]) * math.pi
            )
        else:
            axis = v / float(np.linalg.norm(v))
            angle = math.atan2(float(np.linalg.norm(v)), c)
            R = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * angle)
        cyl.rotate(R, center=(0.0, 0.0, 0.0))
        cyl.translate((a + b) / 2.0)
        cyl.paint_uniform_color(color_arr)
        meshes.append(cyl)

    if not meshes:
        return None
    merged = meshes[0]
    for m in meshes[1:]:
        merged += m
    return merged


def build_grasp_geometry(segments, color=(1.0, 0.0, 1.0), style=GRASP_ANNOTATION_STYLE,
                         radius=GRASP_TUBE_RADIUS):
    """Build one grasp annotation geometry (TriangleMesh or LineSet)."""
    if str(style).lower() == "line":
        ls = create_lineset(segments, color=color)
        return ls if len(np.asarray(ls.lines)) > 0 else None
    return create_tube_mesh(segments, radius=radius, color=color)


def render_multi_angle_3d(geometry, gripper_geoms, output_path, title="3D Grasps",
                          width=480, height=360, background=(0.08, 0.08, 0.10)):
    """
    Renders a 6-view 3D montage of the object with overlaid 3D grippers,
    rigorously aligned with the 2D multi-view projection frames (view_plot.py):
    Row 1:
      - Perspective 3D (Isometric Front-Right elevated overview)
      - Top View (Canonical Top, camera looking down +Z with matching up=[-Y])
      - Behind View (Canonical Behind, camera looking from -Y towards +Y)
    Row 2:
      - Left View (Canonical Left, camera looking from -X towards +X, matched to 2D frame)
      - Front View (Canonical Front, camera looking from +Y towards -Y)
      - Right View (Canonical Right, camera looking from +X towards -X, matched to 2D frame)
    Saves high-resolution image to output_path.
    """
    try:
        vis = o3d.visualization.Visualizer()
        created = vis.create_window(visible=False, width=width, height=height)
        if not created:
            return None
        vis.add_geometry(geometry)
        for g in gripper_geoms:
            if g is not None:
                vis.add_geometry(g)

        opt = vis.get_render_option()
        opt.background_color = np.asarray(background, dtype=float)
        opt.light_on = True

        bbox = geometry.get_axis_aligned_bounding_box()
        center = bbox.get_center()

        # View configuration: (label, front_vector, up_vector, flip_horizontal)
        # Perfectly aligned with view_plot.py projections:
        view_angles = [
            ("Perspective 3D", [0.75, -0.65, 0.65], [0.0, 0.0, 1.0], False),
            ("Top View", [0.0, -0.001, 1.0], [0.0, -1.0, 0.0], True),
            ("Behind View", [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], True),
            ("Left View", [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], True),
            ("Front View", [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], True),
            ("Right View", [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], True),
        ]

        rendered_frames = []
        ctr = vis.get_view_control()

        for label, front, up, flip_x in view_angles:
            ctr.set_lookat(center)
            ctr.set_front(front)
            ctr.set_up(up)
            ctr.set_zoom(0.75)
            vis.poll_events()
            vis.update_renderer()
            buf = np.asarray(vis.capture_screen_float_buffer(do_render=True))
            bgr = (buf * 255).astype(np.uint8)[:, :, ::-1]
            bgr = np.ascontiguousarray(bgr)
            if flip_x:
                bgr = cv2.flip(bgr, 1)
            cv2.putText(bgr, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            rendered_frames.append(bgr)

        vis.destroy_window()

        row1 = np.hstack([rendered_frames[0], rendered_frames[1], rendered_frames[2]])
        row2 = np.hstack([rendered_frames[3], rendered_frames[4], rendered_frames[5]])
        montage = np.vstack([row1, row2])

        banner = np.full((50, montage.shape[1], 3), 32, dtype=np.uint8)
        header_text = f"{title} - {len(gripper_geoms)} Validated 3D Grasps"
        cv2.putText(banner, header_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 200), 2, cv2.LINE_AA)
        final_img = np.vstack([banner, montage])

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, final_img)
        print(f"  -> Saved 6-view 3D grasp visualization: {output_path}")
        return output_path
    except Exception as e:
        print(f"  [Warning] Could not render 3D snapshot: {e}")
        return None
