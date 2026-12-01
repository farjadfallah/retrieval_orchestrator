"""
grasp_utils.py
--------------
Functions related to grasp-pose pruning and filtering.
"""

from utils import angle_diff, distance


def grasps_too_close(g1, g2, dist_thresh, angle_thresh):
    """
    Return True when two grasps are considered duplicates.

    A grasp is a tuple *(cx, cy, theta, w)*.

    Two grasps are duplicates if:
    * They share almost the exact same spatial location (absolute dead-zone), OR
    * They are close to each other AND similarly oriented (similarity zone).
    """
    cx1, cy1, t1, w1 = g1
    cx2, cy2, t2, w2 = g2

    d = distance((cx1, cy1), (cx2, cy2))

    # Absolute dead-zone: same location → always a duplicate
    if d < (dist_thresh * 0.4):
        return True

    # Similarity zone: nearby AND similar orientation
    if d < dist_thresh and angle_diff(t1, t2) < angle_thresh:
        return True

    return False


def prune_grasps(grasps, dist_thresh=50, angle_thresh=25):
    """
    Remove near-duplicate grasps from *grasps*.

    Parameters
    ----------
    grasps : list of (cx, cy, theta, w)
    dist_thresh : float
        Maximum pixel distance below which two grasps may be considered duplicates.
    angle_thresh : float
        Maximum angular difference (degrees) for two close grasps to be considered
        duplicates.

    Returns
    -------
    list of (cx, cy, theta, w)
        Pruned list with duplicates removed.
    """
    kept = []
    for g in grasps:
        is_duplicate = any(
            grasps_too_close(g, kg, dist_thresh, angle_thresh) for kg in kept
        )
        if not is_duplicate:
            kept.append(g)
    return kept
