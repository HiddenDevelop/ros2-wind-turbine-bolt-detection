"""RGB-D cap and mounting-plane geometry from kinect_hexcap_locator_node.py."""
import cv2
import numpy as np
from scipy.optimize import least_squares


def fit_plane_ransac(P, thresh, iters=300, seed=0):
    rng = np.random.default_rng(seed)
    N = len(P)
    best, best_cnt = None, -1
    # Sample three depth points to propose a plane. Score it by how many ring
    # points fall within the distance threshold (in metres).
    for _ in range(iters):
        s = P[rng.choice(N, 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        inl = np.abs((P - s[0]) @ n) < thresh
        c = int(inl.sum())
        if c > best_cnt:
            best_cnt, best = c, inl
    if best is None or best_cnt < 3:
        return None
    Q = P[best]
    p0 = Q.mean(0)
    # Refit the winning inliers by SVD. The least-varying direction is the
    # surface normal. Orient it toward the lens so a raised cap has positive height.
    n = np.linalg.svd(Q - p0, full_matrices=False)[2][2]
    if n @ p0 > 0:
        n = -n
    inl = np.abs((P - p0) @ n) < thresh
    return n, p0, inl


def plane_basis(n):
    # Build two in-plane unit axes for a local 2D fit around this bolt.
    ref = np.array([0., 1., 0.]) if abs(n[1]) < 0.9 else np.array([1., 0., 0.])
    e1 = np.cross(n, ref)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def hex_sd(uv, c, th, a):
    # The six outward face normals describe a regular hexagon. The largest
    # face residual is zero on the boundary and positive outside the hexagon.
    ang = th + np.arange(6) * np.pi / 3
    N = np.stack([np.cos(ang), np.sin(ang)], 1)
    return ((uv - c) @ N.T).max(1) - a


def fit_hex_cap(P_cap, n, p0, across_flats, cap_height, prm):
    # Signed distance along n measures protrusion above the local board plane.
    h = (P_cap - p0) @ n
    keep = (h > prm['min_h_m']) & (h < cap_height + 0.01)
    P, h = P_cap[keep], h[keep]
    if len(P) < 30:
        return None
    cand = h[h > np.percentile(h, 98) - 0.3 * cap_height]
    H = float(np.median(cand))
    sigma = 1.4826 * float(np.median(np.abs(cand - H)))
    top = h > H - max(prm['top_tol_m'], 2.5 * sigma)
    side = h < H - max(prm['top_tol_m'], 4.0 * sigma)
    H = float(np.median(h[top]))
    e1, e2 = plane_basis(n)
    # Remove height so top and side samples share a 2D footprint in metres.
    Q = P - np.outer(h, n) - p0
    uv = np.stack([Q @ e1, Q @ e2], 1)
    uv_top, uv_side = uv[top], uv[side]
    a = across_flats / 2
    c0 = uv_top.mean(0)
    w_prior = 0.1 * np.sqrt(len(uv_top))

    def resid(x):
        # Side samples should touch a face. Top samples may lie anywhere inside.
        # The last term mildly favors a center near the mean of the top samples.
        c, th = x[:2], x[2]
        return np.concatenate([hex_sd(uv_side, c, th, a),
                               np.maximum(0., hex_sd(uv_top, c, th, a)),
                               w_prior * (c - c0)])

    best = None
    # Try several starting rotations within the hexagon's 60-degree symmetry.
    # SciPy's robust least-squares loss reduces the influence of outlying samples.
    for th0 in np.deg2rad(np.arange(0, 60, 5)):
        sol = least_squares(resid, np.r_[c0, th0], loss='soft_l1', f_scale=0.001)
        if best is None or sol.cost < best.cost:
            best = sol
    c, th = best.x[:2], best.x[2]
    cost = float(np.sum(resid(best.x) ** 2))
    cost_rot = float(np.sum(resid(np.r_[c, th + np.pi / 6]) ** 2))
    sd_side = hex_sd(uv_side, c, th, a) if len(uv_side) else np.zeros(0)
    # Lift the fitted 2D center back onto the board, then move along the
    # surface normal by measured height H to reach the cap-top center.
    base = p0 + c[0] * e1 + c[1] * e2
    return dict(base_center=base, top_center=base + H * n, axis=n,
                flat_dir=np.cos(th) * e1 + np.sin(th) * e2,
                yaw_deg=float(np.rad2deg(th) % 60.),
                yaw_observable=bool(cost_rot > 1.5 * cost + 1e-9),
                height_meas=H,
                quality=dict(n_top=int(top.sum()), n_side=int(side.sum()),
                             depth_sigma_mm=sigma * 1e3,
                             side_rms_mm=float(np.sqrt(np.mean(sd_side**2)) * 1e3) if len(sd_side) else None,
                             top_outside_frac=float(np.mean(hex_sd(uv_top, c, th, a) > 0.002)),
                             height_err_mm=float((H - cap_height) * 1e3)))


def _disk(r):
    r = max(1, int(r))
    # OpenCV uses this disk-shaped neighborhood to shrink or grow image masks.
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))


def locate_caps(xyz, masks, confs, across_flats, cap_height, prm):
    z = xyz[..., 2]
    valid = (z > prm['min_z_m']) & (z < prm['max_z_m'])
    if len(masks) == 0:
        return []
    H, W = z.shape
    union = np.any(masks, 0)
    rng = np.random.default_rng(0)
    out = []
    for idx, (m, cf) in enumerate(zip(masks, confs)):
        ys, xs = np.nonzero(m)
        area = len(ys)
        if area < 50:
            continue
        ring_w = prm['ring_gap_px'] + prm['ring_scale'] * np.sqrt(area)
        pad = int(np.ceil(ring_w)) + prm['ring_gap_px'] + 2
        y0, y1 = max(0, ys.min()-pad), min(H, ys.max()+pad+1)
        x0, x1 = max(0, xs.min()-pad), min(W, xs.max()+pad+1)
        win = (slice(y0, y1), slice(x0, x1))
        m8 = m[win].astype(np.uint8)
        v = valid[win]
        # erode shrinks the bolt mask to avoid mixing board and bolt edge depths.
        # dilate grows a sampling ring around the bolt. Exclude the expanded masks
        # of all detections so neighboring bolt heads do not enter the board fit.
        union_dil = cv2.dilate(union[win].astype(np.uint8), _disk(prm['ring_gap_px'])) > 0
        core = (cv2.erode(m8, _disk(prm['erode_px'])) > 0) & v
        ring = (cv2.dilate(m8, _disk(ring_w)) > 0) & ~union_dil & v
        P_cap, P_ring = xyz[win][core], xyz[win][ring]
        if len(P_cap) < 30 or len(P_ring) < 50:
            continue
        if len(P_ring) > prm['max_ring_pts']:
            P_ring = P_ring[rng.choice(len(P_ring), prm['max_ring_pts'], replace=False)]
        # Fit a separate mounting plane for this bolt from the surrounding depth.
        plane = fit_plane_ransac(P_ring.astype(np.float64), prm['plane_inlier_m'])
        if plane is None:
            continue
        n, p0, inl = plane
        if inl.mean() < prm['min_plane_inlier_frac']:
            continue
        r = fit_hex_cap(P_cap.astype(np.float64), n, p0, across_flats, cap_height, prm)
        if r is None:
            continue
        r['quality']['plane_inlier_frac'] = float(inl.mean())
        r['quality']['depth_valid_frac'] = float(core.sum() / area)
        r['conf'], r['mask_index'] = float(cf), idx
        out.append(r)
    return out


def ray_map_from_camera_info(K, D, width, height):
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    pts = np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2)
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-8)
    # OpenCV undoes lens distortion using intrinsics K and distortion D.
    # The result at each pixel is a normalized ray (x, y, 1). Multiplying
    # by Kinect optical-axis depth later gives a 3D position in metres.
    if hasattr(cv2, 'undistortPointsIter'):
        und = cv2.undistortPointsIter(pts, K, D, None, None, crit)
    else:
        und = cv2.undistortPoints(pts, K, D)
    return und.reshape(height, width, 2).astype(np.float32)
