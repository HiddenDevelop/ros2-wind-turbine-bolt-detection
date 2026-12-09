#!/usr/bin/env python3
"""ROS 2 Azure Kinect + YOLO hex-cap localization in camera and ArUco frames.
All metric coordinates are metres; world origin is the marker centre projected
onto the board, X right, Y up, Z out of the printed face. Marker must be rigidly
attached to a planar board. Hybrid mode uses measured board plane and a known
hex-prism silhouette; its base Z is constrained, not independent ground truth.
Raw PnP / depth-only centre diagnostics are retained for validation.
V3: optional rgb_plane mode fits the RGB silhouette on the marker-defined
board plane using the surveyed cap dimensions; it does not use depth for
its centre, height or normal. The existing PnP/depth safety gates still
apply. This mode is a comparison experiment, not independent Z metrology.
"""
import json
import statistics
import time
from collections import deque
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Pose, PoseArray, TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import String, Header
from tf2_ros import TransformBroadcaster
import message_filters
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError
from ultralytics import YOLO

_ENCODINGS = {
    'bgr8': (np.uint8, 3), 'rgb8': (np.uint8, 3),
    'bgra8': (np.uint8, 4), 'rgba8': (np.uint8, 4),
    'mono8': (np.uint8, 1), '8UC1': (np.uint8, 1),
    'mono16': (np.uint16, 1), '16UC1': (np.uint16, 1),
    '32FC1': (np.float32, 1),
}


def imgmsg_to_numpy(msg):
    if msg.encoding not in _ENCODINGS:
        raise ValueError(f'Unsupported encoding: {msg.encoding}')
    dtype, ch = _ENCODINGS[msg.encoding]
    dt = np.dtype(dtype).newbyteorder('>' if msg.is_bigendian else '<')
    row_bytes = msg.width * ch * dt.itemsize
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :row_bytes]
    arr = np.ascontiguousarray(raw).view(dt).astype(dt.newbyteorder('='), copy=False)
    return arr.reshape(msg.height, msg.width, ch) if ch > 1 else arr.reshape(msg.height, msg.width)


def imgmsg_to_bgr(msg):
    img = imgmsg_to_numpy(msg)
    enc = msg.encoding
    if enc == 'bgr8':
        return img
    if enc == 'bgra8':
        return np.ascontiguousarray(img[..., :3])
    if enc == 'rgb8':
        return np.ascontiguousarray(img[..., ::-1])
    if enc == 'rgba8':
        return np.ascontiguousarray(img[..., 2::-1])
    if enc in ('mono8', '8UC1'):
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    raise ValueError(f'Cannot convert {enc} to BGR')


def fit_plane_ransac(P, thresh, iters=300, seed=0):
    rng = np.random.default_rng(seed)
    N = len(P)
    best, best_cnt = None, -1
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
    n = np.linalg.svd(Q - p0, full_matrices=False)[2][2]
    if n @ p0 > 0:
        n = -n
    inl = np.abs((P - p0) @ n) < thresh
    return n, p0, inl


def plane_basis(n):
    ref = np.array([0., 1., 0.]) if abs(n[1]) < 0.9 else np.array([1., 0., 0.])
    e1 = np.cross(n, ref)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def hex_sd(uv, c, th, a):
    ang = th + np.arange(6) * np.pi / 3
    N = np.stack([np.cos(ang), np.sin(ang)], 1)
    return ((uv - c) @ N.T).max(1) - a


def fit_hex_cap(P_cap, n, p0, across_flats, cap_height, prm):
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
    if np.count_nonzero(top) < 10:
        return None
    H = float(np.median(h[top]))
    e1, e2 = plane_basis(n)
    Q = P - np.outer(h, n) - p0
    uv = np.stack([Q @ e1, Q @ e2], 1)
    uv_top, uv_side = uv[top], uv[side]
    a = across_flats / 2
    c0 = uv_top.mean(0)
    w_prior = (0.05 if len(uv_side) >= 20 else 0.1) * np.sqrt(len(uv_top))

    def resid(x):
        c, th = x[:2], x[2]
        return np.concatenate([hex_sd(uv_side, c, th, a),
                               np.maximum(0., hex_sd(uv_top, c, th, a)),
                               w_prior * (c - c0)])

    best = None
    for th0 in np.deg2rad(np.arange(0, 60, 5)):
        sol = least_squares(resid, np.r_[c0, th0], loss='soft_l1', f_scale=0.001)
        if best is None or sol.cost < best.cost:
            best = sol
    c, th = best.x[:2], best.x[2]
    cost = float(np.sum(resid(best.x) ** 2))
    cost_rot = float(np.sum(resid(np.r_[c, th + np.pi / 6]) ** 2))
    sd_side = hex_sd(uv_side, c, th, a) if len(uv_side) else np.zeros(0)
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
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))


def locate_caps(xyz, masks, confs, across_flats, cap_height, prm, board=None, K=None, D=None, diagnostics=None):
    z = xyz[..., 2]
    valid = (z > prm['min_z_m']) & (z < prm['max_z_m'])
    if diagnostics is None:
        diagnostics = []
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
            diagnostics.append(dict(mask_index=idx, reason="small_mask"))
            continue
        ring_w = prm['ring_gap_px'] + prm['ring_scale'] * np.sqrt(area)
        pad = int(np.ceil(ring_w)) + prm['ring_gap_px'] + 2
        y0, y1 = max(0, ys.min()-pad), min(H, ys.max()+pad+1)
        x0, x1 = max(0, xs.min()-pad), min(W, xs.max()+pad+1)
        win = (slice(y0, y1), slice(x0, x1))
        m8 = m[win].astype(np.uint8)
        v = valid[win]
        union_dil = cv2.dilate(union[win].astype(np.uint8), _disk(prm['ring_gap_px'])) > 0
        core = ((cv2.erode(m8, _disk(prm['erode_px'])) > 0) if prm['erode_px'] > 0 else (m8 > 0)) & v
        ring = (cv2.dilate(m8, _disk(ring_w)) > 0) & ~union_dil & v
        P_cap, P_ring = xyz[win][core], xyz[win][ring]
        if len(P_cap) < 30:
            diagnostics.append(dict(mask_index=idx, reason='insufficient_cap_depth'))
            continue
        if board is not None:
            n, p0 = board['n'], board['p0']
            frac = float(np.mean(np.abs((P_ring-p0) @ n) < prm['plane_inlier_m'])) if len(P_ring) else 0.
            source = 'global'
        else:
            if len(P_ring) < 50:
                diagnostics.append(dict(mask_index=idx, reason='insufficient_ring_depth'))
                continue
            if len(P_ring) > prm['max_ring_pts']:
                P_ring = P_ring[rng.choice(len(P_ring), prm['max_ring_pts'], replace=False)]
            plane = fit_plane_ransac(P_ring.astype(np.float64), prm['plane_inlier_m'])
            if plane is None or plane[2].mean() < prm['min_plane_inlier_frac']:
                diagnostics.append(dict(mask_index=idx, reason='local_plane_failed'))
                continue
            n, p0, inl = plane
            frac, source = float(inl.mean()), 'local'
        r = fit_hex_cap(P_cap.astype(np.float64), n, p0, across_flats, cap_height, prm)
        if r is None:
            diagnostics.append(dict(mask_index=idx, reason='cap_height_or_depth_fit_failed'))
            continue
        r['quality']['plane_inlier_frac'] = frac
        r['quality']['plane_source'] = source
        r['quality']['depth_valid_frac'] = float(core.sum() / area)
        r['quality']['depth_base_center_m'] = r['base_center'].tolist()
        r['quality']['position_method'] = 'depth'
        if K is not None and prm['center_method'] == 'hybrid':
            # Fit the FULL projected prism, not the mask centroid or just its top.
            rgb = fit_rgb_prism(m8, x0, y0, K, D, n, p0, across_flats,
                                cap_height, r['base_center'], prm)
            if rgb is not None:
                delta = float(np.linalg.norm(rgb['base']-r['base_center'])*1000.)
                r['quality'].update(rgb_depth_xy_difference_mm=delta,
                    silhouette_rms_px=rgb['rms'], silhouette_span_px=rgb['span'],
                    rgb_base_center_m=rgb['base'].tolist(), silhouette_fit_valid=rgb['valid'])
                if rgb['valid'] and delta <= prm['max_center_disagreement_mm']:
                    # RGB constrains XY; depth still measures actual cap height.
                    r['base_center'] = rgb['base']
                    r['top_center'] = rgb['base'] + r['height_meas'] * n
                    r['flat_dir'] = rgb['flat']
                    r['yaw_deg'] = rgb['yaw']
                    r['yaw_observable'] = rgb['yaw_observable']
                    r['quality']['position_method'] = 'rgb_silhouette_depth_height'
                else:
                    r['quality']['center_warning'] = 'silhouette_or_disagreement_gate'
            else:
                r['quality']['center_warning'] = 'silhouette_unavailable'
        r['conf'], r['mask_index'] = float(cf), idx
        out.append(r)
    return out



def polygon_samples(poly, count=64):
    poly = np.asarray(poly, dtype=np.float64)
    edges = np.roll(poly, -1, axis=0) - poly
    lengths = np.linalg.norm(edges, axis=1)
    cum = np.r_[0., np.cumsum(lengths)]
    if cum[-1] < 1e-9:
        raise ValueError('Degenerate polygon')
    t = np.arange(count)*cum[-1]/count
    i = np.searchsorted(cum[1:], t, side='right')
    return poly[i] + edges[i]*((t-cum[i])/np.maximum(lengths[i],1e-12))[:,None]


def polygon_distance(points, poly):
    edges = np.roll(poly,-1,axis=0)-poly
    d = points[:,None,:]-poly[None,:,:]
    t = np.clip(np.sum(d*edges,axis=2)/np.maximum(np.sum(edges**2,axis=1),1e-12),0.,1.)
    return np.sqrt(np.min(np.sum((d-t[:,:,None]*edges)**2,axis=2),axis=1))


def fit_rgb_prism(mask, x0, y0, K, D, n, p0, across, height, base0, prm):
    # Convex silhouette in UNDISTORTED pixel space. A hexagonal prism is convex;
    # using its full silhouette explicitly models the visible side walls.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea).reshape(-1,2).astype(float)
    if len(contour) < 6 or cv2.contourArea(contour.astype(np.float32)) < 50:
        return None
    contour += [x0,y0]
    if (contour[:,0].min() <= 1 or contour[:,1].min() <= 1 or
        contour[:,0].max() >= prm['image_width']-2 or contour[:,1].max() >= prm['image_height']-2):
        return None  # clipped silhouettes cannot be trusted
    contour = cv2.undistortPoints(contour.reshape(-1,1,2),K,D,P=K).reshape(-1,2)
    try:
        observed = contour[ConvexHull(contour).vertices]
        obs_samples = polygon_samples(observed)
    except (QhullError, ValueError):
        return None
    span = float(np.min(np.ptp(observed,axis=0)))
    if span < 15.:
        return None
    e1,e2 = plane_basis(n)
    base0 = base0 - ((base0-p0) @ n)*n
    radius = across/np.sqrt(3.)
    # Optimize in mm for comparable numerical parameter scales.
    def project_model(x):
        c = base0 + (x[0]*e1+x[1]*e2)/1000.
        ang = x[2] + np.pi/6 + np.arange(6)*np.pi/3
        bot = c + radius*(np.cos(ang)[:,None]*e1+np.sin(ang)[:,None]*e2)
        verts = np.vstack((bot,bot+height*n))
        if np.any(verts[:,2] <= 0):
            raise ValueError('Behind camera')
        uvw = verts @ K.T
        uv = uvw[:,:2]/uvw[:,2,None]
        return uv[ConvexHull(uv).vertices]
    def residual(x):
        try:
            model = project_model(x)
            # Both directions prevent an oversized or undersized outline from winning.
            return np.r_[polygon_distance(obs_samples,model),
                         polygon_distance(polygon_samples(model),observed)]
        except (QhullError,ValueError):
            return np.full(128,1e3)
    best = None
    bound = max(30.,across*1000.)
    for th in np.deg2rad([0,15,30,45]):
        sol = least_squares(residual,[0.,0.,th], bounds=([-bound,-bound,-np.pi],[bound,bound,np.pi]),
                            loss='soft_l1',f_scale=2.,max_nfev=45,diff_step=1e-4)
        if best is None or sol.cost < best.cost:
            best = sol
    x = best.x
    rms = float(np.sqrt(np.mean(residual(x)**2)))
    # Compare a substantially different yaw at the fitted centre; symmetry is 60 deg.
    alt = float(np.sqrt(np.mean(residual([x[0],x[1],x[2]+np.pi/6])**2)))
    return dict(base=base0+(x[0]*e1+x[1]*e2)/1000.,
                flat=np.cos(x[2])*e1+np.sin(x[2])*e2,
                yaw=float(np.degrees(x[2])%60.), rms=rms, span=span,
                valid=bool(np.isfinite(rms) and rms <= prm['max_silhouette_rms_px'] and
                           rms/span <= 0.08 and max(abs(x[0]),abs(x[1])) < bound-0.5),
                yaw_observable=bool(alt > rms+1. and alt > 1.5*rms))


def locate_caps_rgb_plane(masks, confs, K, D, transform, across, height,
                          prm, depth_caps, diagnostics):
    """Fit each complete RGB mask to a known prism on the PnP board plane.

    Uses no depth samples for the fit or its initial centre. The independent
    RGB-D estimates are retained in quality metrics when available. Failed RGB
    fits are rejected, not silently replaced by a different estimator.
    """
    R_WC, t_WC = transform['R'], transform['t']
    n = R_WC[2].copy()                 # board +Z in camera coordinates
    p0 = -R_WC.T @ t_WC               # world origin in camera coordinates
    prior_depth = {c['mask_index']: c for c in depth_caps}
    out = []
    for idx, (mask, cf) in enumerate(zip(masks, confs)):
        ys, xs = np.nonzero(mask)
        if len(xs) < 50:
            diagnostics.append(dict(mask_index=idx, reason='rgb_plane_small_mask'))
            continue
        # The silhouette centroid is only a seed. The optimizer fits both faces
        # and visible sides; do not publish the centroid intersection itself.
        uv = np.array([[[np.median(xs), np.median(ys)]]], dtype=np.float64)
        xy = cv2.undistortPoints(uv, K, D).reshape(2)
        ray = np.r_[xy, 1.]
        den = float(ray @ n)
        incidence = abs(den) / np.linalg.norm(ray)
        if incidence < prm['min_rgb_plane_ray_cos']:
            diagnostics.append(dict(mask_index=idx, reason='rgb_plane_grazing_ray'))
            continue
        scale = float((p0 + height * .5 * n) @ n) / den
        if not np.isfinite(scale) or scale <= 0 or n @ p0 >= 0:
            diagnostics.append(dict(mask_index=idx, reason='rgb_plane_behind_camera'))
            continue
        base_seed = scale * ray - .5 * height * n
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        patch = mask[y0:y1, x0:x1].astype(np.uint8)
        rgb = fit_rgb_prism(patch, x0, y0, K, D, n, p0, across, height,
                            base_seed, prm)
        if rgb is None or not rgb['valid']:
            diagnostics.append(dict(mask_index=idx, reason='rgb_plane_silhouette_rejected',
                                    silhouette_rms_px=None if rgb is None else rgb['rms']))
            continue
        dc = prior_depth.get(idx)
        quality = dc['quality'].copy() if dc is not None else {}
        depth_base = None if dc is None else dc['base_center']
        raw_height = None if dc is None else float(dc['height_meas'] * 1000.)
        quality.update(position_method='rgb_plane_nominal_height',
                       plane_source='pnp_board',
                       depth_base_center_m=None if depth_base is None else depth_base.tolist(),
                       depth_height_mm=raw_height,
                       rgb_base_center_m=rgb['base'].tolist(),
                       silhouette_rms_px=rgb['rms'], silhouette_span_px=rgb['span'],
                       silhouette_fit_valid=True,
                       rgb_plane_ray_cos=float(incidence),
                       base_z_constrained=True, top_z_constrained=True,
                       height_source='nominal',
                       rgb_plane_depth_difference_mm=None if depth_base is None else
                           float(np.linalg.norm(rgb['base']-depth_base)*1000.))
        if depth_base is not None:
            delta = R_WC @ (rgb['base'] - depth_base) * 1000.
            quality['rgb_plane_minus_depth_world_mm'] = delta.tolist()
            quality['rgb_depth_xy_difference_mm'] = float(np.linalg.norm(delta[:2]))
        out.append(dict(base_center=rgb['base'], top_center=rgb['base']+height*n,
                        axis=n.copy(), flat_dir=rgb['flat'], yaw_deg=rgb['yaw'],
                        yaw_observable=rgb['yaw_observable'], height_meas=height,
                        conf=float(cf), mask_index=idx, quality=quality))
    return out


def angle_deg(a,b):
    return float(np.degrees(np.arccos(np.clip(a @ b,-1.,1.))))


def fit_shared_board(xyz, masks, marker_corners, marker_R, marker_t, marker_height, prm):
    # Seed with PnP, but estimate the actual plane from independently measured depth.
    # Grid sampling plus a depth slab exclude most holes/background; cap masks dilated.
    h,w = xyz.shape[:2]
    exclude = np.any(masks,axis=0).astype(np.uint8) if len(masks) else np.zeros((h,w),np.uint8)
    exclude = cv2.dilate(exclude,_disk(8))
    cv2.fillConvexPoly(exclude,np.round(marker_corners.reshape(4,2)).astype(np.int32),1)
    stride = max(2,int(np.sqrt(h*w/18000.)))
    P = xyz[::stride,::stride][exclude[::stride,::stride]==0].astype(float)
    P = P[np.isfinite(P).all(axis=1) & (P[:,2]>prm['min_z_m']) & (P[:,2]<prm['max_z_m'])]
    n0 = marker_R[:,2]
    pseed = marker_t-marker_height*n0
    P = P[np.abs((P-pseed) @ n0) < prm['board_gate_m']]
    if len(P)<100:
        return None
    rng=np.random.default_rng(7)
    if len(P)>3500:
        P=P[rng.choice(len(P),3500,replace=False)]
    best=None; best_count=0
    thresh=prm['board_inlier_m']
    for _ in range(200):
        q=P[rng.choice(len(P),3,replace=False)]
        n=np.cross(q[1]-q[0],q[2]-q[0]); norm=np.linalg.norm(n)
        if norm<1e-10: continue
        n/=norm
        if n@n0<0: n=-n
        if angle_deg(n,n0)>25.: continue
        if abs((q[0]-pseed)@n)>prm['board_gate_m']: continue
        inl=np.abs((P-q[0])@n)<thresh
        if inl.sum()>best_count:
            best_count=int(inl.sum()); best=inl
    if best is None or best_count<100 or best_count/len(P)<0.35:
        return None
    for _ in range(2):
        Q=P[best]; p0=Q.mean(0)
        _,sv,V=np.linalg.svd(Q-p0,full_matrices=False)
        n=V[-1]
        if n@n0<0: n=-n
        best=np.abs((P-p0)@n)<thresh
        if best.sum()<100: return None
    Q=P[best]; p0=Q.mean(0)
    _,sv,V=np.linalg.svd(Q-p0,full_matrices=False)
    n=V[-1]
    if n@n0<0: n=-n
    if sv[1]/np.sqrt(len(Q))<0.025 or angle_deg(n,n0)>25. or best.mean()<0.35:
        return None
    return dict(n=n,p0=p0,points=int(len(Q)),fraction=float(best.mean()),
                rms_mm=float(np.sqrt(np.mean(((Q-p0)@n)**2))*1000.))


def depth_constrained_marker(image_points, K, D, board, object_points, marker_height):
    # Intersect all corner rays with the independently fitted marker-surface plane.
    n=board['n']; p=board['p0']+marker_height*n
    rays=np.c_[cv2.undistortPoints(image_points.reshape(-1,1,2),K,D).reshape(-1,2),np.ones(4)]
    den=rays@n
    if np.any(np.abs(den)<0.1): return None
    scales=(p@n)/den
    if np.any(scales<=0): return None
    corners=rays*scales[:,None]
    t=corners.mean(0)
    # Average opposite edges for in-plane X; enforce right-handed normal.
    x=(corners[1]-corners[0])+(corners[2]-corners[3]); x-=n*(x@n)
    if np.linalg.norm(x)<1e-9: return None
    x/=np.linalg.norm(x); y=np.cross(n,x)
    R=np.column_stack((x,y,n))
    rv=cv2.Rodrigues(R)[0]
    uv=cv2.projectPoints(object_points,rv,t,K,D)[0].reshape(-1,2)
    rms=float(np.sqrt(np.mean(np.sum((uv-image_points)**2,axis=1))))
    lengths=np.linalg.norm(np.roll(corners,-1,axis=0)-corners,axis=1)
    return R,t,rv,rms,float(np.mean(lengths)*1000.)

def rot_to_quat(R):
    from scipy.spatial.transform import Rotation
    return tuple(Rotation.from_matrix(R).as_quat())


def ray_map_from_camera_info(K, D, width, height):
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    pts = np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2)
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-8)
    if hasattr(cv2, 'undistortPointsIter'):
        und = cv2.undistortPointsIter(pts, K, D, None, None, crit)
    else:
        und = cv2.undistortPoints(pts, K, D)
    return und.reshape(height, width, 2).astype(np.float32)


def transform_caps_to_world(caps, R_WC, t_WC):
    """Marker frame, optionally shifted down to the physical board surface."""
    out = []
    for c in caps:
        wc = c.copy()
        for key in ('base_center', 'top_center'):
            wc[key] = R_WC @ c[key] + t_WC
        for key in ('axis', 'flat_dir'):
            wc[key] = R_WC @ c[key]
        fx, fy, _ = wc['flat_dir']
        wc['yaw_deg'] = float(np.degrees(np.arctan2(fy, fx)) % 60.)
        wc['quality'] = c['quality'].copy()
        wc['quality']['board_normal_error_deg'] = float(np.degrees(np.arccos(np.clip(wc['axis'][2], -1., 1.))))
        wc['quality']['base_z_mm'] = float(wc['base_center'][2] * 1000.)
        out.append(wc)
    return out


def verify_coordinates(measured_m, ground_truth_mm):
    e = np.asarray(measured_m) * 1000. - np.asarray(ground_truth_mm)
    return dict(x_error_mm=float(e[0]), y_error_mm=float(e[1]), z_error_mm=float(e[2]),
                xy_error_mm=float(np.linalg.norm(e[:2])), total_error_mm=float(np.linalg.norm(e)))


class KinectHexCapLocatorNode(Node):
    def __init__(self):
        super().__init__('kinect_hexcap_locator_node')
        defaults = dict(model_path=str(Path(__file__).resolve().parent.parent / 'weights' / 'best.pt'),
                        image_topic='/k4a/rgb/image_raw', confidence=0.15, image_size=640,
                        inference_fps=30., device='cuda:0', depth_topic='/k4a/depth_to_rgb/image_raw',
                        camera_info_topic='/k4a/rgb/camera_info', across_flats_mm=65., cap_height_mm=25.,
                        output_point='top', depth_frames=1, sync_slop_s=0.02, show_window=True,
                        log_every_n=30, erode_px=3, ring_gap_px=6, ring_scale=0.6,
                        plane_inlier_mm=2., min_plane_inlier_frac=0.4, min_h_mm=2., top_tol_mm=3.,
                        min_z_m=0.25, max_z_m=3., aruco_id=0, aruco_size_mm=100.,
                        aruco_dictionary='DICT_5X5_50', world_frame='board_world',
                        max_reprojection_error_px=1., marker_height_mm=0., publish_tf=True,
                        max_board_normal_error_deg=15.,
                        calibration_mode='hybrid', use_global_plane=True,
                        board_gate_mm=50., board_inlier_mm=4.,
                        max_marker_plane_error_mm=35., max_hybrid_shift_mm=30.,
                        max_hybrid_reprojection_px=2., max_hybrid_angle_deg=8.,
                        center_method='hybrid', max_silhouette_rms_px=4.,
                        max_center_disagreement_mm=30., min_rgb_plane_ray_cos=0.15, diagnostics_jsonl='')
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        p = lambda name: self.get_parameter(name).value
        self.confidence, self.image_size, self.device = p('confidence'), p('image_size'), p('device')
        self.across_flats, self.cap_height = p('across_flats_mm') / 1000., p('cap_height_mm') / 1000.
        self.output_point, self.show_window = p('output_point'), p('show_window')
        if self.output_point not in ('top', 'base'):
            raise ValueError('output_point must be top or base')
        self.log_every_n = int(p('log_every_n'))
        self.depth_hist = deque(maxlen=max(1, int(p('depth_frames'))))
        self.prm = dict(erode_px=p('erode_px'), ring_gap_px=p('ring_gap_px'), ring_scale=p('ring_scale'),
                        plane_inlier_m=p('plane_inlier_mm') / 1000., min_plane_inlier_frac=p('min_plane_inlier_frac'),
                        min_h_m=p('min_h_mm') / 1000., top_tol_m=p('top_tol_mm') / 1000.,
                        min_z_m=p('min_z_m'), max_z_m=p('max_z_m'), max_ring_pts=4000)
        self.calibration_mode = p('calibration_mode')
        self.use_global_plane = p('use_global_plane')
        self.max_marker_plane_error = p('max_marker_plane_error_mm')
        self.max_hybrid_shift = p('max_hybrid_shift_mm')
        self.max_hybrid_reprojection = p('max_hybrid_reprojection_px')
        self.max_hybrid_angle = p('max_hybrid_angle_deg')
        self.prm.update(board_gate_m=p('board_gate_mm')/1000., board_inlier_m=p('board_inlier_mm')/1000.,
                        center_method=p('center_method'), max_silhouette_rms_px=p('max_silhouette_rms_px'),
                        max_center_disagreement_mm=p('max_center_disagreement_mm'),
                        min_rgb_plane_ray_cos=p('min_rgb_plane_ray_cos'))
        if self.calibration_mode not in ('pnp','hybrid') or self.prm['center_method'] not in ('depth','hybrid','rgb_plane'):
            raise ValueError('calibration_mode=pnp|hybrid; center_method=depth|hybrid|rgb_plane')
        if self.prm['center_method'] == 'rgb_plane' and self.calibration_mode != 'pnp':
            raise ValueError('rgb_plane requires calibration_mode=pnp to preserve an independent RGB reference')
        if not 0 < self.prm['min_rgb_plane_ray_cos'] < 1:
            raise ValueError('min_rgb_plane_ray_cos must be between 0 and 1')
        self.aruco_id = int(p('aruco_id'))
        self.aruco_size = p('aruco_size_mm') / 1000.
        self.marker_height = p('marker_height_mm') / 1000.
        self.world_frame = p('world_frame')
        self.max_reprojection_error = p('max_reprojection_error_px')
        self.max_normal_error = p('max_board_normal_error_deg')
        if self.aruco_size <= 0 or self.max_reprojection_error <= 0:
            raise ValueError('Marker size and reprojection threshold must be positive')
        if not hasattr(cv2, 'aruco'):
            raise RuntimeError('OpenCV build must include cv2.aruco')
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, p('aruco_dictionary')))
        params = cv2.aruco.DetectorParameters() if hasattr(cv2.aruco, 'DetectorParameters') else cv2.aruco.DetectorParameters_create()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.aruco_detector = cv2.aruco.ArucoDetector(dictionary, params) if hasattr(cv2.aruco, 'ArucoDetector') else None
        self.aruco_dict, self.aruco_params = dictionary, params
        s = self.aruco_size / 2.
        self.aruco_object_points = np.array([[-s,s,0.], [s,s,0.], [s,-s,0.], [-s,-s,0.]], dtype=np.float64)
        self.get_logger().info(f'Loading YOLO model: {p("model_path")}')
        self.model = YOLO(p('model_path'))
        self.latest = None
        self.K = self.D = self.ray_map = self.ray_map_size = None
        self.camera_info_frame = None
        self.depth_unit_logged = False
        self.timings = {'yolo': deque(maxlen=200), 'geom': deque(maxlen=200)}
        self.processed_frames = 0
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
        self.info_sub = self.create_subscription(CameraInfo, p('camera_info_topic'), self.info_callback, qos)
        self.rgb_sub = message_filters.Subscriber(self, Image, p('image_topic'), qos_profile=qos)
        self.depth_sub = message_filters.Subscriber(self, Image, p('depth_topic'), qos_profile=qos)
        self.sync = message_filters.ApproximateTimeSynchronizer([self.rgb_sub, self.depth_sub], queue_size=5, slop=float(p('sync_slop_s')))
        self.sync.registerCallback(self.pair_callback)
        self.pose_pub = self.create_publisher(PoseArray, '~/cap_poses', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '~/cap_markers', 10)
        self.json_pub = self.create_publisher(String, '~/caps_json', 10)
        self.world_pose_pub = self.create_publisher(PoseArray, '~/cap_poses_world', 10)
        self.world_marker_pub = self.create_publisher(MarkerArray, '~/cap_markers_world', 10)
        self.world_json_pub = self.create_publisher(String, '~/caps_world_json', 10)
        self.tf_broadcaster = TransformBroadcaster(self) if p('publish_tf') else None
        self.diagnostics_path = p('diagnostics_jsonl')
        self.diagnostics_file = open(Path(self.diagnostics_path).expanduser(), 'a', buffering=1) if self.diagnostics_path else None
        self.timer = self.create_timer(1. / max(float(p('inference_fps')), 0.1), self.process_frame)
        if self.show_window:
            cv2.namedWindow('Azure Kinect hex cap locator', cv2.WINDOW_NORMAL)
        self.get_logger().info(f'ArUco ID={self.aruco_id}, size={self.aruco_size*1000:.2f} mm, world={self.world_frame}')
        if self.depth_hist.maxlen > 1:
            self.get_logger().warn('Temporal depth median requires a static camera and scene.')

    def info_callback(self, msg):
        K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        D = np.array(msg.d, dtype=np.float64)
        size = (msg.width, msg.height)
        self.camera_info_frame = msg.header.frame_id
        if msg.distortion_model not in ('plumb_bob', 'rational_polynomial', '') or len(D) not in (0,4,5,8,12,14) or K[0,0] <= 0 or K[1,1] <= 0:
            self.ray_map = None
            self.get_logger().error('Unsupported or invalid RGB camera calibration.', throttle_duration_sec=5.)
            return
        if self.ray_map is not None and self.ray_map_size == size and np.allclose(K, self.K) and D.shape == self.D.shape and np.allclose(D, self.D):
            return
        self.K, self.D, self.ray_map_size = K, D, size
        self.ray_map = ray_map_from_camera_info(K, D, *size)
        self.depth_hist.clear()

    def pair_callback(self, rgb_msg, depth_msg):
        self.latest = (rgb_msg, depth_msg)

    def depth_to_meters(self, msg):
        d = imgmsg_to_numpy(msg)
        if msg.encoding in ('16UC1', 'mono16'):
            z, unit = d.astype(np.float32) / 1000., 'uint16 mm'
        elif msg.encoding == '32FC1':
            z, unit = d.astype(np.float32), '32FC1 m'
            z[~np.isfinite(z)] = 0.
            pos = z[z > 0]
            if pos.size and np.median(pos) > 50.:
                z /= 1000.
                unit = '32FC1 mm (heuristic)'
        else:
            raise ValueError(f'Unsupported depth encoding {msg.encoding}')
        if not self.depth_unit_logged:
            self.get_logger().info(f'Depth encoding: {msg.encoding} -> {unit}')
            self.depth_unit_logged = True
        return z

    def estimate_world_transform(self, frame, xyz, masks):
        """PnP and depth-plane pose are computed separately; never silently reuse stale TF."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.aruco_detector is not None:
            corners, ids, _ = self.aruco_detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)
        if ids is None:
            return None, 'marker_not_found', None
        matches = np.flatnonzero(ids.ravel() == self.aruco_id)
        if len(matches) != 1:
            return None, 'marker_missing_or_duplicate', None
        marker = corners[matches[0]]
        image_points = marker.reshape(4,2).astype(float)
        result = cv2.solvePnPGeneric(self.aruco_object_points,image_points,self.K,self.D,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        candidates=[]
        for rv,tv in zip(result[1],result[2]):
            R=cv2.Rodrigues(rv)[0]; t=tv.reshape(3)
            if not np.isfinite(R).all() or not np.isfinite(t).all(): continue
            if np.any((self.aruco_object_points@R.T+t)[:,2]<=0) or R[:,2]@t>=0: continue
            uv=cv2.projectPoints(self.aruco_object_points,rv,t,self.K,self.D)[0].reshape(4,2)
            rms=float(np.sqrt(np.mean(np.sum((uv-image_points)**2,axis=1))))
            if np.isfinite(rms) and rms<=self.max_reprojection_error:
                candidates.append((rms,R,t,rv))
        if not candidates: return None,'no_valid_marker_pose',None
        candidates.sort(key=lambda c:c[0])
        seed=candidates[0]
        board=fit_shared_board(xyz,masks,marker,seed[1],seed[2],self.marker_height,self.prm) if self.use_global_plane else None
        if board is not None:
            def score(c):
                rms,R,t,_=c
                return rms + angle_deg(R[:,2],board['n'])/5. + abs((t-board['p0'])@board['n']-self.marker_height)*1000./15.
            candidates.sort(key=score)
        rms,R,t,rv=candidates[0]
        raw_R,raw_t=R.copy(),t.copy()
        normal_error=angle_deg(R[:,2],board['n']) if board is not None else None
        plane_error=float(((t-board['p0'])@board['n']-self.marker_height)*1000.) if board is not None else None
        if board is not None and (abs(plane_error)>self.max_marker_plane_error or normal_error>self.max_normal_error):
            return None,'marker_depth_plane_disagreement',None
        mode='pnp'; note='depth_plane_unavailable' if board is None else 'pnp_requested'
        hybrid_rms=None; shift=None; width=None; turn=None
        if board is not None:
            refined=depth_constrained_marker(image_points,self.K,self.D,board,self.aruco_object_points,self.marker_height)
            if self.calibration_mode=='hybrid': note='hybrid_rejected'
            if refined is not None:
                R2,t2,rv2,hybrid_rms,width=refined
                shift=float(np.linalg.norm(t2-t)*1000.)
                turn=float(np.degrees(np.arccos(np.clip((np.trace(R2@R.T)-1)/2,-1.,1.))))
                if (self.calibration_mode=='hybrid' and hybrid_rms<=self.max_hybrid_reprojection and shift<=self.max_hybrid_shift and
                    turn<=self.max_hybrid_angle and abs(width-self.aruco_size*1000.)<=max(2.,self.aruco_size*1000.*0.035)):
                    R,t,rv=R2,t2,rv2; mode='hybrid'; note='depth_plane_accepted'
        offset=np.array([0.,0.,self.marker_height])
        return dict(R=R.T,t=-R.T@t+offset,rms=rms,normal_error=normal_error,
                    candidate_count=len(candidates),corners=marker,rvec=rv,tvec=t.reshape(3,1),
                    raw_R=raw_R.T,raw_t=-raw_R.T@raw_t+offset,mode=mode,note=note,
                    marker_plane_error_mm=plane_error,hybrid_rms=hybrid_rms,hybrid_shift_mm=shift,
                    hybrid_angle_deg=turn,depth_marker_width_mm=width),None,board

    def process_frame(self):
        if self.latest is None or self.ray_map is None:
            if self.show_window:
                cv2.waitKey(1)
            return
        rgb_msg, depth_msg = self.latest
        self.latest = None
        try:
            frame, z = imgmsg_to_bgr(rgb_msg), self.depth_to_meters(depth_msg)
        except Exception as e:
            self.get_logger().error(f'Image conversion failed: {e}')
            return
        h, w = frame.shape[:2]
        if z.shape != (h,w) or self.ray_map_size != (w,h):
            self.get_logger().error('RGB/depth/camera info size mismatch.', throttle_duration_sec=5.)
            return
        if not rgb_msg.header.frame_id or (self.camera_info_frame and self.camera_info_frame != rgb_msg.header.frame_id):
            self.get_logger().error('RGB image and CameraInfo frame IDs must match the RGB optical frame.', throttle_duration_sec=5.)
            return
        self.depth_hist.append(z)
        if len(self.depth_hist) > 1:
            stack = np.stack(self.depth_hist).astype(np.float32)
            stack[stack <= 0] = np.nan
            enough = np.sum(np.isfinite(stack),0) >= (len(self.depth_hist)+1)//2
            z = np.nan_to_num(np.nanmedian(stack,0))
            z[~enough] = 0.
        t0 = time.perf_counter()
        r = self.model.predict(source=frame, conf=self.confidence, imgsz=self.image_size, device=self.device, retina_masks=True, verbose=False)[0]
        if str(self.device).lower().startswith(('cuda','gpu')) or str(self.device).isdigit():
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        t1 = time.perf_counter()
        if r.masks is not None:
            masks = r.masks.data.cpu().numpy() > 0.5
            confs = r.boxes.conf.cpu().numpy()
        else:
            masks, confs = np.zeros((0,h,w),bool), np.zeros(0)
        if masks.shape[1:] != (h,w):
            self.get_logger().error('YOLO masks are not RGB-sized; cannot deproject.', throttle_duration_sec=5.)
            return
        xyz = np.empty((h,w,3), np.float32)
        xyz[...,0] = self.ray_map[...,0] * z
        xyz[...,1] = self.ray_map[...,1] * z
        xyz[...,2] = z
        self.prm.update(image_width=w,image_height=h)
        try:
            transform, reason, board = self.estimate_world_transform(frame,xyz,masks)
        except cv2.error as e:
            transform, reason, board = None, 'opencv_pose_error', None
            self.get_logger().warn(str(e), throttle_duration_sec=5.)
        diagnostics=[]
        caps=locate_caps(xyz,masks,confs,self.across_flats,self.cap_height,self.prm,board,self.K,self.D,diagnostics)
        world_caps = None
        if transform is not None and board is None and caps:
            # Retain original local-plane safety check if shared-plane fitting fails.
            err = float(np.median([angle_deg(c['axis'], transform['R'][2,:]) for c in caps]))
            transform['normal_error'] = err
            if err > self.max_normal_error:
                transform, reason = None, 'local_board_normal_disagreement'
        depth_diagnostics = None
        if transform is not None and self.prm['center_method'] == 'rgb_plane':
            depth_diagnostics, diagnostics = diagnostics, []
            caps = locate_caps_rgb_plane(masks, confs, self.K, self.D, transform,
                                        self.across_flats, self.cap_height, self.prm,
                                        caps, diagnostics)
        if transform is not None:
            world_caps = transform_caps_to_world(caps, transform['R'], transform['t'])
            for c,wc in zip(caps,world_caps):
                raw_base=transform['raw_R']@c['base_center']+transform['raw_t']
                depth_base=c['quality'].get('depth_base_center_m')
                raw_depth=None if depth_base is None else transform['raw_R']@np.asarray(depth_base)+transform['raw_t']
                wc['quality'].update(view_angle_deg=angle_deg(c['axis'], -c['base_center']/np.linalg.norm(c['base_center'])),
                                     pnp_base_center_mm=(raw_base*1000.).tolist(),
                                     pnp_depth_base_center_mm=None if raw_depth is None else (raw_depth*1000.).tolist(),
                                     base_z_constrained=bool(self.prm['center_method']=='rgb_plane' or
                                                             (transform['mode']=='hybrid' and board is not None)))
            self.broadcast_world_transform(rgb_msg.header, transform)
        else:
            self.get_logger().warn(f'World calibration invalid: {reason}', throttle_duration_sec=5.)
        self.frame_diagnostics=dict(rejected_masks=diagnostics, board=None if board is None else dict(
            points=board['points'],fraction=board['fraction'],rms_mm=board['rms_mm'],normal=board['n'].tolist()))
        if depth_diagnostics is not None:
            self.frame_diagnostics['depth_rejected_masks'] = depth_diagnostics
        t2 = time.perf_counter()
        self.publish(rgb_msg.header, caps)
        self.publish_world(rgb_msg.header, world_caps, transform, reason)
        self.log_timing((t1-t0)*1e3, (t2-t1)*1e3, len(caps), len(masks))
        if self.show_window:
            r.names = {**r.names, 0:'Hex Bolt'}
            vis = self.draw(r.plot(), caps, world_caps, transform)
            cv2.imshow('Azure Kinect hex cap locator', vis)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                rclpy.shutdown()

    def pose_of(self, c):
        zax = c['axis']
        xax = c['flat_dir'] - (c['flat_dir'] @ zax) * zax
        xax /= np.linalg.norm(xax)
        R = np.column_stack([xax, np.cross(zax,xax), zax])
        pos = c['top_center'] if self.output_point == 'top' else c['base_center']
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float,pos)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float,rot_to_quat(R))
        return pose

    def publish_geometry(self, header, caps, pose_pub, marker_pub):
        pa = PoseArray(header=header, poses=[self.pose_of(c) for c in caps])
        pose_pub.publish(pa)
        ma = MarkerArray()
        clear = Marker(header=header, action=Marker.DELETEALL)
        ma.markers.append(clear)
        for i,(c,pose) in enumerate(zip(caps,pa.poses)):
            s = Marker(header=header, ns='hexcap', id=i, type=Marker.SPHERE, action=Marker.ADD)
            s.pose = pose
            s.scale.x = s.scale.y = s.scale.z = 0.01
            s.color.r,s.color.g,s.color.b,s.color.a = 0.11,0.62,0.46,1.
            a = Marker(header=header, ns='hexcap_axis', id=i, type=Marker.ARROW, action=Marker.ADD)
            a.pose.position = pose.position
            R = np.column_stack([c['axis'], c['flat_dir'], np.cross(c['axis'],c['flat_dir'])])
            a.pose.orientation.x,a.pose.orientation.y,a.pose.orientation.z,a.pose.orientation.w = map(float,rot_to_quat(R))
            a.scale.x,a.scale.y,a.scale.z = 0.05,0.004,0.006
            a.color.r,a.color.g,a.color.b,a.color.a = 0.33,0.29,0.72,1.
            ma.markers.extend([s,a])
        marker_pub.publish(ma)
        return pa

    @staticmethod
    def caps_payload(caps):
        return [dict(index=i, mask_index=c['mask_index'], top_center=np.round(c['top_center'],5).tolist(),
                     base_center=np.round(c['base_center'],5).tolist(), axis=np.round(c['axis'],4).tolist(),
                     flat_dir=np.round(c['flat_dir'],4).tolist(), yaw_deg=round(c['yaw_deg'],2),
                     yaw_observable=c['yaw_observable'], conf=round(c['conf'],3), quality=c['quality']) for i,c in enumerate(caps)]

    @staticmethod
    def stamp(header):
        return header.stamp.sec + header.stamp.nanosec * 1e-9

    def publish(self, header, caps):
        pa = self.publish_geometry(header,caps,self.pose_pub,self.marker_pub)
        self.json_pub.publish(String(data=json.dumps(dict(stamp=self.stamp(header), frame_id=header.frame_id, caps=self.caps_payload(caps)))))
        if self.log_every_n > 0 and self.processed_frames % self.log_every_n == 0:
            lines = [f'CAMERA FRAME: {len(caps)} bolts']
            for i,(c,pose) in enumerate(zip(caps,pa.poses)):
                p = pose.position
                lines.append(f'Bolt {i}: X={p.x:.4f} Y={p.y:.4f} Z={p.z:.4f} m | local yaw={c["yaw_deg"]:.2f} deg | conf={c["conf"]:.3f} | quality={c["quality"]}')
            for (i,a),(j,b) in combinations(enumerate(pa.poses),2):
                d = np.array([a.position.x-b.position.x,a.position.y-b.position.y,a.position.z-b.position.z])
                lines.append(f'Bolt {i} <-> {j}: {np.linalg.norm(d):.4f} m')
            self.get_logger().info('\n'.join(lines))

    def publish_world(self, header, caps, transform, reason):
        world_header = Header(stamp=header.stamp, frame_id=self.world_frame)
        valid = transform is not None
        self.publish_geometry(world_header,caps if valid else [],self.world_pose_pub,self.world_marker_pub)
        payload = dict(stamp=self.stamp(header), frame_id=self.world_frame, units='m', aruco_id=self.aruco_id,
                       calibration_valid=valid, reason=reason, diagnostics=self.frame_diagnostics, caps=self.caps_payload(caps) if valid else [],
                       configured_marker_width_mm=self.aruco_size*1000.,
                       configured_marker_height_mm=self.marker_height*1000.,
                       configured_cap_height_mm=self.cap_height*1000.,
                       configured_across_flats_mm=self.across_flats*1000.,
                       requested_center_method=self.prm['center_method'])
        if valid:
            payload['pairwise_base_distances_mm'] = [dict(mask_indices=[a['mask_index'],b['mask_index']],
                selected=float(np.linalg.norm(a['base_center']-b['base_center'])*1000.),
                depth_only=None if (a['quality'].get('depth_base_center_m') is None or b['quality'].get('depth_base_center_m') is None) else
                float(np.linalg.norm(np.asarray(a['quality']['depth_base_center_m'])-np.asarray(b['quality']['depth_base_center_m']))*1000.))
                for a,b in combinations(caps,2)]
            payload.update(reprojection_error_px=transform['rms'], board_normal_error_deg=transform['normal_error'],
                           valid_pose_candidates=transform['candidate_count'], R_WC=transform['R'].tolist(), t_WC=transform['t'].tolist(),
                           calibration_mode=transform['mode'], calibration_note=transform['note'],
                           marker_plane_error_mm=transform['marker_plane_error_mm'], hybrid_reprojection_px=transform['hybrid_rms'],
                           hybrid_shift_mm=transform['hybrid_shift_mm'], hybrid_angle_deg=transform['hybrid_angle_deg'],
                           depth_marker_width_mm=transform['depth_marker_width_mm'],
                           pnp_R_WC=transform['raw_R'].tolist(),pnp_t_WC=transform['raw_t'].tolist())
            if self.log_every_n > 0 and self.processed_frames % self.log_every_n == 0:
                lines = [f'WORLD FRAME: {self.world_frame} | {transform["mode"]} | PnP RMS={transform["rms"]:.3f} px',
                         f'Calibration: {transform["note"]} | marker-plane error={transform["marker_plane_error_mm"]} mm | normal error={transform["normal_error"]} deg',
                         f'Marker configured={self.aruco_size*1000.:.2f} mm | depth inferred={transform["depth_marker_width_mm"]} mm | hybrid RMS={transform["hybrid_rms"]} px | hybrid shift={transform["hybrid_shift_mm"]} mm',
                         f'Board and rejected masks: {self.frame_diagnostics}']
                for i,c in enumerate(caps):
                    for point in ('base_center','top_center'):
                        x,y,z = c[point]*1000.
                        lines.append(f'Bolt {i} {point}: X={x:.2f} Y={y:.2f} Z={z:.2f} mm')
                    lines.append(f'  World yaw={c["yaw_deg"]:.2f} deg | observable={c["yaw_observable"]} | method={c["quality"]["position_method"]}')
                    lines.append(f'  PnP-only base (mm): {np.round(c["quality"]["pnp_base_center_mm"],2)} | RGB/depth XY difference (mm): {c["quality"].get("rgb_depth_xy_difference_mm")}')
                    if c['quality']['position_method']=='rgb_plane_nominal_height':
                        dp=c['quality']['pnp_depth_base_center_mm']
                        lines.append(f'  Depth-only base (mm): {None if dp is None else np.round(dp,2)} | measured depth height: {c["quality"]["depth_height_mm"]} mm | Z constrained by model')
                self.get_logger().info('\n'.join(lines))
        serialized = json.dumps(payload, allow_nan=False)
        self.world_json_pub.publish(String(data=serialized))
        if self.diagnostics_file is not None:
            try:
                self.diagnostics_file.write(serialized + '\n')
            except OSError as e:
                self.get_logger().error(f'Diagnostic recording failed: {e}')
                self.diagnostics_file.close()
                self.diagnostics_file = None

    def broadcast_world_transform(self, header, transform):
        if self.tf_broadcaster is None:
            return
        if header.frame_id == self.world_frame:
            return
        R_CW = transform['R'].T
        t_CW = -R_CW @ transform['t']
        tf = TransformStamped(header=header, child_frame_id=self.world_frame)
        tf.transform.translation.x,tf.transform.translation.y,tf.transform.translation.z = map(float,t_CW)
        tf.transform.rotation.x,tf.transform.rotation.y,tf.transform.rotation.z,tf.transform.rotation.w = map(float,rot_to_quat(R_CW))
        self.tf_broadcaster.sendTransform(tf)

    def draw(self, vis, caps, world_caps, transform):
        if transform is not None:
            cv2.aruco.drawDetectedMarkers(vis,[transform['corners']],np.array([[self.aruco_id]],dtype=np.int32))
            cv2.drawFrameAxes(vis,self.K,self.D,transform['rvec'],transform['tvec'],self.aruco_size/2.)
        status = f'WORLD {transform["mode"]} | PnP RMS {transform["rms"]:.2f} px' if transform is not None else 'WORLD INVALID - camera coordinates only'
        cv2.putText(vis,status,(15,35),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,220,0) if transform is not None else (0,0,255),2)
        if not caps:
            return vis
        pts = np.array([c['top_center'] for c in caps]+[c['base_center'] for c in caps])
        uv = cv2.projectPoints(pts,np.zeros(3),np.zeros(3),self.K,self.D)[0].reshape(-1,2)
        n = len(caps)
        for i,c in enumerate(caps):
            tu,bu = uv[i].astype(int),uv[n+i].astype(int)
            cv2.line(vis,tuple(bu),tuple(tu),(183,74,83),2)
            cv2.circle(vis,tuple(tu),6,(117,158,29),-1)
            cv2.circle(vis,tuple(bu),4,(48,90,216),-1)
            key = 'top_center' if self.output_point == 'top' else 'base_center'
            if world_caps is not None:
                x,y,z = world_caps[i][key]*1000.
                label = f'{i}: W ({x:.1f}, {y:.1f}, {z:.1f}) mm ' + ('RGB-plane' if c['quality']['position_method']=='rgb_plane_nominal_height' else ('RGB-D' if c['quality']['position_method'] != 'depth' else 'D'))
            else:
                x,y,z = c[key]
                label = f'{i}: C ({x:.3f}, {y:.3f}, {z:.3f}) m'
            anchor = tu if self.output_point == 'top' else bu
            cv2.putText(vis,label,(anchor[0]+10,anchor[1]-10),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,0),2)
        return vis

    def log_timing(self,yolo_ms,geom_ms,n_caps,n_masks):
        self.processed_frames += 1
        if self.processed_frames <= 10:
            return
        self.timings['yolo'].append(yolo_ms)
        self.timings['geom'].append(geom_ms)
        if self.log_every_n > 0 and self.processed_frames % self.log_every_n == 0:
            y,g = statistics.mean(self.timings['yolo']),statistics.mean(self.timings['geom'])
            self.get_logger().info(f'caps {n_caps}/{n_masks} | YOLO {y:.1f} ms | geometry + ArUco {g:.1f} ms | ~{1000./max(y+g,1e-6):.1f} FPS')

    def destroy_node(self):
        if self.diagnostics_file is not None:
            self.diagnostics_file.close()
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = KinectHexCapLocatorNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
