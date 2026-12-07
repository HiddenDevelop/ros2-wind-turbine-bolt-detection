#!/usr/bin/env python3
"""ROS 2 Azure Kinect + YOLO hex-cap localization in camera and ArUco frames.
All metric coordinates are metres; world origin is the marker centre, X right,
Y up, Z out of the printed face. Marker must be rigidly attached to the board.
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
    H = float(np.median(h[top]))
    e1, e2 = plane_basis(n)
    Q = P - np.outer(h, n) - p0
    uv = np.stack([Q @ e1, Q @ e2], 1)
    uv_top, uv_side = uv[top], uv[side]
    a = across_flats / 2
    c0 = uv_top.mean(0)
    w_prior = 0.1 * np.sqrt(len(uv_top))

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
    sd_side = hex_sd(uv_side, c, th, a) if len(sd_side) else np.zeros(0)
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
        union_dil = cv2.dilate(union[win].astype(np.uint8), _disk(prm['ring_gap_px'])) > 0
        core = (cv2.erode(m8, _disk(prm['erode_px'])) > 0) & v
        ring = (cv2.dilate(m8, _disk(ring_w)) > 0) & ~union_dil & v
        P_cap, P_ring = xyz[win][core], xyz[win][ring]
        if len(P_cap) < 30 or len(P_ring) < 50:
            continue
        if len(P_ring) > prm['max_ring_pts']:
            P_ring = P_ring[rng.choice(len(P_ring), prm['max_ring_pts'], replace=False)]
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
                        image_topic='/k4a/rgb/image_raw', confidence=0.5, image_size=640,
                        inference_fps=30., device='cuda:0', depth_topic='/k4a/depth_to_rgb/image_raw',
                        camera_info_topic='/k4a/rgb/camera_info', across_flats_mm=65., cap_height_mm=25.,
                        output_point='top', depth_frames=1, sync_slop_s=0.02, show_window=True,
                        log_every_n=30, erode_px=3, ring_gap_px=6, ring_scale=0.6,
                        plane_inlier_mm=2., min_plane_inlier_frac=0.4, min_h_mm=2., top_tol_mm=3.,
                        min_z_m=0.25, max_z_m=3., aruco_id=0, aruco_size_mm=100.,
                        aruco_dictionary='DICT_4X4_50', world_frame='board_world',
                        max_reprojection_error_px=1., marker_height_mm=0., publish_tf=True,
                        max_board_normal_error_deg=15.)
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

    def estimate_world_transform(self, frame, caps):
        """Evaluate both IPPE candidates; use depth-board normals to reject/resolve ambiguity."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.aruco_detector is not None:
            corners, ids, _ = self.aruco_detector.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)
        if ids is None:
            return None, 'marker_not_found'
        matches = np.flatnonzero(ids.ravel() == self.aruco_id)
        if len(matches) != 1:
            return None, 'marker_missing_or_duplicate'
        image_points = corners[matches[0]].reshape(4, 2).astype(np.float64)
        result = cv2.solvePnPGeneric(self.aruco_object_points, image_points, self.K, self.D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        candidates = []
        for rvec, tvec in zip(result[1], result[2]):
            R_CW = cv2.Rodrigues(rvec)[0]
            t_CW = tvec.reshape(3)
            if not np.all(np.isfinite(R_CW)) or not np.all(np.isfinite(t_CW)):
                continue
            if np.any((self.aruco_object_points @ R_CW.T + t_CW)[:,2] <= 0) or R_CW[:,2] @ t_CW >= 0:
                continue
            projected = cv2.projectPoints(self.aruco_object_points, rvec, tvec, self.K, self.D)[0].reshape(4,2)
            rms = float(np.sqrt(np.mean(np.sum((projected-image_points)**2, axis=1))))
            if not np.isfinite(rms) or rms > self.max_reprojection_error:
                continue
            normal_error = None
            if caps:
                normal_error = float(np.median([np.degrees(np.arccos(np.clip(c['axis'] @ R_CW[:,2], -1., 1.))) for c in caps]))
                if normal_error > self.max_normal_error:
                    continue
            candidates.append((rms, normal_error, R_CW, t_CW, rvec, tvec))
        if not candidates:
            return None, 'no_valid_marker_pose'
        # Among image-consistent poses, prefer the board-normal-consistent pose.
        candidates.sort(key=lambda c: (c[1] if c[1] is not None else c[0], c[0]))
        rms, normal_error, R_CW, t_CW, rvec, tvec = candidates[0]
        R_WC = R_CW.T
        # If marker is above board, world origin is directly below its centre.
        t_WC = -R_WC @ t_CW + np.array([0., 0., self.marker_height])
        return dict(R=R_WC, t=t_WC, rms=rms, normal_error=normal_error,
                    candidate_count=len(candidates), corners=corners[matches[0]], rvec=rvec, tvec=tvec), None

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
        caps = locate_caps(xyz, masks, confs, self.across_flats, self.cap_height, self.prm)
        try:
            transform, reason = self.estimate_world_transform(frame, caps)
        except cv2.error as e:
            transform, reason = None, 'opencv_pose_error'
            self.get_logger().warn(str(e), throttle_duration_sec=5.)
        world_caps = None
        if transform is not None:
            world_caps = transform_caps_to_world(caps, transform['R'], transform['t'])
            self.broadcast_world_transform(rgb_msg.header, transform)
        else:
            self.get_logger().warn(f'World calibration invalid: {reason}', throttle_duration_sec=5.)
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
                       calibration_valid=valid, reason=reason, caps=self.caps_payload(caps) if valid else [])
        if valid:
            payload.update(reprojection_error_px=transform['rms'], board_normal_error_deg=transform['normal_error'],
                           valid_pose_candidates=transform['candidate_count'], R_WC=transform['R'].tolist(), t_WC=transform['t'].tolist())
            if self.log_every_n > 0 and self.processed_frames % self.log_every_n == 0:
                lines = [f'WORLD FRAME: {self.world_frame} | reprojection={transform["rms"]:.3f} px']
                for i,c in enumerate(caps):
                    for point in ('base_center','top_center'):
                        x,y,z = c[point]*1000.
                        lines.append(f'Bolt {i} {point}: X={x:.2f} Y={y:.2f} Z={z:.2f} mm')
                    lines.append(f'  World yaw={c["yaw_deg"]:.2f} deg | observable={c["yaw_observable"]}')
                self.get_logger().info('\n'.join(lines))
        self.world_json_pub.publish(String(data=json.dumps(payload)))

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
        status = f'WORLD valid | RMS {transform["rms"]:.2f} px' if transform is not None else 'WORLD INVALID - camera coordinates only'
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
                label = f'{i}: W ({x:.1f}, {y:.1f}, {z:.1f}) mm'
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
