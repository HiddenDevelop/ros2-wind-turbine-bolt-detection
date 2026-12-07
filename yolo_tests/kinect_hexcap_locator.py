#!/usr/bin/env python3
"""
kinect_hexcap_locator_node.py

ROS 2 node: YOLO-seg hex-cap masks + Azure Kinect registered depth
-> 3D cap poses in the RGB camera frame.

Subscribes (Azure_Kinect_ROS_Driver, namespace /k4a):
  /k4a/rgb/image_raw            colour image (raw, i.e. distorted)
  /k4a/depth_to_rgb/image_raw   depth already registered pixel-for-pixel to the colour image
  /k4a/rgb/camera_info          colour intrinsics + distortion

Publishes (all stamped with the colour image's header, frame = rgb camera frame):
  ~/cap_poses    geometry_msgs/PoseArray   position = top-face centre (or base, see
                                           'output_point'); z axis = board normal pointing
                                           out of the board, x axis = toward a hex flat (yaw)
  ~/cap_markers  visualization_msgs/MarkerArray   for RViz
  ~/caps_json    std_msgs/String           full results + quality metrics per cap

Geometry (per cap): fit the local board plane from a ring of depth points around the
mask, measure each mask point's height above it, project the points onto the plane along
its normal, and fit a hexagon of known size (side-wall points on the outline, top-face
points inside). This removes the ~10 mm bias of the mask centroid at oblique angles.
"""

import json
import statistics
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Pose, PoseArray
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import String
import message_filters
from scipy.optimize import least_squares
from ultralytics import YOLO

from itertools import combinations
import math



# =========================================================================== #
# Image conversion without cv_bridge
#   ROS Jazzy's cv_bridge is compiled against the system NumPy 1.x and crashes
#   inside a venv with NumPy 2.x. sensor_msgs/Image is just a byte buffer, so
#   convert it directly.
# =========================================================================== #
_ENCODINGS = {
    'bgr8': (np.uint8, 3), 'rgb8': (np.uint8, 3),
    'bgra8': (np.uint8, 4), 'rgba8': (np.uint8, 4),
    'mono8': (np.uint8, 1), '8UC1': (np.uint8, 1),
    'mono16': (np.uint16, 1), '16UC1': (np.uint16, 1),
    '32FC1': (np.float32, 1),
}


def imgmsg_to_numpy(msg):
    """sensor_msgs/Image -> (H, W) or (H, W, C) array, honouring step padding and endianness."""
    if msg.encoding not in _ENCODINGS:
        raise ValueError(f'Unsupported image encoding: {msg.encoding}')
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


# =========================================================================== #
# Geometry (pure numpy / scipy, no ROS)
# =========================================================================== #
def fit_plane_ransac(P, thresh, iters=300, seed=0):
    """Return (n, p0, inlier_mask). n is oriented toward the camera (origin)."""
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
    Q = P[best]
    p0 = Q.mean(0)
    n = np.linalg.svd(Q - p0, full_matrices=False)[2][2]
    if n @ p0 > 0:                      # camera at origin: make n face it
        n = -n
    inl = np.abs((P - p0) @ n) < thresh
    return n, p0, inl


def plane_basis(n):
    ref = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, ref)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def hex_sd(uv, c, th, a):
    """Signed distance to a regular hexagon (apothem a, centre c, flat-normal angle th)."""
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
    side = h < H - max(prm['top_tol_m'], 4.0 * sigma)   # dead band in between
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
                               np.maximum(0.0, hex_sd(uv_top, c, th, a)),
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
    return dict(
        base_center=base,
        top_center=base + H * n,
        axis=n,
        flat_dir=np.cos(th) * e1 + np.sin(th) * e2,
        yaw_deg=float(np.rad2deg(th) % 60.0),
        yaw_observable=bool(cost_rot > 1.5 * cost + 1e-9),
        height_meas=H,
        quality=dict(
            n_top=int(top.sum()), n_side=int(side.sum()),
            depth_sigma_mm=sigma * 1e3,
            side_rms_mm=float(np.sqrt(np.mean(sd_side ** 2)) * 1e3) if len(sd_side) else None,
            top_outside_frac=float(np.mean(hex_sd(uv_top, c, th, a) > 0.002)),
            height_err_mm=float((H - cap_height) * 1e3),
        ),
    )


def _disk(r):
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def locate_caps(xyz, masks, confs, across_flats, cap_height, prm):
    """xyz: (H,W,3) metres in the colour frame, 0 = invalid. masks: (K,H,W) bool."""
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
        # Work in a window around this mask only (full-frame morphology per cap
        # is slow and memory-hungry at 2048x1536).
        ring_w = prm['ring_gap_px'] + prm['ring_scale'] * np.sqrt(area)
        pad = int(np.ceil(ring_w)) + prm['ring_gap_px'] + 2
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
        win = (slice(y0, y1), slice(x0, x1))
        m8 = m[win].astype(np.uint8)
        v = valid[win]
        union_dil = cv2.dilate(union[win].astype(np.uint8), _disk(prm['ring_gap_px'])) > 0
        core = (cv2.erode(m8, _disk(prm['erode_px'])) > 0) & v
        ring = (cv2.dilate(m8, _disk(ring_w)) > 0) & ~union_dil & v
        xyz_w = xyz[win]
        P_cap, P_ring = xyz_w[core], xyz_w[ring]
        if len(P_cap) < 30 or len(P_ring) < 50:
            continue
        if len(P_ring) > prm['max_ring_pts']:
            P_ring = P_ring[rng.choice(len(P_ring), prm['max_ring_pts'], replace=False)]
        n, p0, inl = fit_plane_ransac(P_ring.astype(np.float64), prm['plane_inlier_m'])
        if inl.mean() < prm['min_plane_inlier_frac']:
            continue
        r = fit_hex_cap(P_cap.astype(np.float64), n, p0, across_flats, cap_height, prm)
        if r is None:
            continue
        r['quality']['plane_inlier_frac'] = float(inl.mean())
        r['quality']['depth_valid_frac'] = float(core.sum() / area)
        r['conf'] = float(cf)
        r['mask_index'] = idx
        out.append(r)
    return out


def rot_to_quat(R):
    """3x3 rotation matrix -> (x, y, z, w)."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
                (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[i] = 0.25 * s
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return tuple(q)


def ray_map_from_camera_info(K, D, width, height):
    """Per-pixel normalised ray (x/z, y/z) for the *distorted* colour image."""
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    pts = np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2)
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-8)
    if hasattr(cv2, 'undistortPointsIter'):            # OpenCV 4.x
        und = cv2.undistortPointsIter(pts, K, D, None, None, crit)
    else:                                              # OpenCV 5.x merged it in
        und = cv2.undistortPoints(pts, K, D, R=None, P=None, criteria=crit)
    return und.reshape(height, width, 2).astype(np.float32)


# =========================================================================== #
# ROS 2 node
# =========================================================================== #
class KinectHexCapLocatorNode(Node):

    def __init__(self):
        super().__init__('kinect_hexcap_locator_node')

        # Same parameters as kinect_segmentation_node ...
        self.declare_parameter(
            'model_path',
            str(Path(__file__).resolve().parent.parent / 'weights' / 'best.pt'))
        self.declare_parameter('image_topic', '/k4a/rgb/image_raw')
        self.declare_parameter('confidence', 0.5)
        self.declare_parameter('image_size', 640)
        self.declare_parameter('inference_fps', 30.0)
        self.declare_parameter('device', 'cuda:0')
        # ... plus what the 3D step needs
        self.declare_parameter('depth_topic', '/k4a/depth_to_rgb/image_raw')
        self.declare_parameter('camera_info_topic', '/k4a/rgb/camera_info')
        self.declare_parameter('across_flats_mm', 65.0)   # MEASURE YOUR CAPS
        self.declare_parameter('cap_height_mm', 25.0)     # protrusion above the board
        self.declare_parameter('output_point', 'top')     # 'top' or 'base'
        self.declare_parameter('depth_frames', 1)         # >1: per-pixel median (static scene)
        self.declare_parameter('sync_slop_s', 0.02)
        self.declare_parameter('show_window', True)
        self.declare_parameter('log_every_n', 30)
        # geometry tuning
        self.declare_parameter('erode_px', 3)
        self.declare_parameter('ring_gap_px', 6)
        self.declare_parameter('ring_scale', 0.6)
        self.declare_parameter('plane_inlier_mm', 2.0)
        self.declare_parameter('min_plane_inlier_frac', 0.4)
        self.declare_parameter('min_h_mm', 2.0)
        self.declare_parameter('top_tol_mm', 3.0)
        self.declare_parameter('min_z_m', 0.25)
        self.declare_parameter('max_z_m', 3.0)

        p = lambda name: self.get_parameter(name).value
        model_path = p('model_path')
        image_topic, depth_topic, info_topic = p('image_topic'), p('depth_topic'), p('camera_info_topic')
        self.confidence = p('confidence')
        self.image_size = p('image_size')
        self.device = p('device')
        self.across_flats = p('across_flats_mm') / 1000.0
        self.cap_height = p('cap_height_mm') / 1000.0
        self.output_point = p('output_point')
        self.show_window = p('show_window')
        self.log_every_n = int(p('log_every_n'))
        self.depth_hist = deque(maxlen=max(1, int(p('depth_frames'))))
        self.prm = dict(
            erode_px=p('erode_px'), ring_gap_px=p('ring_gap_px'), ring_scale=p('ring_scale'),
            plane_inlier_m=p('plane_inlier_mm') / 1000.0,
            min_plane_inlier_frac=p('min_plane_inlier_frac'),
            min_h_m=p('min_h_mm') / 1000.0, top_tol_m=p('top_tol_mm') / 1000.0,
            min_z_m=p('min_z_m'), max_z_m=p('max_z_m'), max_ring_pts=4000)

        self.get_logger().info(f'Loading YOLO model: {model_path}')
        self.model = YOLO(model_path)

        self.latest = None          # (rgb_msg, depth_msg)
        self.K = self.D = None
        self.ray_map = None
        self.ray_map_size = None
        self.depth_unit_logged = False
        self.timings = {'yolo': deque(maxlen=200), 'geom': deque(maxlen=200)}
        self.processed_frames = 0

        # Camera-friendly QoS (depth > 1 so the synchroniser can pair messages)
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=5)

        self.info_sub = self.create_subscription(CameraInfo, info_topic, self.info_callback, qos)
        rgb_sub = message_filters.Subscriber(self, Image, image_topic, qos_profile=qos)
        depth_sub = message_filters.Subscriber(self, Image, depth_topic, qos_profile=qos)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub], queue_size=5, slop=float(p('sync_slop_s')))
        self.sync.registerCallback(self.pair_callback)

        self.pose_pub = self.create_publisher(PoseArray, '~/cap_poses', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '~/cap_markers', 10)
        self.json_pub = self.create_publisher(String, '~/caps_json', 10)

        self.timer = self.create_timer(1.0 / max(float(p('inference_fps')), 0.1), self.process_frame)

        if self.show_window:
            cv2.namedWindow('Azure Kinect hex cap locator', cv2.WINDOW_NORMAL)

        self.get_logger().info(f'RGB: {image_topic} | depth: {depth_topic} | info: {info_topic}')
        self.get_logger().info(
            f'Cap spec: {p("across_flats_mm"):.1f} mm across flats, '
            f'{p("cap_height_mm"):.1f} mm tall')

    # ------------------------------------------------------------------ inputs
    def info_callback(self, msg: CameraInfo):
        K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        D = np.array(msg.d, dtype=np.float64)
        size = (msg.width, msg.height)
        if (self.ray_map is not None and self.ray_map_size == size
                and np.allclose(K, self.K) and np.allclose(D, self.D)):
            return
        self.get_logger().info(
            f'Building ray map {size[0]}x{size[1]} ({msg.distortion_model}, {len(D)} coeffs)')
        self.K, self.D, self.ray_map_size = K, D, size
        self.ray_map = ray_map_from_camera_info(K, D, *size)

    def pair_callback(self, rgb_msg: Image, depth_msg: Image):
        self.latest = (rgb_msg, depth_msg)

    def depth_to_meters(self, msg: Image):
        d = imgmsg_to_numpy(msg)
        if msg.encoding in ('16UC1', 'mono16'):
            z = d.astype(np.float32) / 1000.0
            unit = 'uint16 mm'
        else:                                   # 32FC1
            z = d.astype(np.float32)
            z[~np.isfinite(z)] = 0.0
            unit = '32FC1 m'
            pos = z[z > 0]
            if pos.size and np.median(pos) > 50.0:   # float but in mm
                z /= 1000.0
                unit = '32FC1 mm'
        if not self.depth_unit_logged:
            self.get_logger().info(f'Depth encoding: {msg.encoding} -> treating as {unit}')
            self.depth_unit_logged = True
        return z

    # ------------------------------------------------------------- processing
    def process_frame(self):
        if self.latest is None or self.ray_map is None:
            if self.show_window:
                cv2.waitKey(1)
            return
        rgb_msg, depth_msg = self.latest
        self.latest = None

        try:
            frame = imgmsg_to_bgr(rgb_msg)
            z = self.depth_to_meters(depth_msg)
        except Exception as e:
            self.get_logger().error(f'Image conversion failed: {e}')
            return

        h, w = frame.shape[:2]
        if z.shape != (h, w) or self.ray_map_size != (w, h):
            self.get_logger().error(
                f'Size mismatch: rgb {w}x{h}, depth {z.shape[1]}x{z.shape[0]}, '
                f'camera_info {self.ray_map_size}. Use depth_to_rgb and rgb/camera_info.',
                throttle_duration_sec=5.0)
            return

        # optional temporal median (only valid for a static camera + scene)
        self.depth_hist.append(z)
        if len(self.depth_hist) > 1:
            stack = np.stack(self.depth_hist).astype(np.float32)
            stack[stack <= 0] = np.nan
            enough = np.sum(np.isfinite(stack), 0) >= (len(self.depth_hist) + 1) // 2
            z = np.nan_to_num(np.nanmedian(stack, 0))
            z[~enough] = 0.0

        # ---- YOLO
        t0 = time.perf_counter()
        results = self.model.predict(source=frame, conf=self.confidence, imgsz=self.image_size,
                                     device=self.device, retina_masks=True, verbose=False)
        if str(self.device).lower().startswith(('cuda', 'gpu')) or str(self.device).isdigit():
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        t1 = time.perf_counter()

        r = results[0]
        if r.masks is not None:
            masks = r.masks.data.cpu().numpy() > 0.5      # full-res thanks to retina_masks
            confs = r.boxes.conf.cpu().numpy()
        else:
            masks, confs = np.zeros((0, h, w), bool), np.zeros(0)

        # ---- 3D
        xyz = np.empty((h, w, 3), np.float32)
        xyz[..., 0] = self.ray_map[..., 0] * z
        xyz[..., 1] = self.ray_map[..., 1] * z
        xyz[..., 2] = z
        caps = locate_caps(xyz, masks, confs, self.across_flats, self.cap_height, self.prm)
        t2 = time.perf_counter()

        self.publish(rgb_msg.header, caps)
        self.log_timing((t1 - t0) * 1e3, (t2 - t1) * 1e3, len(caps), len(masks))

        if self.show_window:
            r.names = {**r.names, 0: 'Hex Bolt'}
            vis = self.draw(r.plot(), caps)
            cv2.imshow('Azure Kinect hex cap locator', vis)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                rclpy.shutdown()

    # ---------------------------------------------------------------- outputs
    def pose_of(self, c):
        zax = c['axis']
        xax = c['flat_dir'] - (c['flat_dir'] @ zax) * zax
        xax /= np.linalg.norm(xax)
        R = np.column_stack([xax, np.cross(zax, xax), zax])
        pos = c['top_center'] if self.output_point == 'top' else c['base_center']
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, pos)
        q = rot_to_quat(R)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, q)
        return pose
    def publish(self, header, caps):
        pa = PoseArray()
        pa.header = header
        pa.poses = [self.pose_of(c) for c in caps]
        self.pose_pub.publish(pa)

        # Log detected bolt positions to terminal
        if caps:
            display_msg = ''
            display_msg += f'\n========== DETECTED BOLTS ({len(caps)}) =========='

            for i, (c, pose) in enumerate(zip(caps, pa.poses)):
                display_msg += (
                    f'\nBolt {i}:\n'
                    f'  Position ({self.output_point}): '
                    f'X={pose.position.x:.4f} m, '
                    f'Y={pose.position.y:.4f} m, '
                    f'Z={pose.position.z:.4f} m\n'
                    f'  Yaw: {c["yaw_deg"]:.2f} deg\n'
                    f'  Confidence: {c["conf"]:.3f}\n'
                    f'  Quality: {c["quality"]}'
                )

            # Calculate pairwise Euclidean distances
            display_msg += '\n\n========== PAIRWISE DISTANCES =========='

            for (i, pose1), (j, pose2) in combinations(enumerate(pa.poses), 2):
                dx = pose1.position.x - pose2.position.x
                dy = pose1.position.y - pose2.position.y
                dz = pose1.position.z - pose2.position.z

                distance = math.sqrt(dx**2 + dy**2 + dz**2)

                display_msg += (
                    f'\nBolt {i} <-> Bolt {j}: '
                    f'{distance:.4f} m'
                )

            display_msg += '\n=========================================='
            self.get_logger().info(display_msg)

        else:
            self.get_logger().info('No bolts detected.')


        ma = MarkerArray()
        clear = Marker()
        clear.header = header
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        for i, (c, pose) in enumerate(zip(caps, pa.poses)):
            s = Marker()
            s.header, s.ns, s.id, s.type, s.action = header, 'hexcap', i, Marker.SPHERE, Marker.ADD
            s.pose = pose
            s.scale.x = s.scale.y = s.scale.z = 0.01
            s.color.r, s.color.g, s.color.b, s.color.a = 0.11, 0.62, 0.46, 1.0
            a = Marker()
            a.header, a.ns, a.id, a.type, a.action = header, 'hexcap_axis', i, Marker.ARROW, Marker.ADD
            a.pose = Pose()                       # ARROW points along its pose's +x: use the normal
            a.pose.position = pose.position
            R = np.column_stack([c['axis'], c['flat_dir'], np.cross(c['axis'], c['flat_dir'])])
            q = rot_to_quat(R)
            a.pose.orientation.x, a.pose.orientation.y, a.pose.orientation.z, a.pose.orientation.w = map(float, q)
            a.scale.x, a.scale.y, a.scale.z = 0.05, 0.004, 0.006
            a.color.r, a.color.g, a.color.b, a.color.a = 0.33, 0.29, 0.72, 1.0
            ma.markers += [s, a]
        self.marker_pub.publish(ma)

        js = [dict(
            top_center=np.round(c['top_center'], 5).tolist(),
            base_center=np.round(c['base_center'], 5).tolist(),
            axis=np.round(c['axis'], 4).tolist(),
            yaw_deg=round(c['yaw_deg'], 2), yaw_observable=c['yaw_observable'],
            conf=round(c['conf'], 3), quality=c['quality']) for c in caps]
        self.json_pub.publish(String(data=json.dumps(
            {'stamp': header.stamp.sec + header.stamp.nanosec * 1e-9,
             'frame_id': header.frame_id, 'caps': js})))

    def draw(self, vis, caps):
        if not caps:
            return vis
        pts = np.array([c['top_center'] for c in caps] + [c['base_center'] for c in caps])
        uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), self.K, self.D)
        uv = uv.reshape(-1, 2)
        n = len(caps)
        for i, c in enumerate(caps):
            tu, bu = uv[i].astype(int), uv[n + i].astype(int)
            cv2.line(vis, tuple(bu), tuple(tu), (183, 74, 83), 2)
            cv2.circle(vis, tuple(tu), 6, (117, 158, 29), -1)
            cv2.circle(vis, tuple(bu), 4, (48, 90, 216), -1)
            x, y, zz = c['top_center']
            cv2.putText(vis, f'{i}: ({x:.3f}, {y:.3f}, {zz:.3f}) m',
                        (tu[0] + 10, tu[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        return vis

    def log_timing(self, yolo_ms, geom_ms, n_caps, n_masks):
        self.processed_frames += 1
        if self.processed_frames <= 10:      # warm-up
            return
        self.timings['yolo'].append(yolo_ms)
        self.timings['geom'].append(geom_ms)
        if self.log_every_n > 0 and self.processed_frames % self.log_every_n == 0:
            y, g = statistics.mean(self.timings['yolo']), statistics.mean(self.timings['geom'])
            self.get_logger().info(
                f'caps {n_caps}/{n_masks} masks | YOLO {y:.1f} ms | 3D {g:.1f} ms | '
                f'~{1000.0 / (y + g):.1f} FPS')

    def destroy_node(self):
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = KinectHexCapLocatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
