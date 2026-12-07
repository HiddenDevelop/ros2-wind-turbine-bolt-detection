"""Four-bolt planar PnP with an ArUco-derived board frame as the reference.
C freezes RGB-D bolt bases; click four identifiable bolts in a repeatable order.
Before moving the camera press V, then C at the new view and select the same IDs.
V preserves fixture geometry. R discards it. Distances and ROS points are metres.
The transform topic carries the locked board-to-camera estimate from bolt PnP.
"""
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, TransformStamped, Vector3
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from ultralytics import YOLO

from bolt_plane_geometry import locate_caps, ray_map_from_camera_info


@dataclass
class Bolt:
    box: tuple
    pixel: np.ndarray
    base: np.ndarray
    normal: np.ndarray


def fit_bolt_plane(bases, normals, max_distance):
    """Build a right-handed local frame B and planar object points in metres."""
    center = bases.mean(axis=0)
    centered = bases - center
    _, spread, axes = np.linalg.svd(centered, full_matrices=False)
    if spread[1] < max(1e-6, 0.05 * spread[0]):
        raise ValueError('bolt bases too close to collinear')
    normal = axes[-1]
    if normal @ normals.mean(axis=0) < 0:
        normal = -normal
    offsets = centered @ normal
    if np.max(np.abs(offsets)) > max_distance:
        raise ValueError('four bases do not share a plane within tolerance')
    # B is an internal PnP frame. Public coordinates use the marker axes.
    x_axis = axes[0]
    T_C_B = np.eye(4)
    T_C_B[:3, :3] = np.column_stack((x_axis, np.cross(normal, x_axis), normal))
    T_C_B[:3, 3] = center
    points_B = centered @ T_C_B[:3, :3]
    points_B[:, 2] = 0.0
    return T_C_B, points_B


def planar_pose(points, pixels, K, D, method, normals, max_px, max_deg):
    """Fit planar poses to pixels and resolve their orientation with depth normals."""
    pixels = np.ascontiguousarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
    ok, rotations, translations, _ = cv.solvePnPGeneric(points, pixels, K, D, flags=method)
    best_key = None
    best_pose = None
    best_rmse = None
    candidates = list(zip(rotations, translations)) if ok else []
    # A homography-initialized candidate covers IPPE degeneracies at exact
    # symmetries. It uses only the same planar correspondences, never marker seeds.
    success, rvec, tvec = cv.solvePnP(points, pixels, K, D, flags=cv.SOLVEPNP_ITERATIVE)
    if success:
        candidates.append((rvec, tvec))
    for rvec, tvec in candidates:
        if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
            continue
        # Level views can put Rodrigues vectors close to a half turn. Refine
        # each IPPE branch against the original pixels before scoring it.
        rvec, tvec = cv.solvePnPRefineLM(points, pixels, K, D, rvec.copy(), tvec.copy())
        R = cv.Rodrigues(rvec)[0]
        t = tvec.ravel()
        camera_points = points @ R.T + t
        if not np.all(np.isfinite(camera_points)) or np.any(camera_points[:, 2] <= 0):
            continue
        if R[:, 2] @ camera_points.mean(axis=0) >= 0:
            continue
        image = cv.projectPoints(points, rvec, tvec, K, D)[0]
        rmse = float(np.sqrt(np.mean(np.sum((image - pixels)**2, axis=2))))
        if not np.isfinite(rmse) or rmse > max_px:
            continue
        normal_error = 0.0
        if len(normals):
            angles = np.degrees(np.arccos(np.clip(np.asarray(normals) @ R[:, 2], -1., 1.)))
            normal_error = float(np.median(angles))
            if not np.isfinite(normal_error) or normal_error > max_deg:
                continue
        key = (normal_error, rmse)
        if best_key is None or key < best_key:
            best_key = key
            best_pose = np.eye(4)
            best_pose[:3, :3], best_pose[:3, 3] = R, t
            best_rmse = rmse
    return best_pose, best_rmse


class YoloDepthLocalization(Node):
    def __init__(self):
        super().__init__('fixed_camera_bolt_pnp')
        self.bridge = CvBridge()
        self.declare_parameter('model_path', 'best.pt')
        self.model = YOLO(str(self.get_parameter('model_path').value))

        self.camera_matrix = None
        self.dist_coeffs = None
        self.info_width = None
        self.info_height = None
        self.window = 'Fixed camera | four-bolt PnP'
        self.reset_reference()
        self.match_radius = float(self.declare_parameter('match_radius_px', 20.0).value)
        self.max_bolt_rmse = float(self.declare_parameter('max_bolt_rmse_px', 3.0).value)
        if not (self.match_radius > 0 and self.max_bolt_rmse > 0):
            raise ValueError('Pixel matching radius and reprojection threshold must be positive')
        self.declare_parameter('rgb_topic', '/k4a/rgb/image_raw')
        self.declare_parameter('depth_topic', '/k4a/depth_to_rgb/image_raw')
        self.declare_parameter('camera_info_topic', '/k4a/rgb/camera_info')
        self.declare_parameter('marker_size_m', 0.1778)
        self.declare_parameter('marker_id', 0)
        self.declare_parameter('normal_length_m', 0.08)
        self.marker_height = float(self.declare_parameter('marker_height_mm', 0.).value) / 1000.
        self.max_normal_deg = float(self.declare_parameter('max_board_normal_error_deg', 15.).value)
        self.max_plane_m = float(self.declare_parameter('max_bolt_plane_error_mm', 3.).value) / 1000.
        self.across_flats = float(self.declare_parameter('across_flats_mm', 65.).value) / 1000.
        self.cap_height = float(self.declare_parameter('cap_height_mm', 25.).value) / 1000.
        self.declare_parameter('max_marker_reprojection_error_px', 3.0)
        self.declare_parameter('refine_marker_corners', True)
        self.declare_parameter('min_depth_m', 0.15)
        self.declare_parameter('max_depth_m', 5.0)

        rgb_topic = self.get_parameter('rgb_topic').value
        depth_topic = self.get_parameter('depth_topic').value
        info_topic = self.get_parameter('camera_info_topic').value
        self.marker_size_m = float(self.get_parameter('marker_size_m').value)
        self.marker_id = int(self.get_parameter('marker_id').value)
        self.normal_length_m = float(self.get_parameter('normal_length_m').value)
        self.max_marker_rmse = float(self.get_parameter('max_marker_reprojection_error_px').value)
        self.refine_corners = bool(self.get_parameter('refine_marker_corners').value)
        self.min_depth_m = float(self.get_parameter('min_depth_m').value)
        self.max_depth_m = float(self.get_parameter('max_depth_m').value)

        if (self.marker_size_m <= 0 or self.normal_length_m <= 0 or
                not (0 < self.max_normal_deg < 90) or self.max_plane_m <= 0 or
                self.across_flats <= 0 or self.cap_height <= 0 or
                self.max_marker_rmse <= 0 or not (0 < self.min_depth_m < self.max_depth_m)):
            raise ValueError('Invalid marker, bolt geometry, or depth limits')

        self.cap_params = dict(min_z_m=self.min_depth_m, max_z_m=self.max_depth_m,
                               erode_px=3, ring_gap_px=6, ring_scale=0.6, max_ring_pts=4000,
                               plane_inlier_m=0.002, min_plane_inlier_frac=0.4,
                               min_h_m=0.002, top_tol_m=0.003)
        self.rays = None
        name = self.declare_parameter('aruco_dictionary', 'DICT_5X5_100').value
        dictionary = cv.aruco.getPredefinedDictionary(getattr(cv.aruco, name))
        parameters = cv.aruco.DetectorParameters()
        self.detector = cv.aruco.ArucoDetector(dictionary, parameters)

        image_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=1,
        )
        self.rgb_sub = Subscriber(self, Image, rgb_topic, qos_profile=image_qos)
        self.depth_sub = Subscriber(self, Image, depth_topic, qos_profile=image_qos)
        self.sync = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub], queue_size=5, slop=0.03,
        )
        self.sync.registerCallback(self.kinect_callback)
        self.camera_info_sub = self.create_subscription(
            CameraInfo, info_topic, self.camera_info_callback, 10,
        )
        self.target_pub = self.create_publisher(
            Point, '/hex_bolt/spatial_coordinate', 10,
        )
        self.normal_pub = self.create_publisher(
            Vector3, '/hex_bolt/normal_aruco', 10,
        )
        self.bolt_pose_pub = self.create_publisher(
            TransformStamped, '/hex_bolt/bolt_pnp_transform', 10,
        )
        cv.namedWindow(self.window, cv.WINDOW_NORMAL)
        cv.setMouseCallback(self.window, self.select_bolt)
        self.get_logger().info('Fixed-camera localization started. C: capture, R: reset.')

    def camera_info_callback(self, msg):
        # Use K and D for RAW (distorted) RGB pixels. For rectified RGB, this
        # function and the image topics need to be changed together.
        if msg.distortion_model not in ('plumb_bob', 'rational_polynomial', ''):
            self.get_logger().warn(
                f'Unsupported distortion model: {msg.distortion_model}; '
                'OpenCV undistortPoints may not be valid for this camera.'
            )
            return
        if msg.k[0] <= 0 or msg.k[4] <= 0:
            return
        if self.camera_matrix is not None and (
                (self.info_width, self.info_height) != (msg.width, msg.height)
                or not np.array_equal(self.camera_matrix.ravel(), msg.k)
                or not np.array_equal(self.dist_coeffs.ravel(), msg.d if len(msg.d) else np.zeros(5))):
            self.reset_reference()
            self.rays = None
        self.camera_matrix = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = (
            np.asarray(msg.d, dtype=np.float64).reshape(-1, 1)
            if len(msg.d) else np.zeros((5, 1), dtype=np.float64)
        )
        self.info_width = int(msg.width)
        self.info_height = int(msg.height)

    def estimate_aruco_pose(self, raw_frame, display_frame, normals):
        """Return camera-to-board matrix (corrected marker reference) and corner reprojection RMSE in pixels."""
        gray = cv.cvtColor(raw_frame, cv.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None or np.count_nonzero(ids == self.marker_id) != 1:
            return None, None

        for i, detected_id in enumerate(ids.flatten()):
            if int(detected_id) != self.marker_id:
                continue

            image_points = corners[i].reshape(4, 2).astype(np.float32)
            if self.refine_corners:
                # Refine the four corner positions to sub-pixel precision.
                refined = image_points.reshape(-1, 1, 2).copy()
                criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER,
                            40, 0.001)
                cv.cornerSubPix(gray, refined, (5, 5), (-1, -1), criteria)
                image_points = refined.reshape(4, 2)

            cv.aruco.drawDetectedMarkers(
                display_frame, [image_points.reshape(1, 4, 2)],
                np.array([[self.marker_id]], dtype=np.int32),
            )
            half = self.marker_size_m / 2.0
            marker_points = np.array([
                [-half, half, 0.0], [half, half, 0.0],
                [half, -half, 0.0], [-half, -half, 0.0],
            ], dtype=np.float64)
            pose, rmse = planar_pose(marker_points, image_points, self.camera_matrix,
                                     self.dist_coeffs, cv.SOLVEPNP_IPPE_SQUARE, normals,
                                     self.max_marker_rmse, self.max_normal_deg)
            if pose is None:
                return None, None
            cv.drawFrameAxes(display_frame, self.camera_matrix, self.dist_coeffs,
                             cv.Rodrigues(pose[:3, :3])[0], pose[:3, 3], self.marker_size_m * 0.75)
            T_A_C = np.linalg.inv(pose)
            # A positive spacer puts board zero behind the printed face.
            T_A_C[2, 3] += self.marker_height
            return T_A_C, rmse
        return None, None

    @staticmethod
    def bolt_layout_has_spread(pixels):
        # Nearly collinear image points poorly constrain the rotation about that line.
        uv = pixels.reshape(4, 2)
        spread = np.linalg.svd(uv - uv.mean(axis=0), compute_uv=False)
        return len(np.unique(uv, axis=0)) == 4 and spread[1] >= max(2.0, 0.05 * spread[0])

    def estimate_bolt_pose(self, matched):
        pixels = np.array([bolt.pixel for bolt in matched])
        if not self.bolt_layout_has_spread(pixels):
            raise ValueError('detected layout too narrow for bolt PnP')
        pose, rmse = planar_pose(self.bolt_object_points, pixels, self.camera_matrix,
                                 self.dist_coeffs, cv.SOLVEPNP_IPPE,
                                 [b.normal for b in matched], self.max_bolt_rmse,
                                 self.max_normal_deg)
        if pose is None:
            raise ValueError('no bolt pose fits the pixels and surface normals')
        # T_C_B @ T_B_A expresses the bolt-only estimate in the board frame.
        return pose @ np.linalg.inv(self.T_A_B), rmse

    def publish_bolt_pose(self, header):
        pose = self.bolt_T_C_A
        msg = TransformStamped()
        msg.header = header  # Parent is the optical frame of the raw RGB image.
        msg.child_frame_id = 'bolt_reference'
        t = msg.transform.translation
        t.x, t.y, t.z = pose[:3, 3].tolist()
        axis_angle, _ = cv.Rodrigues(pose[:3, :3])
        angle = float(np.linalg.norm(axis_angle))
        q = msg.transform.rotation
        if angle > 0.0:
            q.x, q.y, q.z = (axis_angle.ravel() * (np.sin(angle / 2) / angle)).tolist()
        q.w = float(np.cos(angle / 2))
        self.bolt_pose_pub.publish(msg)

    def reset_reference(self):
        self.T_A_B = None
        self.bolt_object_points = None
        self.reference_bases_A = None
        self.reset_view()

    def reset_view(self):
        self.frozen_frame = None
        self.candidates = []
        self.selected = []
        self.reference_pixels = None
        self.capture_T_A_C = None
        self.bolt_T_C_A = None
        self.fixed_T_A_C = None
        self.reference_frame_id = None
        self.status = 'Press C to select four bolt bases'
        self.comparison = ''

    def select_bolt(self, event, x, y, flags, userdata):
        if event != cv.EVENT_LBUTTONDOWN or self.frozen_frame is None:
            return
        hits = []
        for i, bolt in enumerate(self.candidates):
            x1, y1, x2, y2 = bolt.box
            if x1 <= x < x2 and y1 <= y < y2:
                hits.append(i)
        if len(hits) != 1 or hits[0] in self.selected:
            self.status = 'Click inside one unselected green box | R: restart'
            return
        self.selected.append(hits[0])
        if len(self.selected) < 4:
            self.status = f'{len(self.selected)}/4 selected | click another bolt'
            return
        chosen = [self.candidates[i] for i in self.selected]
        pixels = np.array([b.pixel for b in chosen], dtype=np.float64)
        if not self.bolt_layout_has_spread(pixels):
            self.selected.clear()
            self.status = 'Layout too narrow | select four spread-out bolts'
            return
        if self.T_A_B is None:
            try:
                T_C_B, points = fit_bolt_plane(np.array([b.base for b in chosen]),
                                               np.array([b.normal for b in chosen]), self.max_plane_m)
            except ValueError as exc:
                self.selected.clear()
                self.status = f'{exc} | R: recapture'
                return
            # Keep the actual captured base coordinates as the measurement baseline.
            bases = np.array([b.base for b in chosen])
            self.reference_bases_A = bases @ self.capture_T_A_C[:3, :3].T + self.capture_T_A_C[:3, 3]
            self.T_A_B = self.capture_T_A_C @ T_C_B
            self.bolt_object_points = points
        self.reference_pixels = pixels
        self.frozen_frame = None
        self.candidates.clear()
        self.selected.clear()
        self.status = 'Reference captured | waiting for fresh bolt detections'
        self.get_logger().info(self.status)

    def match_detections(self, bolts):
        """Keep physical bolt IDs in click order for this fixed view."""
        current = np.array([b.pixel for b in bolts]).reshape(-1, 2)
        distances = np.linalg.norm(self.reference_pixels[:, None] - current, axis=2)
        allowed = distances <= self.match_radius
        if not np.all(allowed.sum(axis=1) == 1):
            return None
        indices = allowed.argmax(axis=1)
        if len(np.unique(indices)) != 4:
            return None
        return [bolts[i] for i in indices]

    def detect_bolts(self, rgb, depth):
        """Estimate metric base centers and their corresponding RGB pixels."""
        h, w = depth.shape
        result = self.model.predict(rgb, conf=0.3, retina_masks=True, verbose=False)[0]
        if result.boxes is None or not len(result.boxes):
            return []
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        if result.masks is None:
            # Detection-only weights: the depth height filter inside fit_hex_cap
            # separates protruding geometry from the board inside each box.
            masks = np.zeros((len(boxes), h, w), dtype=bool)
            for mask, (x1, y1, x2, y2) in zip(masks, boxes):
                mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = True
        else:
            masks = result.masks.data.cpu().numpy() > 0.5
            if masks.shape != (len(boxes), h, w):
                raise ValueError('YOLO masks must match registered RGB-D dimensions')
        if self.rays is None:
            self.rays = ray_map_from_camera_info(self.camera_matrix, self.dist_coeffs, w, h)
        z = depth.astype(np.float32)
        if np.issubdtype(depth.dtype, np.integer):
            z *= 0.001
        xyz = np.empty((h, w, 3), dtype=np.float32)
        xyz[:, :, :2] = self.rays * z[:, :, None]
        xyz[:, :, 2] = z
        fits = locate_caps(xyz, masks, result.boxes.conf.cpu().numpy(), self.across_flats,
                           self.cap_height, self.cap_params)
        bolts = []
        for cap in fits:
            base = cap['base_center']
            uv = cv.projectPoints(base.reshape(1, 3), np.zeros(3), np.zeros(3),
                                  self.camera_matrix, self.dist_coeffs)[0].ravel()
            bolts.append(Bolt(boxes[cap['mask_index']], uv, base, cap['axis']))
        return bolts

    def show_window(self, display):
        display = display.copy()
        for row, line in enumerate((self.status, self.comparison)):
            location = (10, display.shape[0] - 15 - 26 * row)
            for color, thickness in [((0, 0, 0), 5), ((0, 255, 255), 2)]:
                cv.putText(display, line, location, cv.FONT_HERSHEY_SIMPLEX,
                           0.65, color, thickness, cv.LINE_AA)
        cv.imshow(self.window, display)
        return cv.waitKey(1) & 0xff

    def kinect_callback(self, rgb_msg, depth_msg):
        if self.camera_matrix is None:
            return
        try:
            if self.reference_frame_id is not None and self.reference_frame_id != rgb_msg.header.frame_id:
                self.reset_reference()
            if self.frozen_frame is not None:
                display = self.frozen_frame.copy()
                for number, i in enumerate(self.selected):
                    cv.putText(display, f'B{number}', tuple(np.rint(self.candidates[i].pixel).astype(int)),
                               cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                key = self.show_window(display)
                if key in (ord('v'), ord('V')):
                    self.reset_view()
                elif key in (ord('r'), ord('R')):
                    self.reset_reference()
                return

            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
            if depth.shape != rgb.shape[:2] or depth.shape != (self.info_height, self.info_width):
                self.get_logger().warn('RGB, registered depth, and calibration dimensions must match')
                return

            display = rgb.copy()
            detections = self.detect_bolts(rgb, depth)
            marker_T_A_C, _ = self.estimate_aruco_pose(rgb, display, [b.normal for b in detections])
            matched = None
            if self.reference_pixels is not None:
                matched = self.match_detections(detections)
                if self.fixed_T_A_C is None and matched is not None:
                    try:
                        pose, rmse = self.estimate_bolt_pose(matched)
                    except (ValueError, cv.error) as exc:
                        self.status = f'PnP rejected: {exc} | R: recapture'
                    else:
                        self.bolt_T_C_A = pose
                        self.fixed_T_A_C = np.linalg.inv(pose)
                        self.get_logger().info(
                            f'Locked four-bolt PnP, RMSE {rmse:.2f} px\n'
                            f'T_C_A (marker-defined board to RGB):\n{pose}\n'
                            f'T_A_C (RGB to marker-defined board):\n{self.fixed_T_A_C}')
                elif self.fixed_T_A_C is None:
                    self.status = 'Waiting for four unique YOLO matches | R: recapture'

            transform = self.fixed_T_A_C
            if transform is None:
                transform = marker_T_A_C
            else:
                self.publish_bolt_pose(rgb_msg.header)
                self.status = 'FIXED bolt PnP | V: new view | R: reset'
                if matched is None:
                    self.status += ' | four matches unavailable'
                if marker_T_A_C is not None:
                    # Both camera centers are expressed in the same board frame.
                    center_mm = 1000 * np.linalg.norm(self.fixed_T_A_C[:3, 3] - marker_T_A_C[:3, 3])
                    relative_R = self.fixed_T_A_C[:3, :3].T @ marker_T_A_C[:3, :3]
                    angle_deg = np.degrees(np.linalg.norm(cv.Rodrigues(relative_R)[0]))
                    self.comparison = f'vs ArUco: camera center {center_mm:.1f} mm, rotation {angle_deg:.1f} deg'
                else:
                    self.comparison = 'ArUco reference unavailable'

            for i, bolt in enumerate(detections):
                x1, y1, x2, y2 = bolt.box
                uv = tuple(np.rint(bolt.pixel).astype(int))
                cv.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv.circle(display, uv, 4, (0, 0, 255), -1)
                if transform is None:
                    continue
                point = transform[:3, :3] @ bolt.base + transform[:3, 3]
                normal = transform[:3, :3] @ bolt.normal
                self.target_pub.publish(Point(x=point[0], y=point[1], z=point[2]))
                self.normal_pub.publish(Vector3(x=normal[0], y=normal[1], z=normal[2]))
                end = bolt.base + self.normal_length_m * bolt.normal
                projected, _ = cv.projectPoints(end.reshape(1, 3), np.zeros(3), np.zeros(3),
                                                self.camera_matrix, self.dist_coeffs)
                cv.arrowedLine(display, uv, tuple(np.rint(projected.ravel()).astype(int)),
                               (255, 0, 255), 2)
                label = f'D{i} base A ({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f}) m'
                if self.fixed_T_A_C is not None and marker_T_A_C is not None:
                    marker_point = marker_T_A_C[:3, :3] @ bolt.base + marker_T_A_C[:3, 3]
                    label += f' | vs ArUco {1000*np.linalg.norm(point-marker_point):.1f} mm'
                cv.putText(display, label, (x1, max(15, y1-6)), cv.FONT_HERSHEY_SIMPLEX,
                           0.5, (0, 255, 0), 2)

            if matched is not None:
                offsets = self.reference_pixels - self.reference_pixels.mean(axis=0)
                order = np.argsort(np.arctan2(offsets[:, 1], offsets[:, 0]))
                centers = np.rint([b.pixel for b in matched]).astype(np.int32)
                cv.polylines(display, [centers[order]], True, (0, 255, 255), 2)
                for i, center in enumerate(centers):
                    uv = tuple(center)
                    cv.circle(display, uv, 13, (0, 255, 255), 3)
                    text = f'B{i}'
                    if self.fixed_T_A_C is not None:
                        base_A = self.fixed_T_A_C[:3, :3] @ matched[i].base + self.fixed_T_A_C[:3, 3]
                        drift_mm = 1000 * np.linalg.norm(base_A - self.reference_bases_A[i])
                        text += f' vs capture {drift_mm:.1f} mm'
                    cv.putText(display, text, (uv[0]+14, uv[1]-4),
                               cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            can_capture = self.T_A_B is not None or marker_T_A_C is not None
            if self.reference_pixels is None:
                self.status = ('Waiting for ArUco to register fixture' if not can_capture else
                               f'{len(detections)} fitted bases | C: freeze, select B0-B3 in order')
            key = self.show_window(display)
            if key in (ord('r'), ord('R')):
                self.reset_reference()
            elif key in (ord('v'), ord('V')) and self.T_A_B is not None:
                self.reset_view()
            elif (key in (ord('c'), ord('C')) and self.reference_pixels is None
                  and can_capture and len(detections) >= 4):
                self.frozen_frame = display
                self.candidates = detections
                self.reference_frame_id = rgb_msg.header.frame_id
                self.capture_T_A_C = marker_T_A_C
                self.status = 'Frozen | click B0, B1, B2, B3 in the same physical order | R: reset'
        except Exception as exc:
            self.get_logger().error(f'Processing error: {exc}')


def main(args=None):
    rclpy.init(args=args)
    node = YoloDepthLocalization()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

