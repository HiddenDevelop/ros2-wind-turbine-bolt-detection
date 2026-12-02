"""Fixed camera and rigid bolt fixture. Distances are meters.
C freezes a calibrated RGB-D reference. Click four green bolt boxes, then
wait for four unique current YOLO detections to estimate T_C_A. R clears
the session calibration. Recalibrate after moving either camera or fixture.
The transform topic carries the locked object-to-camera calibration with
the RGB timestamp. Point messages use its inverse after calibration.
"""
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
        self.declare_parameter('depth_patch_radius_px', 5)
        self.declare_parameter('min_valid_depth_pixels', 5)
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
        self.patch_radius = int(self.get_parameter('depth_patch_radius_px').value)
        self.min_valid_pixels = int(self.get_parameter('min_valid_depth_pixels').value)
        self.max_marker_rmse = float(self.get_parameter('max_marker_reprojection_error_px').value)
        self.refine_corners = bool(self.get_parameter('refine_marker_corners').value)
        self.min_depth_m = float(self.get_parameter('min_depth_m').value)
        self.max_depth_m = float(self.get_parameter('max_depth_m').value)

        if (self.marker_size_m <= 0 or self.normal_length_m <= 0 or
                self.patch_radius < 0 or self.min_valid_pixels < 1 or
                self.max_marker_rmse <= 0 or not (0 < self.min_depth_m < self.max_depth_m)):
            raise ValueError('Invalid marker, arrow, depth sampling, or depth limit parameters')

        self.normal_A = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_5X5_100)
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
        self.camera_matrix = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = (
            np.asarray(msg.d, dtype=np.float64).reshape(-1, 1)
            if len(msg.d) else np.zeros((5, 1), dtype=np.float64)
        )
        self.info_width = int(msg.width)
        self.info_height = int(msg.height)

    def estimate_aruco_pose(self, raw_frame, display_frame):
        """Return camera-to-marker matrix and corner reprojection RMSE in pixels."""
        gray = cv.cvtColor(raw_frame, cv.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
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
            success, rvec, tvec = cv.solvePnP(
                marker_points, image_points.astype(np.float64),
                self.camera_matrix, self.dist_coeffs,
                flags=cv.SOLVEPNP_IPPE_SQUARE,
            )
            if not success or float(tvec[2, 0]) <= 0:
                return None, None

            # This measures consistency of the *observed corners* with the
            # fitted pose. Low RMSE does NOT prove true metric accuracy.
            projected, _ = cv.projectPoints(
                marker_points, rvec, tvec,
                self.camera_matrix, self.dist_coeffs,
            )
            residual = projected.reshape(4, 2) - image_points
            rmse_px = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
            if rmse_px > self.max_marker_rmse:
                cv.putText(display_frame, f'Marker RMSE {rmse_px:.2f}px: REJECTED',
                           (15, 35), cv.FONT_HERSHEY_SIMPLEX, 0.65,
                           (0, 0, 255), 2)
                return None, rmse_px

            cv.drawFrameAxes(
                display_frame, self.camera_matrix, self.dist_coeffs,
                rvec, tvec, self.marker_size_m * 0.75,
            )
            R_C_A, _ = cv.Rodrigues(rvec)
            T_C_A = np.eye(4, dtype=np.float64)
            T_C_A[:3, :3] = R_C_A
            T_C_A[:3, 3] = tvec.reshape(3)
            return np.linalg.inv(T_C_A), rmse_px
        return None, None

    def get_depth_at_target(self, depth_image, u, v, bbox):
        """Median depth in a center patch contained within the YOLO box."""
        x1, y1, x2, y2 = bbox
        h, w = depth_image.shape[:2]
        r = self.patch_radius
        left = max(x1, 0, u - r)
        right = min(x2, w, u + r + 1)
        top = max(y1, 0, v - r)
        bottom = min(y2, h, v + r + 1)
        if left >= right or top >= bottom:
            return None, 0, None
        patch = depth_image[top:bottom, left:right]
        depths = patch.astype(np.float64)
        if np.issubdtype(patch.dtype, np.integer):
            depths *= 0.001  # Azure Kinect 16UC1 depth: millimeters to meters
        valid = depths[(depths >= self.min_depth_m) &
                       (depths <= self.max_depth_m) & np.isfinite(depths)]
        if valid.size < self.min_valid_pixels:
            return None, int(valid.size), None
        # IQR helps identify a patch crossing a depth boundary.
        iqr = float(np.percentile(valid, 75) - np.percentile(valid, 25))
        return float(np.median(valid)), int(valid.size), iqr

    @staticmethod
    def bolt_layout_has_spread(pixels):
        # Nearly collinear image points poorly constrain the rotation about that line.
        uv = pixels.reshape(4, 2)
        spread = np.linalg.svd(uv - uv.mean(axis=0), compute_uv=False)
        return len(np.unique(uv, axis=0)) == 4 and spread[1] >= max(2.0, 0.05 * spread[0])

    def estimate_bolt_pose(self, pixels):
        """Fit fixed ArUco-frame XYZ to current distorted pixels. Return T_C_A and RMSE."""
        if not self.bolt_layout_has_spread(pixels):
            raise ValueError('detected layout too narrow for bolt PnP')
        r_guess, _ = cv.Rodrigues(self.seed_T_C_A[:3, :3])
        t_guess = self.seed_T_C_A[:3, 3:].copy()
        ok, rvec, tvec = cv.solvePnP(
            self.bolt_object_points, pixels, self.camera_matrix, self.dist_coeffs,
            r_guess, t_guess, useExtrinsicGuess=True, flags=cv.SOLVEPNP_ITERATIVE,
        )
        if not ok or not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
            raise ValueError('bolt PnP failed')
        rotation, _ = cv.Rodrigues(rvec)
        depths = self.bolt_object_points @ rotation[2] + tvec[2, 0]
        if np.any(depths <= 0):
            raise ValueError('bolt PnP placed a point behind the camera')
        projected, _ = cv.projectPoints(
            self.bolt_object_points, rvec, tvec, self.camera_matrix, self.dist_coeffs,
        )
        residual = (projected - pixels).reshape(4, 2)
        rmse = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
        if not np.isfinite(rmse) or rmse > self.max_bolt_rmse:
            raise ValueError(f'bolt PnP RMSE {rmse:.2f} px')
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = tvec.ravel()
        return pose, rmse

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
        self.frozen_frame = None
        self.candidates = []
        self.selected = []
        self.reference_pixels = None
        self.bolt_object_points = None
        self.seed_T_C_A = None
        self.bolt_T_C_A = None
        self.fixed_T_A_C = None
        self.reference_frame_id = None
        self.status = 'Show marker and four bolts, then press C'

    def select_bolt(self, event, x, y, flags, userdata):
        if event != cv.EVENT_LBUTTONDOWN or self.frozen_frame is None:
            return
        hits = []
        for i, (box, uv, xyz) in enumerate(self.candidates):
            x1, y1, x2, y2 = box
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
        pixels = np.array([uv for box, uv, xyz in chosen], dtype=np.float64)
        if not self.bolt_layout_has_spread(pixels):
            self.selected.clear()
            self.status = 'Layout too narrow | select four spread-out bolts'
            return
        self.reference_pixels = pixels
        self.bolt_object_points = np.array([xyz for box, uv, xyz in chosen])
        self.frozen_frame = None
        self.candidates.clear()
        self.selected.clear()
        self.status = 'Reference captured | waiting for fresh bolt detections'
        self.get_logger().info(self.status)

    def match_detections(self, pixels):
        """Return four current pixels in reference order, or None on ambiguity."""
        current = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        distances = np.linalg.norm(self.reference_pixels[:, None] - current, axis=2)
        allowed = distances <= self.match_radius
        if not np.all(allowed.sum(axis=1) == 1):
            return None
        indices = allowed.argmax(axis=1)
        if len(np.unique(indices)) != 4:
            return None
        return current[indices]

    def detect_bolts(self, rgb, depth):
        h, w = depth.shape
        detections = []
        result = self.model.predict(rgb, conf=0.6, verbose=False)[0]
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bounds = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            x1, y1, x2, y2 = bounds
            if x1 >= x2 or y1 >= y2:
                continue
            uv = ((x1 + x2) // 2, (y1 + y2) // 2)
            z, _, _ = self.get_depth_at_target(depth, *uv, bounds)
            xyz = None
            if z is not None:
                ray = cv.undistortPoints(np.array([[uv]], dtype=np.float64),
                                         self.camera_matrix, self.dist_coeffs)
                xyz = np.r_[ray.ravel(), 1.0] * z
            detections.append((bounds, uv, xyz))
        return detections

    def show_window(self, display):
        display = display.copy()
        location = (10, display.shape[0] - 15)
        for color, thickness in [((0, 0, 0), 5), ((0, 255, 255), 2)]:
            cv.putText(display, self.status, location, cv.FONT_HERSHEY_SIMPLEX,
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
                    cv.putText(display, f'B{number}', self.candidates[i][1],
                               cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                if self.show_window(display) in (ord('r'), ord('R')):
                    self.reset_reference()
                return

            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
            if depth.shape != rgb.shape[:2] or depth.shape != (self.info_height, self.info_width):
                self.get_logger().warn('RGB, registered depth, and calibration dimensions must match')
                return

            display = rgb.copy()
            marker_T_A_C, _ = self.estimate_aruco_pose(rgb, display)
            detections = self.detect_bolts(rgb, depth)
            matched = None
            if self.reference_pixels is not None:
                matched = self.match_detections([uv for _, uv, _ in detections])
                if self.fixed_T_A_C is None and matched is not None:
                    try:
                        pose, rmse = self.estimate_bolt_pose(matched.reshape(4, 1, 2))
                    except (ValueError, cv.error) as exc:
                        self.status = f'PnP rejected: {exc} | R: recapture'
                    else:
                        self.bolt_T_C_A = pose
                        self.fixed_T_A_C = np.linalg.inv(pose)
                        self.get_logger().info(
                            f'Locked four-bolt PnP, RMSE {rmse:.2f} px\n'
                            f'T_C_A (ArUco to RGB):\n{pose}\n'
                            f'T_A_C (RGB to ArUco):\n{self.fixed_T_A_C}')
                elif self.fixed_T_A_C is None:
                    self.status = 'Waiting for four unique YOLO matches | R: recapture'

            transform = self.fixed_T_A_C
            if transform is None:
                transform = marker_T_A_C
            else:
                self.publish_bolt_pose(rgb_msg.header)
                self.status = 'FIXED four-bolt pose | R: recalibrate'
                if matched is None:
                    self.status += ' | four matches unavailable'
                if marker_T_A_C is not None:
                    delta = marker_T_A_C @ self.bolt_T_C_A
                    angle, _ = cv.Rodrigues(delta[:3, :3])
                    self.status += (f' | vs marker {1000*np.linalg.norm(delta[:3, 3]):.1f} mm, '
                                    f'{np.degrees(np.linalg.norm(angle)):.1f} deg')

            candidates = []
            for i, (box, uv, xyz) in enumerate(detections):
                x1, y1, x2, y2 = box
                color = (0, 255, 0) if xyz is not None else (128, 128, 128)
                cv.rectangle(display, (x1, y1), (x2, y2), color, 2)
                cv.circle(display, uv, 4, (0, 0, 255), -1)
                if xyz is None or transform is None:
                    continue
                point = transform[:3, :3] @ xyz + transform[:3, 3]
                x, y, z = point.tolist()
                candidates.append((box, uv, point))
                self.target_pub.publish(Point(x=x, y=y, z=z))
                self.normal_pub.publish(Vector3(x=0.0, y=0.0, z=1.0))
                end = xyz + self.normal_length_m * (transform[:3, :3].T @ self.normal_A)
                projected, _ = cv.projectPoints(end.reshape(1, 3), np.zeros(3), np.zeros(3),
                                                self.camera_matrix, self.dist_coeffs)
                cv.arrowedLine(display, uv, tuple(np.rint(projected.ravel()).astype(int)),
                               (255, 0, 255), 2)
                cv.putText(display, f'D{i} A ({x:.3f}, {y:.3f}, {z:.3f}) m',
                           (x1, max(15, y1-6)), cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            if matched is not None:
                offsets = self.reference_pixels - self.reference_pixels.mean(axis=0)
                order = np.argsort(np.arctan2(offsets[:, 1], offsets[:, 0]))
                centers = np.rint(matched).astype(np.int32)
                cv.polylines(display, [centers[order]], True, (0, 255, 255), 2)
                for i, center in enumerate(centers):
                    uv = tuple(center)
                    cv.circle(display, uv, 13, (0, 255, 255), 3)
                    cv.putText(display, f'B{i}', (uv[0]+14, uv[1]-4),
                               cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if self.reference_pixels is None:
                self.status = ('Waiting for ArUco marker' if marker_T_A_C is None else
                               f'{len(candidates)} depth-valid boxes | need 4 real bolts | C: freeze')
            key = self.show_window(display)
            if key in (ord('r'), ord('R')):
                self.reset_reference()
            elif (key in (ord('c'), ord('C')) and self.reference_pixels is None
                  and marker_T_A_C is not None and len(candidates) >= 4):
                self.frozen_frame = display
                self.candidates = candidates
                self.reference_frame_id = rgb_msg.header.frame_id
                self.seed_T_C_A = np.linalg.inv(marker_T_A_C)
                self.status = 'Frozen reference | click four real bolts | R: restart'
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

