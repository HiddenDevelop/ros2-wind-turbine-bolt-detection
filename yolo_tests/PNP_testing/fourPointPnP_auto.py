"""Automatic, per-frame four-bolt PnP in the marker-defined object frame.
Start with the marker and exactly four fitted bolt bases visible on the rigid fixture.
The first usable frame registers the fixture. Subsequent frames estimate its pose.
ROS parameter report_interval_s controls how often fresh estimates are printed.
"""
import time

import cv2 as cv
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Point, TransformStamped, Vector3
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from ultralytics import YOLO

from fourPointPnP_fixed import YoloDepthLocalization as FixedNode, fit_bolt_plane


def unique_matches(reference, observed, radius):
    """Return one unambiguous detection index per reference ID, or None."""
    distances = np.linalg.norm(reference[:, None] - observed, axis=2)
    allowed = distances <= radius
    if not np.all(allowed.sum(axis=1) == 1):
        return None
    indices = np.argmax(allowed, axis=1)
    return indices if len(set(indices)) == len(reference) else None


class AutomaticFourPointPnP(FixedNode):
    def __init__(self):
        # Initialize the ROS node directly. The fixed-view constructor installs a mouse UI.
        Node.__init__(self, 'automatic_four_point_pnp')
        self.bridge = CvBridge()
        self.declare_parameter('model_path', 'best.pt')
        self.model = YOLO(str(self.get_parameter('model_path').value))

        self.camera_matrix = None
        self.dist_coeffs = None
        self.info_width = None
        self.info_height = None
        self.window = 'Automatic four-bolt PnP'
        self.display_enabled = bool(self.declare_parameter('show_window', True).value)
        self.report_interval = float(self.declare_parameter('report_interval_s', 3.0).value)
        self.match_m = float(self.declare_parameter('match_radius_m', 0.025).value)
        self.track_gap = float(self.declare_parameter('max_tracking_gap_s', 0.5).value)
        settings = np.array([self.report_interval, self.match_m, self.track_gap])
        if not np.all(np.isfinite(settings) & (settings > 0)):
            raise ValueError('Reporting interval and matching limits must be positive and finite')
        self.last_report = float('-inf')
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
        if self.display_enabled:
            cv.namedWindow(self.window, cv.WINDOW_NORMAL)
        self.get_logger().info('Automatic registration: show the marker and four bolt bases.')

    def reset_reference(self):
        self.T_A_B = None
        self.reference_bases_A = None
        self.bolt_object_points = None
        self.reference_frame_id = None
        self.last_pixels = None
        self.last_stamp = None
        self.bolt_T_C_A = None

    def register_fixture(self, bolts, marker, frame_id):
        if marker is None or len(bolts) != 4:
            raise ValueError('registration needs a valid marker and exactly four fitted bolt bases')
        # IDs are assigned once. Detector order can change freely after this frame.
        bases = np.array([b.base for b in bolts])
        pixels = np.array([b.pixel for b in bolts])
        if not self.bolt_layout_has_spread(pixels):
            raise ValueError('initial bolt layout is too narrow')
        T_C_B, points = fit_bolt_plane(bases, np.array([b.normal for b in bolts]), self.max_plane_m)
        reference = bases @ marker[:3, :3].T + marker[:3, 3]
        # Keep the four identity gates disjoint even for closely spaced bolts.
        gaps = np.linalg.norm(reference[:, None] - reference, axis=2)
        np.fill_diagonal(gaps, np.inf)
        self.identity_radius = min(self.match_m, 0.49 * gaps.min())
        self.reference_bases_A = reference
        self.T_A_B = marker @ T_C_B
        self.bolt_object_points = points
        self.reference_frame_id = frame_id

    def match_frame(self, bolts, marker, stamp):
        if len(bolts) < 4:
            raise ValueError('fewer than four fitted bases')
        if marker is not None:
            # Use marker coordinates for identity only; bolt PnP still fits its own pose.
            observed = np.array([b.base for b in bolts]) @ marker[:3, :3].T + marker[:3, 3]
            ids = unique_matches(self.reference_bases_A, observed, self.identity_radius)
        elif (self.last_pixels is not None and self.last_stamp is not None
              and 0 < stamp - self.last_stamp <= self.track_gap):
            ids = unique_matches(self.last_pixels, np.array([b.pixel for b in bolts]), self.match_radius)
        else:
            raise ValueError('show the marker to reacquire bolt IDs')
        if ids is None:
            raise ValueError('missing or ambiguous bolt correspondence')
        return [bolts[i] for i in ids]

    def finish_frame(self, display, status, header, matrices=None, metrics=''):
        # This callback logs only current-frame data. A rejected fit cannot replay an old pose.
        now = time.monotonic()
        if now - self.last_report >= self.report_interval:
            stamp = header.stamp
            lines = [f'{header.frame_id} at {stamp.sec}.{stamp.nanosec:09d} | {status}']
            if matrices is not None:
                for label, matrix in zip(('camera -> object (T_O_C)', 'object -> camera (T_C_O)'), matrices):
                    lines.append(label + ' [translation m]\n' + np.array2string(matrix, precision=6, suppress_small=True))
                lines.append(metrics)
            self.get_logger().info('\n'.join(lines))
            self.last_report = now
        if display is not None and self.display_enabled:
            cv.putText(display, status, (10, 28), cv.FONT_HERSHEY_SIMPLEX, .6, (0, 200, 255), 2)
            cv.imshow(self.window, display)
            cv.waitKey(1)

    def kinect_callback(self, rgb_msg, depth_msg):
        header = rgb_msg.header
        display = None
        self.bolt_T_C_A = None
        try:
            if self.camera_matrix is None:
                raise ValueError('waiting for camera intrinsics')
            if self.reference_frame_id is not None and self.reference_frame_id != header.frame_id:
                self.reset_reference()
            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
            display = rgb.copy()
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
            if depth.shape != rgb.shape[:2] or depth.shape != (self.info_height, self.info_width):
                raise ValueError('RGB, registered depth, and calibration dimensions must match')
            bolts = self.detect_bolts(rgb, depth)
            marker, marker_rmse = self.estimate_aruco_pose(rgb, display, [b.normal for b in bolts])
            stamp = header.stamp.sec + header.stamp.nanosec * 1e-9
            if self.T_A_B is None:
                self.register_fixture(bolts, marker, header.frame_id)
                self.last_pixels = np.array([b.pixel for b in bolts])
                self.last_stamp = stamp
                self.get_logger().info('Registered fixture in the marker-defined object frame.')
                self.finish_frame(display, 'Registered four bases; waiting for a fresh pose frame', header)
                self.last_report = float('-inf')
                return
            matched = self.match_frame(bolts, marker, stamp)
            pose, bolt_rmse = self.estimate_bolt_pose(matched)
            inverse = np.linalg.inv(pose)
            self.bolt_T_C_A = pose
            self.publish_bolt_pose(header)
            self.last_pixels = np.array([b.pixel for b in matched])
            self.last_stamp = stamp

            for i, b in enumerate(matched):
                uv = tuple(np.rint(b.pixel).astype(int))
                cv.putText(display, f'B{i}', uv, cv.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0), 2)
            for b in bolts:
                point = inverse[:3, :3] @ b.base + inverse[:3, 3]
                normal = inverse[:3, :3] @ b.normal
                self.target_pub.publish(Point(x=float(point[0]), y=float(point[1]), z=float(point[2])))
                self.normal_pub.publish(Vector3(x=float(normal[0]), y=float(normal[1]), z=float(normal[2])))
            metrics = f'Bolt reprojection RMSE {bolt_rmse:.3f} px'
            if marker is None:
                metrics += ' | marker unavailable (IDs from adjacent-frame tracking)'
            else:
                center_mm = 1000 * np.linalg.norm(inverse[:3, 3] - marker[:3, 3])
                relative_R = inverse[:3, :3].T @ marker[:3, :3]
                angle_deg = np.degrees(np.linalg.norm(cv.Rodrigues(relative_R)[0]))
                metrics += (f' | marker reprojection RMSE {marker_rmse:.3f} px'
                            f' | vs marker: camera center {center_mm:.2f} mm, rotation {angle_deg:.3f} deg')
            self.finish_frame(display, 'Four-bolt PnP', header, (inverse, pose), metrics)
        except (ValueError, RuntimeError, CvBridgeError, cv.error, np.linalg.LinAlgError) as exc:
            self.last_pixels = self.last_stamp = None
            self.finish_frame(display, f'Pose unavailable: {exc}', header)


def main(args=None):
    rclpy.init(args=args)
    node = AutomaticFourPointPnP()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.display_enabled:
            cv.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

