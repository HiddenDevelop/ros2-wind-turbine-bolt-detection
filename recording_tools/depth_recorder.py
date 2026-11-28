#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import cv2
import numpy as np
import time
import argparse


class KinectDepthVideoRecorder(Node):
    def __init__(
        self,
        duration=10.0,
        min_depth=500,
        max_depth=4000,
        fps=30.0
    ):
        super().__init__('kinect_depth_video_recorder')

        self.subscription = self.create_subscription(
            Image,
            '/k4a/depth/image_raw',
            self.image_callback,
            qos_profile_sensor_data
        )

        self.br = CvBridge()

        self.duration = duration
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.fps = fps

        self.start_time = None
        self.video_writer = None
        self.recording_finished = False
        self.frame_count = 0

        self.filename = 'ur10e_kinect_depth_video.mp4'

        self.timer = self.create_timer(
            0.1,
            self.check_duration
        )

        self.get_logger().info(
            f'Waiting for Kinect depth frames to record '
            f'{duration} seconds...'
        )

    def image_callback(self, msg):
        if self.recording_finished:
            return

        try:
            # Convert ROS image to OpenCV depth image
            depth_frame = self.br.imgmsg_to_cv2(
                msg,
                desired_encoding='passthrough'
            )

            # Convert depth measurements to millimeters
            if msg.encoding == '32FC1':
                depth_mm = depth_frame.astype(np.float32) * 1000.0

            elif msg.encoding in ('16UC1', 'mono16'):
                depth_mm = depth_frame.astype(np.float32)

            else:
                raise ValueError(
                    f'Unsupported encoding: {msg.encoding}'
                )

            # Identify valid depth measurements
            valid_mask = (
                np.isfinite(depth_mm) &
                (depth_mm > 0)
            )

            depth_mm[~valid_mask] = self.min_depth

            # Restrict depth to the selected range
            depth_clipped = np.clip(
                depth_mm,
                self.min_depth,
                self.max_depth
            )

            # Convert depth measurements to 8-bit values
            depth_normalized = (
                (depth_clipped - self.min_depth) /
                (self.max_depth - self.min_depth) *
                255.0
            ).astype(np.uint8)

            # Apply color map
            depth_colored = cv2.applyColorMap(
                depth_normalized,
                cv2.COLORMAP_JET
            )

            # Display invalid depth measurements as black
            depth_colored[~valid_mask] = (0, 0, 0)

            # Initialize video writer on first frame
            if self.video_writer is None:
                height, width = depth_colored.shape[:2]

                fourcc = cv2.VideoWriter_fourcc(*'mp4v')

                self.video_writer = cv2.VideoWriter(
                    self.filename,
                    fourcc,
                    self.fps,
                    (width, height)
                )

                if not self.video_writer.isOpened():
                    raise RuntimeError(
                        'Failed to open depth video writer'
                    )

                self.start_time = time.monotonic()

                self.get_logger().info(
                    'Depth recording started!'
                )

                self.get_logger().info(
                    f'Resolution: {width} x {height}'
                )

                self.get_logger().info(
                    f'Depth range: {self.min_depth} - '
                    f'{self.max_depth} mm'
                )

            # Check recording duration
            elapsed_time = time.monotonic() - self.start_time

            if elapsed_time >= self.duration:
                self.stop_recording()
                return

            # Save colorized depth frame
            self.video_writer.write(depth_colored)

            self.frame_count += 1

        except Exception as e:
            self.get_logger().error(
                f'Failed to record depth video: {e}'
            )

            self.cleanup()
            self.recording_finished = True

    def check_duration(self):
        if self.start_time is None or self.recording_finished:
            return

        elapsed_time = time.monotonic() - self.start_time

        if elapsed_time >= self.duration:
            self.stop_recording()

    def stop_recording(self):
        if self.recording_finished:
            return

        elapsed_time = time.monotonic() - self.start_time

        self.cleanup()
        self.recording_finished = True

        self.get_logger().info(
            f'Successfully saved depth video to {self.filename}'
        )

        self.get_logger().info(
            f'Recorded frames: {self.frame_count}'
        )

        self.get_logger().info(
            f'Recording duration: {elapsed_time:.2f} seconds'
        )

        if elapsed_time > 0:
            actual_fps = self.frame_count / elapsed_time

            self.get_logger().info(
                f'Average captured FPS: {actual_fps:.2f}'
            )

    def cleanup(self):
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None


def main(args=None):
    parser = argparse.ArgumentParser(
        description='Record Kinect depth video.'
    )

    parser.add_argument(
        'duration',
        type=float,
        nargs='?',
        default=10.0,
        help='Recording duration in seconds (default: 10)'
    )

    parser.add_argument(
        '--min-depth',
        type=float,
        default=500,
        help='Minimum depth in millimeters (default: 500)'
    )

    parser.add_argument(
        '--max-depth',
        type=float,
        default=4000,
        help='Maximum depth in millimeters (default: 4000)'
    )

    parser.add_argument(
        '--fps',
        type=float,
        default=30.0,
        help='Output video FPS (default: 30)'
    )

    parsed_args, ros_args = parser.parse_known_args(args)

    if parsed_args.duration <= 0:
        parser.error('Duration must be greater than zero.')

    if parsed_args.fps <= 0:
        parser.error('FPS must be greater than zero.')

    if parsed_args.min_depth < 0:
        parser.error('Minimum depth cannot be negative.')

    if parsed_args.max_depth <= parsed_args.min_depth:
        parser.error(
            'Maximum depth must be greater than minimum depth.'
        )

    rclpy.init(args=ros_args)

    node = KinectDepthVideoRecorder(
        duration=parsed_args.duration,
        min_depth=parsed_args.min_depth,
        max_depth=parsed_args.max_depth,
        fps=parsed_args.fps
    )

    try:
        while rclpy.ok() and not node.recording_finished:
            rclpy.spin_once(node, timeout_sec=0.1)

    except KeyboardInterrupt:
        node.get_logger().info('Recording interrupted.')

    finally:
        node.cleanup()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
