"""
RealSense D435 Camera Manager
Handles camera initialization, configuration, and frame capture
"""

import pyrealsense2 as rs
import numpy as np
from typing import Tuple, Optional
import cv2


class CameraManager:
    """Manages Intel RealSense D435 camera"""

    def __init__(self,
                 width: int = 1280,
                 height: int = 720,
                 fps: int = 30,
                 enable_depth: bool = True,
                 enable_rgb: bool = True):
        """
        Initialize camera manager

        Args:
            width: Frame width
            height: Frame height
            fps: Frames per second
            enable_depth: Enable depth stream
            enable_rgb: Enable RGB stream
        """
        self.width = width
        self.height = height
        self.fps = fps
        self.enable_depth = enable_depth
        self.enable_rgb = enable_rgb

        # RealSense pipeline
        self.pipeline = None
        self.config = None
        self.align = None
        self.depth_scale = None

        # Filters for depth processing
        self.spatial_filter = rs.spatial_filter()
        self.temporal_filter = rs.temporal_filter()
        self.hole_filling_filter = rs.hole_filling_filter()

        self.is_running = False

    def start(self) -> bool:
        """
        Start the camera pipeline

        Returns:
            True if successful, False otherwise
        """
        try:
            # Create pipeline and config
            self.pipeline = rs.pipeline()
            self.config = rs.config()

            # Enable streams
            if self.enable_rgb:
                self.config.enable_stream(
                    rs.stream.color,
                    self.width,
                    self.height,
                    rs.format.bgr8,
                    self.fps
                )

            if self.enable_depth:
                self.config.enable_stream(
                    rs.stream.depth,
                    self.width,
                    self.height,
                    rs.format.z16,
                    self.fps
                )

            # Start pipeline
            profile = self.pipeline.start(self.config)

            # Get depth scale
            if self.enable_depth:
                depth_sensor = profile.get_device().first_depth_sensor()
                self.depth_scale = depth_sensor.get_depth_scale()
                print(f"Depth scale: {self.depth_scale}")

                # Create alignment object (align depth to color)
                if self.enable_rgb:
                    self.align = rs.align(rs.stream.color)

            # Configure filters
            self.spatial_filter.set_option(rs.option.filter_magnitude, 2)
            self.spatial_filter.set_option(rs.option.filter_smooth_alpha, 0.5)
            self.spatial_filter.set_option(rs.option.filter_smooth_delta, 20)

            self.temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.4)
            self.temporal_filter.set_option(rs.option.filter_smooth_delta, 20)

            self.is_running = True
            print(f"Camera started: {self.width}x{self.height} @ {self.fps}fps")
            return True

        except Exception as e:
            print(f"Error starting camera: {e}")
            return False

    def get_frames(self,
                   apply_filters: bool = True,
                   align_depth: bool = True) -> Tuple[Optional[np.ndarray],
                                                      Optional[np.ndarray]]:
        """
        Get RGB and depth frames

        Args:
            apply_filters: Apply depth filters
            align_depth: Align depth to RGB frame

        Returns:
            Tuple of (rgb_frame, depth_frame) or (None, None) if error
        """
        if not self.is_running:
            return None, None

        try:
            # Wait for frames
            frames = self.pipeline.wait_for_frames(timeout_ms=5000)

            # Align depth to color if requested
            if align_depth and self.align is not None:
                frames = self.align.process(frames)

            # Get RGB frame
            rgb_frame = None
            if self.enable_rgb:
                color_frame = frames.get_color_frame()
                if color_frame:
                    rgb_frame = np.asanyarray(color_frame.get_data())

            # Get depth frame
            depth_frame = None
            if self.enable_depth:
                depth_frame_rs = frames.get_depth_frame()

                if depth_frame_rs:
                    # Apply filters if requested
                    if apply_filters:
                        depth_frame_rs = self.spatial_filter.process(depth_frame_rs)
                        depth_frame_rs = self.temporal_filter.process(depth_frame_rs)
                        depth_frame_rs = self.hole_filling_filter.process(depth_frame_rs)

                    # Convert to numpy array (in meters)
                    depth_frame = np.asanyarray(depth_frame_rs.get_data())
                    depth_frame = depth_frame * self.depth_scale

            return rgb_frame, depth_frame

        except Exception as e:
            print(f"Error getting frames: {e}")
            return None, None

    def stop(self):
        """Stop the camera pipeline"""
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
                self.is_running = False
                print("Camera stopped")
            except Exception as e:
                print(f"Error stopping camera: {e}")

    def get_intrinsics(self) -> Optional[dict]:
        """
        Get camera intrinsics

        Returns:
            Dictionary with camera parameters or None
        """
        if not self.is_running:
            return None

        try:
            profile = self.pipeline.get_active_profile()
            color_stream = profile.get_stream(rs.stream.color)
            intrinsics = color_stream.as_video_stream_profile().get_intrinsics()

            return {
                'width': intrinsics.width,
                'height': intrinsics.height,
                'fx': intrinsics.fx,
                'fy': intrinsics.fy,
                'ppx': intrinsics.ppx,
                'ppy': intrinsics.ppy,
                'coeffs': intrinsics.coeffs
            }
        except Exception as e:
            print(f"Error getting intrinsics: {e}")
            return None

    def __enter__(self):
        """Context manager entry"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop()


def test_camera():
    """Test camera functionality"""
    print("Testing RealSense D435 camera...")

    # Create camera manager
    camera = CameraManager(width=640, height=480, fps=30)

    if not camera.start():
        print("Failed to start camera!")
        return

    print("Camera started successfully!")
    print(f"Intrinsics: {camera.get_intrinsics()}")

    print("\nPress ESC to exit...")

    try:
        while True:
            # Get frames
            rgb_frame, depth_frame = camera.get_frames()

            if rgb_frame is None:
                print("Failed to get frames")
                break

            # Display RGB
            cv2.imshow('RGB', rgb_frame)

            # Display depth if available
            if depth_frame is not None:
                # Normalize for visualization
                depth_normalized = np.clip(depth_frame, 0, 3.0)
                depth_normalized = (depth_normalized / 3.0 * 255).astype(np.uint8)
                depth_colormap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
                cv2.imshow('Depth', depth_colormap)

            # Check for exit
            key = cv2.waitKey(1)
            if key == 27:  # ESC
                break

    finally:
        camera.stop()
        cv2.destroyAllWindows()

    print("Test complete!")


if __name__ == "__main__":
    test_camera()
