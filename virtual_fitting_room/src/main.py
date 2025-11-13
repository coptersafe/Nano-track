#!/usr/bin/env python3
"""
Virtual Fitting Room - Main Application
Uses RealSense D435 camera for AR clothing try-on
"""

import cv2
import numpy as np
import argparse
import os
import sys
from typing import Optional, List
import yaml

# Import our modules
from camera_manager import CameraManager
from pose_detector import PoseDetector
from body_segmentation import BodySegmentation, SegmentationModel, DepthAwareSegmentation
from depth_processor import DepthProcessor
from clothing_overlay import ClothingOverlay, ClothingItem
from utils import (
    FPSCounter,
    PerformanceTimer,
    draw_text_with_background,
    load_clothing_images,
    normalize_depth,
    create_depth_colormap
)


class VirtualFittingRoom:
    """Main application class"""

    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize virtual fitting room"""
        # Load configuration
        self.config = self._load_config(config_path)

        # Initialize components
        print("Initializing camera...")
        self.camera = CameraManager(
            width=self.config['camera']['width'],
            height=self.config['camera']['height'],
            fps=self.config['camera']['fps'],
            enable_depth=self.config['camera']['enable_depth'],
            enable_rgb=self.config['camera']['enable_rgb']
        )

        print("Initializing pose detector...")
        self.pose_detector = PoseDetector(
            model_complexity=self.config['pose']['model_complexity'],
            min_detection_confidence=self.config['pose']['min_detection_confidence'],
            min_tracking_confidence=self.config['pose']['min_tracking_confidence']
        )

        print("Initializing body segmentation...")
        self.body_segmentation = BodySegmentation(
            model=SegmentationModel.SELFIE,
            threshold=self.config['segmentation']['threshold']
        )

        print("Initializing depth processor...")
        self.depth_processor = DepthProcessor(
            occlusion_threshold=self.config['depth']['occlusion_threshold'],
            hand_depth_offset=self.config['depth']['hand_depth_offset']
        )

        print("Initializing clothing overlay...")
        self.clothing_overlay = ClothingOverlay(
            auto_scale=self.config['clothing']['auto_scale'],
            shoulder_width_reference=self.config['clothing']['shoulder_width_reference'],
            alpha_blending=self.config['clothing']['alpha_blending']
        )

        # Load clothing items
        self.clothing_items: List[ClothingItem] = []
        self.current_clothing_idx = 0

        # UI state
        self.show_pose = self.config['rendering']['show_pose_landmarks']
        self.show_depth = self.config['rendering']['show_depth_map']
        self.show_fps = self.config['rendering']['show_fps']
        self.show_instructions = self.config['rendering']['show_instructions']
        self.mirror_mode = self.config['ui']['mirror_mode']
        self.paused = False

        # Performance tracking
        self.fps_counter = FPSCounter()
        self.verbose = self.config['debug']['verbose']

    def _load_config(self, config_path: str) -> dict:
        """Load configuration file"""
        if not os.path.exists(config_path):
            print(f"Warning: Config file not found: {config_path}")
            print("Using default configuration")
            return self._default_config()

        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    def _default_config(self) -> dict:
        """Return default configuration"""
        return {
            'camera': {
                'width': 1280,
                'height': 720,
                'fps': 30,
                'enable_depth': True,
                'enable_rgb': True
            },
            'pose': {
                'model_complexity': 1,
                'min_detection_confidence': 0.5,
                'min_tracking_confidence': 0.5
            },
            'segmentation': {
                'threshold': 0.5
            },
            'depth': {
                'occlusion_threshold': 0.05,
                'hand_depth_offset': 0.1
            },
            'clothing': {
                'auto_scale': True,
                'shoulder_width_reference': 0.4,
                'alpha_blending': 0.85
            },
            'rendering': {
                'show_pose_landmarks': False,
                'show_depth_map': False,
                'show_fps': True,
                'show_instructions': True
            },
            'ui': {
                'mirror_mode': True
            },
            'debug': {
                'verbose': False
            }
        }

    def load_clothing_directory(self, clothing_dir: str):
        """Load all clothing items from directory"""
        if not os.path.exists(clothing_dir):
            print(f"Warning: Clothing directory not found: {clothing_dir}")
            return

        print(f"Loading clothing from: {clothing_dir}")

        for item_name in os.listdir(clothing_dir):
            item_path = os.path.join(clothing_dir, item_name)

            if os.path.isdir(item_path):
                # Multi-view clothing
                clothing = self.clothing_overlay.load_clothing(item_path)
                if clothing:
                    self.clothing_items.append(clothing)
                    print(f"  Loaded: {clothing.name} (multi-view)")

            elif item_name.lower().endswith('.png'):
                # Single image
                clothing = self.clothing_overlay.load_clothing(item_path)
                if clothing:
                    self.clothing_items.append(clothing)
                    print(f"  Loaded: {clothing.name}")

        print(f"Total clothing items loaded: {len(self.clothing_items)}")

    def process_frame(self,
                     rgb_frame: np.ndarray,
                     depth_frame: Optional[np.ndarray]) -> np.ndarray:
        """
        Process single frame

        Args:
            rgb_frame: RGB frame from camera
            depth_frame: Depth frame from camera

        Returns:
            Processed frame with clothing overlay
        """
        output = rgb_frame.copy()

        # Mirror if enabled
        if self.mirror_mode:
            output = cv2.flip(output, 1)
            if depth_frame is not None:
                depth_frame = cv2.flip(depth_frame, 1)

        # Detect pose
        with PerformanceTimer("Pose detection", self.verbose):
            landmarks, _ = self.pose_detector.detect(output, depth_frame)

        if landmarks is None:
            # No person detected
            self._draw_ui(output, fps=self.fps_counter.tick())
            draw_text_with_background(
                output,
                "No person detected",
                (output.shape[1] // 2 - 100, output.shape[0] // 2),
                font_scale=0.8,
                text_color=(0, 0, 255)
            )
            return output

        # Segment body
        with PerformanceTimer("Body segmentation", self.verbose):
            body_mask, _ = self.body_segmentation.segment(
                output,
                refine_edges=True
            )

        # Extract torso mask
        torso_mask = self.body_segmentation.extract_torso_mask(
            body_mask,
            landmarks
        )

        # Process depth for occlusion
        occlusion_mask = None
        if depth_frame is not None:
            with PerformanceTimer("Depth processing", self.verbose):
                torso_depth = self.depth_processor.get_torso_depth(
                    depth_frame,
                    landmarks,
                    torso_mask
                )

                # Create occlusion mask (hands/arms in front)
                occlusion_mask = self.depth_processor.create_occlusion_mask(
                    depth_frame,
                    torso_depth,
                    body_mask
                )

        # Apply clothing if available
        if self.clothing_items and self.current_clothing_idx < len(self.clothing_items):
            with PerformanceTimer("Clothing overlay", self.verbose):
                clothing = self.clothing_items[self.current_clothing_idx]

                # Select view based on body angle
                body_angle = landmarks.body_angle if landmarks.body_angle else 0
                clothing_view = self.clothing_overlay.select_view(clothing, body_angle)

                # Align to body
                clothing_aligned = self.clothing_overlay.align_clothing_to_body(
                    clothing_view,
                    landmarks,
                    output.shape[:2]
                )

                # Add lighting effects
                clothing_aligned = self.clothing_overlay.add_lighting_effects(
                    clothing_aligned,
                    landmarks
                )

                # Apply with depth occlusion if available
                if occlusion_mask is not None:
                    output = self.depth_processor.apply_depth_occlusion(
                        output,
                        clothing_aligned,
                        occlusion_mask
                    )
                else:
                    # Simple blend
                    output = self.clothing_overlay.blend_with_body(
                        output,
                        clothing_aligned
                    )

        # Draw pose landmarks if enabled
        if self.show_pose and landmarks:
            output = self.pose_detector.draw_landmarks(output, landmarks)

        # Draw depth map if enabled
        if self.show_depth and depth_frame is not None:
            depth_colormap = create_depth_colormap(depth_frame)
            depth_small = cv2.resize(depth_colormap, (160, 120))

            # Place in corner
            output[10:130, 10:170] = depth_small

        # Draw UI
        fps = self.fps_counter.tick()
        self._draw_ui(output, fps, landmarks)

        return output

    def _draw_ui(self,
                image: np.ndarray,
                fps: float,
                landmarks: Optional[object] = None):
        """Draw UI elements on image"""
        h, w = image.shape[:2]

        # FPS
        if self.show_fps:
            draw_text_with_background(
                image,
                f"FPS: {fps:.1f}",
                (w - 120, 30),
                font_scale=0.6,
                text_color=(0, 255, 0)
            )

        # Current clothing
        if self.clothing_items:
            clothing_name = self.clothing_items[self.current_clothing_idx].name
            draw_text_with_background(
                image,
                f"Clothing: {clothing_name} ({self.current_clothing_idx + 1}/{len(self.clothing_items)})",
                (10, 30),
                font_scale=0.6,
                text_color=(255, 255, 255)
            )

        # Instructions
        if self.show_instructions:
            instructions = [
                "ESC/Q: Exit",
                "LEFT/RIGHT: Change clothing",
                "P: Toggle pose",
                "D: Toggle depth",
                "SPACE: Pause",
                "S: Screenshot"
            ]

            y_offset = h - 30 - len(instructions) * 25

            for i, instruction in enumerate(instructions):
                draw_text_with_background(
                    image,
                    instruction,
                    (10, y_offset + i * 25),
                    font_scale=0.5,
                    text_color=(200, 200, 200)
                )

        # Paused indicator
        if self.paused:
            draw_text_with_background(
                image,
                "PAUSED",
                (w // 2 - 50, 30),
                font_scale=1.0,
                text_color=(0, 255, 255)
            )

    def run(self):
        """Run main application loop"""
        # Start camera
        if not self.camera.start():
            print("ERROR: Failed to start camera!")
            print("\nTroubleshooting:")
            print("1. Check RealSense D435 is connected")
            print("2. Run: rs-enumerate-devices")
            print("3. Check USB 3.0 connection")
            return

        print("\nVirtual Fitting Room started!")
        print("Press ESC or Q to exit")

        try:
            while True:
                if not self.paused:
                    # Get frames
                    rgb_frame, depth_frame = self.camera.get_frames()

                    if rgb_frame is None:
                        print("Warning: Failed to get frames")
                        continue

                    # Process frame
                    output = self.process_frame(rgb_frame, depth_frame)
                else:
                    # Keep showing last frame
                    if 'output' not in locals():
                        continue

                # Display
                cv2.imshow('Virtual Fitting Room', output)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF

                if key == 27 or key == ord('q'):  # ESC or Q
                    break

                elif key == ord('p'):  # Toggle pose
                    self.show_pose = not self.show_pose
                    print(f"Pose landmarks: {'ON' if self.show_pose else 'OFF'}")

                elif key == ord('d'):  # Toggle depth
                    self.show_depth = not self.show_depth
                    print(f"Depth map: {'ON' if self.show_depth else 'OFF'}")

                elif key == ord(' '):  # Pause
                    self.paused = not self.paused
                    print(f"{'Paused' if self.paused else 'Resumed'}")

                elif key == ord('s'):  # Screenshot
                    filename = f"screenshot_{self.fps_counter.tick():.0f}.png"
                    cv2.imwrite(filename, output)
                    print(f"Screenshot saved: {filename}")

                elif key == 81 or key == 2:  # Left arrow
                    if self.clothing_items:
                        self.current_clothing_idx = (self.current_clothing_idx - 1) % len(self.clothing_items)
                        print(f"Clothing: {self.clothing_items[self.current_clothing_idx].name}")

                elif key == 83 or key == 3:  # Right arrow
                    if self.clothing_items:
                        self.current_clothing_idx = (self.current_clothing_idx + 1) % len(self.clothing_items)
                        print(f"Clothing: {self.clothing_items[self.current_clothing_idx].name}")

        except KeyboardInterrupt:
            print("\nInterrupted by user")

        finally:
            # Cleanup
            print("\nCleaning up...")
            self.camera.stop()
            cv2.destroyAllWindows()
            print("Done!")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Virtual Fitting Room with RealSense D435"
    )

    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )

    parser.add_argument(
        '--clothing-dir',
        type=str,
        default='assets/clothing',
        help='Directory containing clothing images'
    )

    parser.add_argument(
        '--clothing',
        type=str,
        help='Specific clothing item to load'
    )

    parser.add_argument(
        '--no-mirror',
        action='store_true',
        help='Disable mirror mode'
    )

    args = parser.parse_args()

    # Create application
    app = VirtualFittingRoom(config_path=args.config)

    # Override mirror mode if specified
    if args.no_mirror:
        app.mirror_mode = False

    # Load clothing
    if args.clothing:
        clothing = app.clothing_overlay.load_clothing(args.clothing)
        if clothing:
            app.clothing_items = [clothing]
    else:
        app.load_clothing_directory(args.clothing_dir)

    if not app.clothing_items:
        print("\nWARNING: No clothing items loaded!")
        print("The app will run but won't show any clothing.")
        print(f"Add PNG files to: {args.clothing_dir}")
        print("")

    # Run application
    app.run()


if __name__ == "__main__":
    main()
