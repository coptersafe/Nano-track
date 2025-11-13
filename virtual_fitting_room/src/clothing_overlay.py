"""
Clothing Overlay System
Handles placement and rendering of clothing items on body
"""

import cv2
import numpy as np
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass
import os


@dataclass
class ClothingItem:
    """Represents a clothing item with multiple views"""
    name: str
    front: np.ndarray  # Front view (RGBA)
    front_left: Optional[np.ndarray] = None  # 30° left
    front_right: Optional[np.ndarray] = None  # 30° right
    side_left: Optional[np.ndarray] = None  # 90° left
    side_right: Optional[np.ndarray] = None  # 90° right


class ClothingOverlay:
    """Handles clothing overlay on body"""

    def __init__(self,
                 auto_scale: bool = True,
                 shoulder_width_reference: float = 0.4,
                 alpha_blending: float = 0.85):
        """
        Initialize clothing overlay system

        Args:
            auto_scale: Automatically scale clothing to body
            shoulder_width_reference: Reference shoulder width in meters
            alpha_blending: Alpha blending factor (0-1)
        """
        self.auto_scale = auto_scale
        self.shoulder_width_reference = shoulder_width_reference
        self.alpha_blending = alpha_blending

        self.current_clothing: Optional[ClothingItem] = None
        self.cache = {}  # Cache for transformed clothing

    def load_clothing(self, clothing_path: str) -> Optional[ClothingItem]:
        """
        Load clothing item from directory or file

        Args:
            clothing_path: Path to clothing image or directory

        Returns:
            ClothingItem or None
        """
        if os.path.isfile(clothing_path):
            # Single file
            name = os.path.splitext(os.path.basename(clothing_path))[0]
            image = cv2.imread(clothing_path, cv2.IMREAD_UNCHANGED)

            if image is None:
                print(f"Failed to load: {clothing_path}")
                return None

            # Ensure RGBA
            image = self._ensure_rgba(image)

            return ClothingItem(name=name, front=image)

        elif os.path.isdir(clothing_path):
            # Directory with multiple views
            name = os.path.basename(clothing_path)
            views = {}

            for filename in os.listdir(clothing_path):
                if not filename.lower().endswith('.png'):
                    continue

                filepath = os.path.join(clothing_path, filename)
                image = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)

                if image is not None:
                    image = self._ensure_rgba(image)
                    view_name = os.path.splitext(filename)[0]
                    views[view_name] = image

            if 'front' not in views:
                print(f"No front view found in: {clothing_path}")
                return None

            return ClothingItem(
                name=name,
                front=views.get('front'),
                front_left=views.get('front_left'),
                front_right=views.get('front_right'),
                side_left=views.get('side_left'),
                side_right=views.get('side_right')
            )

        return None

    def _ensure_rgba(self, image: np.ndarray) -> np.ndarray:
        """Ensure image is RGBA format"""
        if len(image.shape) == 2:
            # Grayscale
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if image.shape[2] == 3:
            # Add alpha channel (full opacity)
            alpha = np.ones((image.shape[0], image.shape[1], 1),
                           dtype=np.uint8) * 255
            image = np.concatenate([image, alpha], axis=2)

        return image

    def select_view(self,
                   clothing: ClothingItem,
                   body_angle: float) -> np.ndarray:
        """
        Select appropriate clothing view based on body angle

        Args:
            clothing: Clothing item
            body_angle: Body rotation angle in degrees

        Returns:
            Clothing image (RGBA)
        """
        # Normalize angle to -180 to 180
        angle = ((body_angle + 180) % 360) - 180

        # Select view based on angle
        if -15 <= angle <= 15:
            # Front view
            return clothing.front

        elif 15 < angle <= 60:
            # Front-right
            if clothing.front_right is not None:
                return clothing.front_right
            elif clothing.front is not None:
                return clothing.front
            return clothing.front

        elif angle > 60:
            # Side-right
            if clothing.side_right is not None:
                return clothing.side_right
            elif clothing.front_right is not None:
                return clothing.front_right
            return clothing.front

        elif -60 <= angle < -15:
            # Front-left
            if clothing.front_left is not None:
                return clothing.front_left
            elif clothing.front is not None:
                return clothing.front
            return clothing.front

        else:  # angle < -60
            # Side-left
            if clothing.side_left is not None:
                return clothing.side_left
            elif clothing.front_left is not None:
                return clothing.front_left
            return clothing.front

    def align_clothing_to_body(self,
                              clothing_image: np.ndarray,
                              landmarks: object,
                              frame_shape: Tuple[int, int]) -> np.ndarray:
        """
        Align and scale clothing to body landmarks

        Args:
            clothing_image: Clothing image (RGBA)
            landmarks: Pose landmarks
            frame_shape: Output frame shape (height, width)

        Returns:
            Aligned clothing image (RGBA)
        """
        h, w = frame_shape

        # Get anchor points
        if (landmarks.left_shoulder is None or
            landmarks.right_shoulder is None or
            landmarks.left_hip is None or
            landmarks.right_hip is None):
            # Can't align, return empty
            return np.zeros((h, w, 4), dtype=np.uint8)

        # Calculate scale factor
        if self.auto_scale and landmarks.shoulder_width:
            # Scale based on shoulder width
            clothing_h, clothing_w = clothing_image.shape[:2]
            target_width = int(landmarks.shoulder_width * 1.3)  # 30% wider
            scale = target_width / clothing_w

            new_w = int(clothing_w * scale)
            new_h = int(clothing_h * scale)

            clothing_resized = cv2.resize(
                clothing_image,
                (new_w, new_h),
                interpolation=cv2.INTER_LINEAR
            )
        else:
            clothing_resized = clothing_image
            new_h, new_w = clothing_resized.shape[:2]

        # Calculate position (center on torso)
        if landmarks.torso_center is not None:
            center_x, center_y = landmarks.torso_center

            # Offset upward slightly to align with shoulders
            offset_y = int(landmarks.torso_height * 0.25) if landmarks.torso_height else 0
            center_y -= offset_y

            # Calculate top-left position
            x = int(center_x - new_w // 2)
            y = int(center_y - new_h // 2)
        else:
            # Fallback to shoulder center
            x = int(landmarks.shoulder_center[0] - new_w // 2)
            y = int(landmarks.shoulder_center[1])

        # Create output image
        output = np.zeros((h, w, 4), dtype=np.uint8)

        # Calculate valid paste region
        src_x1 = max(0, -x)
        src_y1 = max(0, -y)
        src_x2 = min(new_w, w - x)
        src_y2 = min(new_h, h - y)

        dst_x1 = max(0, x)
        dst_y1 = max(0, y)
        dst_x2 = min(w, x + new_w)
        dst_y2 = min(h, y + new_h)

        # Paste clothing
        if src_x2 > src_x1 and src_y2 > src_y1:
            output[dst_y1:dst_y2, dst_x1:dst_x2] = \
                clothing_resized[src_y1:src_y2, src_x1:src_x2]

        return output

    def apply_perspective_warp(self,
                              clothing_image: np.ndarray,
                              landmarks: object) -> np.ndarray:
        """
        Apply perspective transformation based on body pose

        Args:
            clothing_image: Clothing image (RGBA)
            landmarks: Pose landmarks

        Returns:
            Warped clothing image
        """
        if (landmarks.left_shoulder is None or
            landmarks.right_shoulder is None or
            landmarks.left_hip is None or
            landmarks.right_hip is None):
            return clothing_image

        h, w = clothing_image.shape[:2]

        # Source points (clothing corners)
        src_points = np.array([
            [0, 0],  # Top-left
            [w, 0],  # Top-right
            [w, h],  # Bottom-right
            [0, h]   # Bottom-left
        ], dtype=np.float32)

        # Destination points (body landmarks)
        # Extend beyond shoulders/hips for better fit
        shoulder_vec = landmarks.right_shoulder - landmarks.left_shoulder
        hip_vec = landmarks.right_hip - landmarks.left_hip

        # Extend by 30%
        extend_factor = 0.15

        top_left = landmarks.left_shoulder - shoulder_vec * extend_factor
        top_right = landmarks.right_shoulder + shoulder_vec * extend_factor
        bottom_right = landmarks.right_hip + hip_vec * extend_factor
        bottom_left = landmarks.left_hip - hip_vec * extend_factor

        dst_points = np.array([
            top_left,
            top_right,
            bottom_right,
            bottom_left
        ], dtype=np.float32)

        # Calculate perspective transform
        matrix = cv2.getPerspectiveTransform(src_points, dst_points)

        # Get output size
        all_points = np.vstack([dst_points])
        x_coords = all_points[:, 0]
        y_coords = all_points[:, 1]

        out_w = int(np.max(x_coords) - np.min(x_coords))
        out_h = int(np.max(y_coords) - np.min(y_coords))

        # Apply warp
        warped = cv2.warpPerspective(
            clothing_image,
            matrix,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0)
        )

        return warped

    def add_lighting_effects(self,
                            clothing_image: np.ndarray,
                            landmarks: Optional[object] = None,
                            lighting_strength: float = 0.3) -> np.ndarray:
        """
        Add simple lighting/shading effects

        Args:
            clothing_image: Clothing image (RGBA)
            landmarks: Optional pose landmarks for directional lighting
            lighting_strength: Strength of lighting effect (0-1)

        Returns:
            Clothing with lighting effects
        """
        if clothing_image.shape[2] != 4:
            return clothing_image

        # Create lighting gradient (top-down)
        h, w = clothing_image.shape[:2]

        # Vertical gradient (lighter at top)
        gradient = np.linspace(1.0, 0.7, h)
        gradient = gradient.reshape(h, 1)
        gradient = np.tile(gradient, (1, w))

        # Apply to RGB channels
        result = clothing_image.copy()
        for c in range(3):
            channel = result[:, :, c].astype(float)
            channel = channel * (1.0 - lighting_strength + lighting_strength * gradient)
            result[:, :, c] = np.clip(channel, 0, 255).astype(np.uint8)

        return result

    def blend_with_body(self,
                       body_image: np.ndarray,
                       clothing_image: np.ndarray,
                       alpha: Optional[float] = None) -> np.ndarray:
        """
        Blend clothing with body image

        Args:
            body_image: Body image (BGR)
            clothing_image: Clothing image (RGBA)
            alpha: Optional alpha override

        Returns:
            Blended image (BGR)
        """
        if alpha is None:
            alpha = self.alpha_blending

        h, w = body_image.shape[:2]

        # Resize clothing if needed
        if clothing_image.shape[:2] != (h, w):
            clothing_image = cv2.resize(clothing_image, (w, h))

        # Extract alpha channel
        clothing_alpha = clothing_image[:, :, 3].astype(float) / 255.0
        clothing_alpha = clothing_alpha * alpha
        clothing_alpha = clothing_alpha.reshape(h, w, 1)

        # Extract RGB
        clothing_rgb = clothing_image[:, :, :3]

        # Blend
        result = body_image * (1 - clothing_alpha) + clothing_rgb * clothing_alpha

        return result.astype(np.uint8)


if __name__ == "__main__":
    # Test clothing overlay
    print("Testing clothing overlay...")

    overlay = ClothingOverlay()

    # Create test clothing image
    test_clothing = np.zeros((400, 300, 4), dtype=np.uint8)
    test_clothing[:, :, :3] = [100, 150, 200]  # Blue color
    test_clothing[:, :, 3] = 200  # Semi-transparent

    # Add some pattern
    cv2.rectangle(test_clothing, (50, 50), (250, 350), (150, 200, 255, 255), 5)

    # Create test body image
    test_body = np.ones((480, 640, 3), dtype=np.uint8) * 128

    # Blend
    result = overlay.blend_with_body(test_body, test_clothing)

    cv2.imshow('Clothing Overlay Test', result)
    print("Press any key to exit...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("Test complete!")
