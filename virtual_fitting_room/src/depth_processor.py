"""
Depth Processing for Occlusion Handling
Uses depth data to correctly render hands/arms in front of clothing
"""

import cv2
import numpy as np
from typing import Tuple, Optional


class DepthProcessor:
    """Processes depth data for realistic occlusion"""

    def __init__(self,
                 occlusion_threshold: float = 0.05,
                 hand_depth_offset: float = 0.1):
        """
        Initialize depth processor

        Args:
            occlusion_threshold: Depth difference for occlusion (meters)
            hand_depth_offset: Extra offset for hand detection (meters)
        """
        self.occlusion_threshold = occlusion_threshold
        self.hand_depth_offset = hand_depth_offset

    def create_occlusion_mask(self,
                             depth_image: np.ndarray,
                             torso_depth: float,
                             body_mask: np.ndarray) -> np.ndarray:
        """
        Create mask for parts in front of torso (hands, arms)

        Args:
            depth_image: Depth image in meters
            torso_depth: Average torso depth in meters
            body_mask: Body segmentation mask

        Returns:
            Occlusion mask (255 = in front of torso)
        """
        # Find pixels closer than torso
        occlusion_mask = np.zeros_like(body_mask)

        # Only consider body pixels
        body_pixels = body_mask > 0

        # Check depth difference
        depth_diff = torso_depth - depth_image
        in_front = (depth_diff > self.occlusion_threshold) & body_pixels

        occlusion_mask[in_front] = 255

        # Clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        occlusion_mask = cv2.morphologyEx(occlusion_mask, cv2.MORPH_CLOSE, kernel)
        occlusion_mask = cv2.morphologyEx(occlusion_mask, cv2.MORPH_OPEN, kernel)

        return occlusion_mask

    def get_torso_depth(self,
                       depth_image: np.ndarray,
                       landmarks: Optional[object] = None,
                       torso_mask: Optional[np.ndarray] = None) -> float:
        """
        Calculate average torso depth

        Args:
            depth_image: Depth image in meters
            landmarks: Optional pose landmarks
            torso_mask: Optional torso mask

        Returns:
            Average torso depth in meters
        """
        if torso_mask is not None:
            # Use torso mask
            torso_depths = depth_image[torso_mask > 0]
        elif landmarks is not None and landmarks.torso_center is not None:
            # Use area around torso center
            cy, cx = landmarks.torso_center
            h, w = depth_image.shape

            # Define region (20% of image around center)
            roi_size = int(min(h, w) * 0.2)
            y1 = max(0, cy - roi_size // 2)
            y2 = min(h, cy + roi_size // 2)
            x1 = max(0, cx - roi_size // 2)
            x2 = min(w, cx + roi_size // 2)

            torso_depths = depth_image[y1:y2, x1:x2]
        else:
            # Use center region
            h, w = depth_image.shape
            y1, y2 = h // 4, 3 * h // 4
            x1, x2 = w // 4, 3 * w // 4
            torso_depths = depth_image[y1:y2, x1:x2]

        # Remove invalid depths
        valid_depths = torso_depths[(torso_depths > 0) & (torso_depths < 5.0)]

        if len(valid_depths) == 0:
            return 1.0  # Default depth

        # Use median for robustness
        return np.median(valid_depths)

    def create_hand_mask(self,
                        depth_image: np.ndarray,
                        landmarks: object,
                        torso_depth: float) -> np.ndarray:
        """
        Create mask for hands/wrists

        Args:
            depth_image: Depth image
            landmarks: Pose landmarks
            torso_depth: Torso depth

        Returns:
            Hand mask
        """
        h, w = depth_image.shape
        hand_mask = np.zeros((h, w), dtype=np.uint8)

        # Define hand regions around wrists
        hand_points = []
        if landmarks.left_wrist is not None:
            hand_points.append(landmarks.left_wrist)
        if landmarks.right_wrist is not None:
            hand_points.append(landmarks.right_wrist)

        # Also check elbows
        if landmarks.left_elbow is not None:
            hand_points.append(landmarks.left_elbow)
        if landmarks.right_elbow is not None:
            hand_points.append(landmarks.right_elbow)

        # Create circular regions around hand points
        hand_radius = int(min(h, w) * 0.1)  # 10% of image size

        for point in hand_points:
            x, y = point

            # Check if this point is in front of torso
            if 0 <= y < h and 0 <= x < w:
                point_depth = depth_image[y, x]

                if point_depth > 0:
                    depth_diff = torso_depth - point_depth

                    # If hand is in front, draw circle
                    if depth_diff > self.occlusion_threshold:
                        cv2.circle(hand_mask, (x, y), hand_radius, 255, -1)

        # Refine mask
        if np.any(hand_mask):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            hand_mask = cv2.morphologyEx(hand_mask, cv2.MORPH_CLOSE, kernel)

        return hand_mask

    def apply_depth_occlusion(self,
                             base_image: np.ndarray,
                             overlay_image: np.ndarray,
                             occlusion_mask: np.ndarray,
                             blend_edge_width: int = 5) -> np.ndarray:
        """
        Apply overlay with depth-based occlusion

        Args:
            base_image: Base image (RGB with person)
            overlay_image: Overlay image (clothing, RGBA)
            occlusion_mask: Mask of parts in front (255 = in front)
            blend_edge_width: Width of blending edge

        Returns:
            Composed image
        """
        h, w = base_image.shape[:2]

        # Ensure overlay has alpha channel
        if overlay_image.shape[2] == 3:
            alpha = np.ones((h, w, 1), dtype=np.uint8) * 255
            overlay_image = np.concatenate([overlay_image, alpha], axis=2)

        # Resize overlay if needed
        if overlay_image.shape[:2] != (h, w):
            overlay_image = cv2.resize(overlay_image, (w, h))

        # Extract alpha from overlay
        overlay_alpha = overlay_image[:, :, 3].astype(float) / 255.0

        # Modify alpha based on occlusion mask
        # Where occlusion_mask is 255, alpha should be 0 (show base image)
        occlusion_factor = 1.0 - (occlusion_mask.astype(float) / 255.0)

        # Blend edges of occlusion mask
        if blend_edge_width > 0:
            occlusion_factor = cv2.GaussianBlur(
                occlusion_factor,
                (blend_edge_width * 2 + 1, blend_edge_width * 2 + 1),
                0
            )

        # Combine alphas
        final_alpha = overlay_alpha * occlusion_factor
        final_alpha = final_alpha.reshape(h, w, 1)

        # Blend images
        overlay_rgb = overlay_image[:, :, :3]
        result = base_image * (1 - final_alpha) + overlay_rgb * final_alpha

        return result.astype(np.uint8)

    def create_depth_gradient_mask(self,
                                   depth_image: np.ndarray,
                                   reference_depth: float,
                                   gradient_range: float = 0.2) -> np.ndarray:
        """
        Create smooth gradient mask based on depth

        Args:
            depth_image: Depth image
            reference_depth: Reference depth (center value)
            gradient_range: Gradient range in meters

        Returns:
            Gradient mask (0-255)
        """
        # Calculate depth difference
        depth_diff = np.abs(depth_image - reference_depth)

        # Normalize to 0-1
        gradient = np.clip(depth_diff / gradient_range, 0, 1)

        # Invert (closer = higher value)
        gradient = 1.0 - gradient

        return (gradient * 255).astype(np.uint8)


class DepthInpainter:
    """Fills holes in depth maps"""

    def __init__(self):
        pass

    def inpaint(self,
                depth_image: np.ndarray,
                mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Fill holes in depth image

        Args:
            depth_image: Depth image with holes (0 = hole)
            mask: Optional mask of holes

        Returns:
            Inpainted depth image
        """
        if mask is None:
            # Create mask from zero values
            mask = (depth_image == 0).astype(np.uint8) * 255

        # Convert depth to uint16 for inpainting
        depth_uint16 = (depth_image * 1000).astype(np.uint16)

        # Inpaint
        inpainted = cv2.inpaint(
            depth_uint16,
            mask,
            inpaintRadius=3,
            flags=cv2.INPAINT_TELEA
        )

        # Convert back to meters
        return inpainted.astype(np.float32) / 1000.0

    def bilateral_filter(self,
                        depth_image: np.ndarray,
                        d: int = 9,
                        sigma_color: float = 75,
                        sigma_space: float = 75) -> np.ndarray:
        """
        Apply bilateral filter to depth image

        Args:
            depth_image: Depth image
            d: Filter diameter
            sigma_color: Filter sigma in color space
            sigma_space: Filter sigma in coordinate space

        Returns:
            Filtered depth image
        """
        # Convert to uint16
        depth_uint16 = (depth_image * 1000).astype(np.uint16)

        # Apply bilateral filter
        filtered = cv2.bilateralFilter(
            depth_uint16,
            d=d,
            sigmaColor=sigma_color,
            sigmaSpace=sigma_space
        )

        # Convert back
        return filtered.astype(np.float32) / 1000.0


if __name__ == "__main__":
    # Test depth processing
    print("Testing depth processor...")

    # Create synthetic test data
    h, w = 480, 640

    # Create fake depth image (person in center)
    depth_image = np.ones((h, w), dtype=np.float32) * 2.0  # Background at 2m

    # Person torso at 1.5m
    cv2.circle(depth_image, (w // 2, h // 2), 100, 1.5, -1)

    # Hand in front at 1.2m
    cv2.circle(depth_image, (w // 2 + 80, h // 2), 40, 1.2, -1)

    # Create body mask
    body_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(body_mask, (w // 2, h // 2), 120, 255, -1)

    # Process
    processor = DepthProcessor()

    torso_depth = processor.get_torso_depth(depth_image)
    print(f"Torso depth: {torso_depth:.2f}m")

    occlusion_mask = processor.create_occlusion_mask(
        depth_image,
        torso_depth,
        body_mask
    )

    # Visualize
    depth_vis = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX)
    depth_vis = depth_vis.astype(np.uint8)
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

    occlusion_vis = cv2.cvtColor(occlusion_mask, cv2.COLOR_GRAY2BGR)

    combined = np.hstack([depth_vis, occlusion_vis])

    cv2.imshow('Depth Processing (Depth | Occlusion)', combined)
    print("Press any key to exit...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("Test complete!")
