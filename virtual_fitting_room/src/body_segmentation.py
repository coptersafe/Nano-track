"""
Body Segmentation using MediaPipe
Separates person from background
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, Tuple
from enum import Enum


class SegmentationModel(Enum):
    """Available segmentation models"""
    SELFIE = 0  # Optimized for selfie/upper body
    GENERAL = 1  # General purpose


class BodySegmentation:
    """Segments person from background using MediaPipe"""

    def __init__(self,
                 model: SegmentationModel = SegmentationModel.SELFIE,
                 threshold: float = 0.5):
        """
        Initialize body segmentation

        Args:
            model: Segmentation model to use
            threshold: Segmentation threshold (0-1)
        """
        self.model = model
        self.threshold = threshold

        # Initialize MediaPipe selfie segmentation
        self.mp_selfie = mp.solutions.selfie_segmentation
        self.segmentation = self.mp_selfie.SelfieSegmentation(
            model_selection=model.value
        )

    def segment(self,
                image: np.ndarray,
                refine_edges: bool = True,
                blur_kernel: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Segment person from image

        Args:
            image: Input BGR image
            refine_edges: Apply edge refinement
            blur_kernel: Kernel size for edge blur (odd number)

        Returns:
            Tuple of (mask, segmented_image)
            - mask: Binary mask (0-255)
            - segmented_image: Image with background removed
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process
        results = self.segmentation.process(image_rgb)

        if results.segmentation_mask is None:
            # Return empty mask if segmentation failed
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            return mask, image

        # Get mask
        mask = results.segmentation_mask
        mask = (mask > self.threshold).astype(np.uint8) * 255

        # Refine edges if requested
        if refine_edges:
            mask = self._refine_edges(mask, blur_kernel)

        # Apply mask to image
        segmented = self._apply_mask(image, mask)

        return mask, segmented

    def _refine_edges(self, mask: np.ndarray, kernel_size: int) -> np.ndarray:
        """
        Refine mask edges

        Args:
            mask: Binary mask
            kernel_size: Blur kernel size

        Returns:
            Refined mask
        """
        # Ensure kernel size is odd
        if kernel_size % 2 == 0:
            kernel_size += 1

        # Apply morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        # Close small holes
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Remove small noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Smooth edges
        mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)

        # Re-threshold
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        return mask

    def _apply_mask(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Apply mask to image

        Args:
            image: Input image
            mask: Binary mask

        Returns:
            Masked image with alpha channel
        """
        # Create RGBA image
        if image.shape[2] == 3:
            image_rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        else:
            image_rgba = image.copy()

        # Set alpha channel
        image_rgba[:, :, 3] = mask

        return image_rgba

    def get_body_contour(self, mask: np.ndarray) -> Optional[np.ndarray]:
        """
        Get body contour from mask

        Args:
            mask: Binary mask

        Returns:
            Largest contour or None
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        # Return largest contour
        return max(contours, key=cv2.contourArea)

    def create_soft_mask(self,
                        mask: np.ndarray,
                        feather_amount: int = 10) -> np.ndarray:
        """
        Create soft-edged mask

        Args:
            mask: Binary mask
            feather_amount: Edge feathering amount in pixels

        Returns:
            Soft mask (0-255)
        """
        # Distance transform
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)

        # Normalize to 0-255
        soft_mask = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX)
        soft_mask = soft_mask.astype(np.uint8)

        # Apply feathering
        if feather_amount > 0:
            kernel_size = feather_amount * 2 + 1
            soft_mask = cv2.GaussianBlur(soft_mask, (kernel_size, kernel_size), 0)

        return soft_mask

    def extract_torso_mask(self,
                          mask: np.ndarray,
                          landmarks: Optional[object] = None) -> np.ndarray:
        """
        Extract torso region from full body mask

        Args:
            mask: Full body mask
            landmarks: Optional pose landmarks for guidance

        Returns:
            Torso mask
        """
        if landmarks is None:
            # Simple approach: upper 60% of body
            h, w = mask.shape
            torso_mask = mask.copy()
            torso_mask[int(h * 0.6):, :] = 0
            return torso_mask

        # Use landmarks to define torso region
        torso_mask = np.zeros_like(mask)

        if (landmarks.left_shoulder is not None and
            landmarks.right_shoulder is not None and
            landmarks.left_hip is not None and
            landmarks.right_hip is not None):

            # Create polygon for torso
            points = np.array([
                landmarks.left_shoulder,
                landmarks.right_shoulder,
                landmarks.right_hip,
                landmarks.left_hip
            ], dtype=np.int32)

            # Expand polygon slightly
            center = np.mean(points, axis=0)
            points = (points - center) * 1.2 + center
            points = points.astype(np.int32)

            # Fill polygon
            cv2.fillPoly(torso_mask, [points], 255)

            # Intersect with body mask
            torso_mask = cv2.bitwise_and(torso_mask, mask)

        return torso_mask

    def __del__(self):
        """Cleanup"""
        if hasattr(self, 'segmentation'):
            self.segmentation.close()


class DepthAwareSegmentation:
    """
    Combines RGB segmentation with depth information
    for more robust person detection
    """

    def __init__(self,
                 rgb_segmentation: BodySegmentation,
                 depth_threshold: float = 2.5):
        """
        Initialize depth-aware segmentation

        Args:
            rgb_segmentation: RGB-based segmentation
            depth_threshold: Maximum depth in meters
        """
        self.rgb_seg = rgb_segmentation
        self.depth_threshold = depth_threshold

    def segment(self,
                rgb_image: np.ndarray,
                depth_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Segment using both RGB and depth

        Args:
            rgb_image: RGB image
            depth_image: Depth image in meters

        Returns:
            Tuple of (mask, segmented_image)
        """
        # Get RGB-based mask
        rgb_mask, _ = self.rgb_seg.segment(rgb_image)

        # Create depth mask
        depth_mask = (depth_image > 0) & (depth_image < self.depth_threshold)
        depth_mask = depth_mask.astype(np.uint8) * 255

        # Combine masks
        combined_mask = cv2.bitwise_and(rgb_mask, depth_mask)

        # Refine combined mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)

        # Apply to image
        segmented = self.rgb_seg._apply_mask(rgb_image, combined_mask)

        return combined_mask, segmented


if __name__ == "__main__":
    # Test body segmentation
    print("Testing body segmentation...")

    segmentation = BodySegmentation(
        model=SegmentationModel.SELFIE,
        threshold=0.5
    )

    # Test with webcam
    cap = cv2.VideoCapture(0)

    print("Press ESC to exit...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Segment
        mask, segmented = segmentation.segment(frame, refine_edges=True)

        # Create visualization
        # Show original, mask, and segmented side by side
        mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

        # Resize for display
        h, w = frame.shape[:2]
        display_h = 480
        display_w = int(w * display_h / h)

        frame_small = cv2.resize(frame, (display_w, display_h))
        mask_small = cv2.resize(mask_colored, (display_w, display_h))
        segmented_bgr = cv2.cvtColor(segmented, cv2.COLOR_BGRA2BGR)
        segmented_small = cv2.resize(segmented_bgr, (display_w, display_h))

        # Combine
        combined = np.hstack([frame_small, mask_small, segmented_small])

        cv2.imshow('Body Segmentation (Original | Mask | Segmented)', combined)

        if cv2.waitKey(1) == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Test complete!")
