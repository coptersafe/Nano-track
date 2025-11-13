"""
Utility functions for Virtual Fitting Room
"""

import cv2
import numpy as np
import time
from typing import Tuple, Optional, List, Dict
import yaml
import os


class FPSCounter:
    """Simple FPS counter"""

    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self.timestamps = []

    def tick(self) -> float:
        """Record a frame and return current FPS"""
        now = time.time()
        self.timestamps.append(now)

        # Keep only recent timestamps
        if len(self.timestamps) > self.window_size:
            self.timestamps.pop(0)

        if len(self.timestamps) < 2:
            return 0.0

        elapsed = self.timestamps[-1] - self.timestamps[0]
        return (len(self.timestamps) - 1) / elapsed if elapsed > 0 else 0.0


class PerformanceTimer:
    """Context manager for timing code blocks"""

    def __init__(self, name: str, verbose: bool = False):
        self.name = name
        self.verbose = verbose
        self.start_time = None
        self.elapsed = 0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start_time
        if self.verbose:
            print(f"{self.name}: {self.elapsed*1000:.2f}ms")


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from YAML file"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def resize_keep_aspect(image: np.ndarray,
                       target_width: Optional[int] = None,
                       target_height: Optional[int] = None) -> np.ndarray:
    """
    Resize image keeping aspect ratio

    Args:
        image: Input image
        target_width: Target width (optional)
        target_height: Target height (optional)

    Returns:
        Resized image
    """
    h, w = image.shape[:2]

    if target_width is None and target_height is None:
        return image

    if target_width is not None:
        aspect = h / w
        new_w = target_width
        new_h = int(target_width * aspect)
    else:
        aspect = w / h
        new_h = target_height
        new_w = int(target_height * aspect)

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


def blend_images(background: np.ndarray,
                 foreground: np.ndarray,
                 mask: Optional[np.ndarray] = None,
                 alpha: float = 1.0) -> np.ndarray:
    """
    Blend two images with optional mask

    Args:
        background: Background image
        foreground: Foreground image (can have alpha channel)
        mask: Optional mask (0-255)
        alpha: Global alpha value (0-1)

    Returns:
        Blended image
    """
    if foreground.shape[2] == 4:  # Has alpha channel
        fg_rgb = foreground[:, :, :3]
        fg_alpha = foreground[:, :, 3:4] / 255.0
    else:
        fg_rgb = foreground
        fg_alpha = np.ones((foreground.shape[0], foreground.shape[1], 1))

    # Apply mask if provided
    if mask is not None:
        mask_normalized = mask.reshape(mask.shape[0], mask.shape[1], 1) / 255.0
        fg_alpha = fg_alpha * mask_normalized

    # Apply global alpha
    fg_alpha = fg_alpha * alpha

    # Blend
    result = background * (1 - fg_alpha) + fg_rgb * fg_alpha
    return result.astype(np.uint8)


def draw_text_with_background(image: np.ndarray,
                              text: str,
                              position: Tuple[int, int],
                              font_scale: float = 0.6,
                              thickness: int = 1,
                              text_color: Tuple[int, int, int] = (255, 255, 255),
                              bg_color: Tuple[int, int, int] = (0, 0, 0),
                              padding: int = 5) -> np.ndarray:
    """Draw text with background rectangle"""
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )

    x, y = position

    # Draw background rectangle
    cv2.rectangle(
        image,
        (x - padding, y - text_height - padding),
        (x + text_width + padding, y + baseline + padding),
        bg_color,
        -1
    )

    # Draw text
    cv2.putText(
        image,
        text,
        (x, y),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA
    )

    return image


def calculate_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """
    Calculate angle between three points

    Args:
        p1, p2, p3: Points as [x, y] arrays

    Returns:
        Angle in degrees
    """
    v1 = p1 - p2
    v2 = p3 - p2

    cosine = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    angle = np.arccos(np.clip(cosine, -1.0, 1.0))

    return np.degrees(angle)


def transform_clothing_perspective(clothing_image: np.ndarray,
                                   src_points: np.ndarray,
                                   dst_points: np.ndarray) -> np.ndarray:
    """
    Apply perspective transformation to clothing image

    Args:
        clothing_image: Source clothing image (with alpha)
        src_points: Source quad points (4x2)
        dst_points: Destination quad points (4x2)

    Returns:
        Transformed image
    """
    # Calculate perspective transform
    matrix = cv2.getPerspectiveTransform(
        src_points.astype(np.float32),
        dst_points.astype(np.float32)
    )

    # Get output size from destination points
    x_coords = dst_points[:, 0]
    y_coords = dst_points[:, 1]
    width = int(np.max(x_coords) - np.min(x_coords))
    height = int(np.max(y_coords) - np.min(y_coords))

    # Apply transformation
    result = cv2.warpPerspective(
        clothing_image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )

    return result


def normalize_depth(depth_image: np.ndarray,
                   min_depth: float = 0.3,
                   max_depth: float = 3.0) -> np.ndarray:
    """
    Normalize depth image to 0-255 range

    Args:
        depth_image: Depth image in meters
        min_depth: Minimum depth value
        max_depth: Maximum depth value

    Returns:
        Normalized depth image (uint8)
    """
    depth_clipped = np.clip(depth_image, min_depth, max_depth)
    depth_normalized = (depth_clipped - min_depth) / (max_depth - min_depth)
    return (depth_normalized * 255).astype(np.uint8)


def create_depth_colormap(depth_image: np.ndarray) -> np.ndarray:
    """
    Create colored visualization of depth map

    Args:
        depth_image: Depth image (uint8 or float)

    Returns:
        Colored depth map (BGR)
    """
    if depth_image.dtype != np.uint8:
        depth_image = normalize_depth(depth_image)

    return cv2.applyColorMap(depth_image, cv2.COLORMAP_JET)


def load_clothing_images(clothing_dir: str) -> Dict[str, np.ndarray]:
    """
    Load all clothing images from directory

    Args:
        clothing_dir: Directory containing clothing PNGs

    Returns:
        Dictionary of {name: image} with alpha channel
    """
    clothing_dict = {}

    if not os.path.exists(clothing_dir):
        print(f"Warning: Clothing directory not found: {clothing_dir}")
        return clothing_dict

    for filename in os.listdir(clothing_dir):
        if filename.lower().endswith('.png'):
            filepath = os.path.join(clothing_dir, filename)
            image = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)

            if image is not None:
                # Ensure RGBA format
                if image.shape[2] == 3:
                    # Add alpha channel
                    alpha = np.ones((image.shape[0], image.shape[1], 1),
                                   dtype=np.uint8) * 255
                    image = np.concatenate([image, alpha], axis=2)

                name = os.path.splitext(filename)[0]
                clothing_dict[name] = image
                print(f"Loaded clothing: {name}")

    return clothing_dict


if __name__ == "__main__":
    # Test utilities
    print("Testing utilities...")

    # Test FPS counter
    fps_counter = FPSCounter()
    for _ in range(10):
        time.sleep(0.033)  # ~30 FPS
        fps = fps_counter.tick()
        print(f"FPS: {fps:.1f}")

    # Test performance timer
    with PerformanceTimer("Test operation", verbose=True):
        time.sleep(0.1)

    print("Utilities test complete!")
