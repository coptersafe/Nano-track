"""
Pose Detection using MediaPipe
Detects body landmarks for clothing alignment
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, List, Tuple, Dict
from dataclasses import dataclass


@dataclass
class BodyLandmarks:
    """Body landmark coordinates"""
    nose: Optional[np.ndarray] = None
    left_shoulder: Optional[np.ndarray] = None
    right_shoulder: Optional[np.ndarray] = None
    left_elbow: Optional[np.ndarray] = None
    right_elbow: Optional[np.ndarray] = None
    left_wrist: Optional[np.ndarray] = None
    right_wrist: Optional[np.ndarray] = None
    left_hip: Optional[np.ndarray] = None
    right_hip: Optional[np.ndarray] = None
    left_knee: Optional[np.ndarray] = None
    right_knee: Optional[np.ndarray] = None
    left_ankle: Optional[np.ndarray] = None
    right_ankle: Optional[np.ndarray] = None

    # Calculated properties
    shoulder_center: Optional[np.ndarray] = None
    hip_center: Optional[np.ndarray] = None
    torso_center: Optional[np.ndarray] = None
    shoulder_width: Optional[float] = None
    torso_height: Optional[float] = None
    body_angle: Optional[float] = None


class PoseDetector:
    """Detects body pose using MediaPipe"""

    def __init__(self,
                 model_complexity: int = 1,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 smooth_landmarks: bool = True):
        """
        Initialize pose detector

        Args:
            model_complexity: 0, 1, or 2 (higher = more accurate)
            min_detection_confidence: Minimum detection confidence
            min_tracking_confidence: Minimum tracking confidence
            smooth_landmarks: Enable landmark smoothing
        """
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.pose = self.mp_pose.Pose(
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            smooth_landmarks=smooth_landmarks
        )

        # Landmark indices (MediaPipe format)
        self.LANDMARK_INDICES = {
            'NOSE': 0,
            'LEFT_SHOULDER': 11,
            'RIGHT_SHOULDER': 12,
            'LEFT_ELBOW': 13,
            'RIGHT_ELBOW': 14,
            'LEFT_WRIST': 15,
            'RIGHT_WRIST': 16,
            'LEFT_HIP': 23,
            'RIGHT_HIP': 24,
            'LEFT_KNEE': 25,
            'RIGHT_KNEE': 26,
            'LEFT_ANKLE': 27,
            'RIGHT_ANKLE': 28
        }

    def detect(self,
               image: np.ndarray,
               depth_frame: Optional[np.ndarray] = None) -> Tuple[Optional[BodyLandmarks],
                                                                   np.ndarray]:
        """
        Detect pose in image

        Args:
            image: RGB image
            depth_frame: Optional depth frame (same size as image)

        Returns:
            Tuple of (landmarks, processed_image)
        """
        # Convert BGR to RGB for MediaPipe
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process
        results = self.pose.process(image_rgb)

        if not results.pose_landmarks:
            return None, image

        # Extract landmarks
        landmarks = self._extract_landmarks(results.pose_landmarks, image.shape,
                                           depth_frame)

        return landmarks, image

    def _extract_landmarks(self,
                          pose_landmarks,
                          image_shape: Tuple[int, int, int],
                          depth_frame: Optional[np.ndarray] = None) -> BodyLandmarks:
        """Extract and calculate body landmarks"""
        h, w = image_shape[:2]

        def get_landmark_2d(idx: int) -> Optional[np.ndarray]:
            """Get 2D landmark coordinates"""
            lm = pose_landmarks.landmark[idx]
            if lm.visibility < 0.5:
                return None
            return np.array([int(lm.x * w), int(lm.y * h)])

        def get_landmark_3d(idx: int) -> Optional[np.ndarray]:
            """Get 3D landmark coordinates (with depth)"""
            lm_2d = get_landmark_2d(idx)
            if lm_2d is None or depth_frame is None:
                return None

            x, y = lm_2d
            if 0 <= y < depth_frame.shape[0] and 0 <= x < depth_frame.shape[1]:
                z = depth_frame[y, x]
                return np.array([x, y, z])
            return None

        # Extract key landmarks
        landmarks = BodyLandmarks()
        landmarks.nose = get_landmark_2d(self.LANDMARK_INDICES['NOSE'])
        landmarks.left_shoulder = get_landmark_2d(self.LANDMARK_INDICES['LEFT_SHOULDER'])
        landmarks.right_shoulder = get_landmark_2d(self.LANDMARK_INDICES['RIGHT_SHOULDER'])
        landmarks.left_elbow = get_landmark_2d(self.LANDMARK_INDICES['LEFT_ELBOW'])
        landmarks.right_elbow = get_landmark_2d(self.LANDMARK_INDICES['RIGHT_ELBOW'])
        landmarks.left_wrist = get_landmark_2d(self.LANDMARK_INDICES['LEFT_WRIST'])
        landmarks.right_wrist = get_landmark_2d(self.LANDMARK_INDICES['RIGHT_WRIST'])
        landmarks.left_hip = get_landmark_2d(self.LANDMARK_INDICES['LEFT_HIP'])
        landmarks.right_hip = get_landmark_2d(self.LANDMARK_INDICES['RIGHT_HIP'])
        landmarks.left_knee = get_landmark_2d(self.LANDMARK_INDICES['LEFT_KNEE'])
        landmarks.right_knee = get_landmark_2d(self.LANDMARK_INDICES['RIGHT_KNEE'])
        landmarks.left_ankle = get_landmark_2d(self.LANDMARK_INDICES['LEFT_ANKLE'])
        landmarks.right_ankle = get_landmark_2d(self.LANDMARK_INDICES['RIGHT_ANKLE'])

        # Calculate derived properties
        if landmarks.left_shoulder is not None and landmarks.right_shoulder is not None:
            landmarks.shoulder_center = (landmarks.left_shoulder + landmarks.right_shoulder) // 2
            landmarks.shoulder_width = np.linalg.norm(
                landmarks.left_shoulder - landmarks.right_shoulder
            )

        if landmarks.left_hip is not None and landmarks.right_hip is not None:
            landmarks.hip_center = (landmarks.left_hip + landmarks.right_hip) // 2

        if landmarks.shoulder_center is not None and landmarks.hip_center is not None:
            landmarks.torso_center = (landmarks.shoulder_center + landmarks.hip_center) // 2
            landmarks.torso_height = np.linalg.norm(
                landmarks.shoulder_center - landmarks.hip_center
            )

            # Calculate body angle (rotation around Y-axis)
            dx = landmarks.right_shoulder[0] - landmarks.left_shoulder[0]
            dy = landmarks.right_shoulder[1] - landmarks.left_shoulder[1]
            landmarks.body_angle = np.degrees(np.arctan2(dy, dx))

        return landmarks

    def draw_landmarks(self,
                      image: np.ndarray,
                      landmarks: BodyLandmarks,
                      draw_connections: bool = True) -> np.ndarray:
        """
        Draw landmarks on image

        Args:
            image: Input image
            landmarks: Body landmarks
            draw_connections: Draw skeleton connections

        Returns:
            Image with drawn landmarks
        """
        output = image.copy()

        # Draw key points
        key_points = [
            (landmarks.nose, (0, 255, 0)),
            (landmarks.left_shoulder, (255, 0, 0)),
            (landmarks.right_shoulder, (255, 0, 0)),
            (landmarks.left_elbow, (0, 255, 255)),
            (landmarks.right_elbow, (0, 255, 255)),
            (landmarks.left_wrist, (255, 255, 0)),
            (landmarks.right_wrist, (255, 255, 0)),
            (landmarks.left_hip, (255, 0, 255)),
            (landmarks.right_hip, (255, 0, 255)),
        ]

        for point, color in key_points:
            if point is not None:
                cv2.circle(output, tuple(point), 5, color, -1)
                cv2.circle(output, tuple(point), 7, (255, 255, 255), 2)

        # Draw connections
        if draw_connections:
            connections = [
                (landmarks.left_shoulder, landmarks.right_shoulder),
                (landmarks.left_shoulder, landmarks.left_elbow),
                (landmarks.right_shoulder, landmarks.right_elbow),
                (landmarks.left_elbow, landmarks.left_wrist),
                (landmarks.right_elbow, landmarks.right_wrist),
                (landmarks.left_shoulder, landmarks.left_hip),
                (landmarks.right_shoulder, landmarks.right_hip),
                (landmarks.left_hip, landmarks.right_hip),
                (landmarks.shoulder_center, landmarks.hip_center),
            ]

            for p1, p2 in connections:
                if p1 is not None and p2 is not None:
                    cv2.line(output, tuple(p1), tuple(p2), (0, 255, 0), 2)

        # Draw centers
        if landmarks.shoulder_center is not None:
            cv2.circle(output, tuple(landmarks.shoulder_center), 8, (0, 0, 255), -1)

        if landmarks.torso_center is not None:
            cv2.circle(output, tuple(landmarks.torso_center), 8, (255, 128, 0), -1)

        return output

    def get_clothing_anchor_points(self, landmarks: BodyLandmarks) -> Optional[Dict[str, np.ndarray]]:
        """
        Get anchor points for clothing placement

        Args:
            landmarks: Body landmarks

        Returns:
            Dictionary with anchor points or None
        """
        if landmarks.left_shoulder is None or landmarks.right_shoulder is None:
            return None

        if landmarks.left_hip is None or landmarks.right_hip is None:
            return None

        return {
            'top_left': landmarks.left_shoulder,
            'top_right': landmarks.right_shoulder,
            'bottom_left': landmarks.left_hip,
            'bottom_right': landmarks.right_hip,
            'center': landmarks.torso_center,
            'shoulder_width': landmarks.shoulder_width,
            'torso_height': landmarks.torso_height
        }

    def __del__(self):
        """Cleanup"""
        if hasattr(self, 'pose'):
            self.pose.close()


if __name__ == "__main__":
    # Test pose detection
    print("Testing pose detector...")

    detector = PoseDetector()

    # Test with webcam
    cap = cv2.VideoCapture(0)

    print("Press ESC to exit...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect pose
        landmarks, processed = detector.detect(frame)

        if landmarks:
            # Draw landmarks
            frame = detector.draw_landmarks(frame, landmarks)

            # Show info
            if landmarks.shoulder_width:
                cv2.putText(frame, f"Shoulder width: {landmarks.shoulder_width:.1f}px",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            if landmarks.body_angle:
                cv2.putText(frame, f"Body angle: {landmarks.body_angle:.1f}deg",
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow('Pose Detection', frame)

        if cv2.waitKey(1) == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Test complete!")
