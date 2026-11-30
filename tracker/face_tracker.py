"""
MotionBridge Face Tracker

MediaPipe Face Mesh integration for facial landmarks, blendshape weights,
and head pose estimation. Maps to Blender Shape Keys safely.
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass, field

from .config import get_config, MediaPipeConfig
from .smoothing import MultiEMAFilter, MultiOneEuroFilter, create_smoother


# MediaPipe Face Mesh landmark indices for key features
# Full list: https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png

# Blendshape names (52 total from MediaPipe Face Mesh)
BLENDSHAPE_NAMES = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight",
    "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight"
]

# Key blendshapes that map to common Blender shape keys
KEY_BLENDSHAPES = [
    "jawOpen", "eyeBlinkLeft", "eyeBlinkRight",
    "mouthSmileLeft", "mouthSmileRight",
    "browInnerUp", "browDownLeft", "browDownRight",
    "eyeLookUpLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft",
    "eyeLookUpRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight",
    "mouthLeft", "mouthRight", "mouthPucker", "mouthFrownLeft", "mouthFrownRight",
    "cheekSquintLeft", "cheekSquintRight",
]


@dataclass
class FaceData:
    """Processed face tracking data."""
    blendshapes: Dict[str, float]      # 52 blendshape weights (0.0-1.0)
    head_euler: np.ndarray             # [pitch, yaw, roll] in radians
    head_quat: np.ndarray              # [x, y, z, w] quaternion
    landmarks: np.ndarray              # (478, 3) normalized coordinates
    confidence: float                  # Overall detection confidence
    timestamp: float = 0.0


class FaceTracker:
    """
    MediaPipe Face Mesh tracker with blendshape extraction and head pose.
    
    Provides:
    - 478 3D facial landmarks (normalized 0-1)
    - 52 blendshape weights (0.0-1.0) for expression
    - Head orientation (Euler angles + quaternion)
    """
    
    def __init__(self, config: Optional[MediaPipeConfig] = None, smoothing_config=None):
        self.config = config or get_config().mediapipe
        self.smoothing_config = smoothing_config or get_config().smoothing
        
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,  # Enables iris landmarks
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        
        # Drawing utilities
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Face mesh connections for drawing
        self.face_connections = self.mp_face_mesh.FACEMESH_TESSELATION
        self.face_contours = self.mp_face_mesh.FACEMESH_CONTOURS
        self.face_irises = self.mp_face_mesh.FACEMESH_IRISES
        
        # Smoothers for blendshapes (52)
        self.blendshape_smoother = create_smoother(self.smoothing_config)
        self._blendshape_smoother_initialized = False
        
        # Smoother for head pose (3 euler angles)
        self.head_pose_smoother = create_smoother(self.smoothing_config)
        self._head_pose_smoother_initialized = False
        
        # Landmark indices for head pose estimation
        # Nose tip, chin, left/right eye corners, left/right mouth corners
        self.pose_landmark_indices = [
            1,      # Nose tip
            152,    # Chin
            33,     # Left eye inner corner
            263,    # Right eye inner corner
            61,     # Left mouth corner
            291,    # Right mouth corner
        ]

    def process(self, frame: np.ndarray, timestamp: float) -> Optional[FaceData]:
        """
        Process a frame and return face tracking data.
        
        Args:
            frame: BGR image from OpenCV (H, W, 3)
            timestamp: Current timestamp in seconds
            
        Returns:
            FaceData or None if no face detected
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        
        # Process with MediaPipe
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None
        
        # Get first (and only) face
        face_landmarks = results.multi_face_landmarks[0]
        
        # Convert landmarks to numpy array (478, 3)
        raw_landmarks = np.array([
            [lm.x, lm.y, lm.z] for lm in face_landmarks.landmark
        ], dtype=np.float32)
        
        # Apply landmark smoothing
        smoothed_landmarks = self._smooth_landmarks(raw_landmarks)
        
        # Extract blendshapes
        blendshapes = self._extract_blendshapes(results)
        blendshapes = self._smooth_blendshapes(blendshapes)
        
        # Compute head pose
        head_euler, head_quat = self._compute_head_pose(smoothed_landmarks)
        head_euler = self._smooth_head_pose(head_euler)
        
        # Confidence based on landmark visibility
        confidence = self._compute_confidence(smoothed_landmarks)
        
        return FaceData(
            blendshapes=blendshapes,
            head_euler=head_euler,
            head_quat=head_quat,
            landmarks=smoothed_landmarks,
            confidence=confidence,
            timestamp=timestamp,
        )

    def _smooth_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """Apply smoothing to face landmarks."""
        if not self._blendshape_smoother_initialized:
            # Reuse blendshape smoother config but for 478 landmarks
            self._landmark_smoother = MultiEMAFilter(
                num_elements=478, element_shape=(3,), alpha=self.smoothing_config.alpha
            )
            self._blendshape_smoother_initialized = True
        
        return self._landmark_smoother.update(landmarks)

    def _extract_blendshapes(self, results) -> Dict[str, float]:
        """Extract blendshape weights from MediaPipe results."""
        blendshapes = {name: 0.0 for name in BLENDSHAPE_NAMES}
        
        if hasattr(results, 'face_blendshapes') and results.face_blendshapes:
            # MediaPipe 0.10+ returns blendshapes
            for category in results.face_blendshapes[0]:
                name = category.category_name
                if name in blendshapes:
                    blendshapes[name] = float(category.score)
        else:
            # Fallback: compute basic blendshapes from landmarks
            # This is a simplified approximation
            blendshapes = self._compute_blendshapes_from_landmarks(results.multi_face_landmarks[0])
        
        return blendshapes

    def _compute_blendshapes_from_landmarks(self, face_landmarks) -> Dict[str, float]:
        """
        Compute approximate blendshapes from landmark positions.
        Fallback when MediaPipe doesn't provide blendshapes directly.
        """
        lm = np.array([[p.x, p.y, p.z] for p in face_landmarks.landmark])
        blendshapes = {name: 0.0 for name in BLENDSHAPE_NAMES}
        
        # Eye blink approximation (distance between upper/lower eyelid)
        left_eye_h = np.linalg.norm(lm[159] - lm[145])  # Upper - lower
        right_eye_h = np.linalg.norm(lm[386] - lm[374])
        eye_open_ref = 0.02  # Reference open eye height (normalized)
        
        blendshapes["eyeBlinkLeft"] = max(0.0, 1.0 - left_eye_h / eye_open_ref)
        blendshapes["eyeBlinkRight"] = max(0.0, 1.0 - right_eye_h / eye_open_ref)
        
        # Jaw open (distance between chin and nose)
        jaw_dist = np.linalg.norm(lm[152] - lm[1])  # Chin to nose tip
        jaw_ref = 0.15
        blendshapes["jawOpen"] = min(1.0, max(0.0, (jaw_dist - 0.08) / jaw_ref))
        
        # Brow inner up (distance between brow and eye)
        brow_left = lm[70] - lm[159]  # Left brow to left eye upper
        brow_right = lm[300] - lm[386]  # Right brow to right eye upper
        blendshapes["browInnerUp"] = min(1.0, max(0.0, (np.linalg.norm(brow_left) + np.linalg.norm(brow_right)) / 0.1))
        
        # Mouth smile (corner to center distance)
        mouth_left = lm[61]
        mouth_right = lm[291]
        mouth_center = (lm[13] + lm[14]) / 2  # Upper/lower lip center
        smile_left = np.linalg.norm(mouth_left - mouth_center)
        smile_right = np.linalg.norm(mouth_right - mouth_center)
        blendshapes["mouthSmileLeft"] = min(1.0, smile_left / 0.08)
        blendshapes["mouthSmileRight"] = min(1.0, smile_right / 0.08)
        
        return blendshapes

    def _smooth_blendshapes(self, blendshapes: Dict[str, float]) -> Dict[str, float]:
        """Apply smoothing to blendshape weights."""
        if not self._blendshape_smoother_initialized:
            self.blendshape_smoother = MultiEMAFilter(
                num_elements=len(BLENDSHAPE_NAMES), element_shape=(), alpha=self.smoothing_config.alpha
            )
            self._blendshape_smoother_initialized = True
        
        # Convert to array in fixed order
        values = np.array([blendshapes[name] for name in BLENDSHAPE_NAMES], dtype=np.float32)
        smoothed = self.blendshape_smoother.update(values)
        
        # Convert back to dict
        return {name: float(smoothed[i]) for i, name in enumerate(BLENDSHAPE_NAMES)}

    def _compute_head_pose(self, landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute head pose (Euler angles and quaternion) from landmarks.
        
        Uses PnP (Perspective-n-Point) with a canonical face model.
        Returns (euler_angles, quaternion) where euler = [pitch, yaw, roll] in radians.
        """
        # 3D model points (canonical face model, approximate)
        model_points = np.array([
            [0.0, 0.0, 0.0],           # Nose tip
            [0.0, -63.6, -12.5],       # Chin
            [-43.3, 32.7, -26.0],      # Left eye inner corner
            [43.3, 32.7, -26.0],       # Right eye inner corner
            [-28.9, -28.9, -24.1],     # Left mouth corner
            [28.9, -28.9, -24.1],      # Right mouth corner
        ], dtype=np.float32)
        
        # 2D image points from landmarks
        image_points = landmarks[self.pose_landmark_indices][:, :2].astype(np.float32)
        
        # Camera matrix (approximate, assuming 60deg FOV)
        h, w = 480, 640  # Reference resolution
        focal_length = w / (2 * np.tan(np.radians(60) / 2))
        camera_matrix = np.array([
            [focal_length, 0, w / 2],
            [0, focal_length, h / 2],
            [0, 0, 1]
        ], dtype=np.float32)
        
        dist_coeffs = np.zeros((4, 1), dtype=np.float32)
        
        # Solve PnP
        success, rvec, tvec = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        if not success:
            # Fallback: estimate from landmark geometry
            return self._estimate_head_pose_fallback(landmarks)
        
        # Convert rotation vector to rotation matrix
        rot_matrix, _ = cv2.Rodrigues(rvec)
        
        # Extract Euler angles (pitch, yaw, roll)
        # Using ZYX convention (yaw, pitch, roll) then reorder
        sy = np.sqrt(rot_matrix[0, 0]**2 + rot_matrix[1, 0]**2)
        
        if sy > 1e-6:
            pitch = np.arctan2(-rot_matrix[2, 0], sy)
            yaw = np.arctan2(rot_matrix[1, 0], rot_matrix[0, 0])
            roll = np.arctan2(rot_matrix[2, 1], rot_matrix[2, 2])
        else:
            pitch = np.arctan2(-rot_matrix[2, 0], sy)
            yaw = 0
            roll = np.arctan2(-rot_matrix[1, 2], rot_matrix[1, 1])
        
        euler = np.array([pitch, yaw, roll], dtype=np.float32)
        
        # Convert to quaternion
        quat = self._euler_to_quaternion(pitch, yaw, roll)
        
        return euler, quat

    def _estimate_head_pose_fallback(self, landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fallback head pose estimation from landmark geometry."""
        nose_tip = landmarks[1]
        chin = landmarks[152]
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        left_mouth = landmarks[61]
        right_mouth = landmarks[291]
        
        # Eye line vector
        eye_vec = right_eye - left_eye
        eye_vec = eye_vec / (np.linalg.norm(eye_vec) + 1e-8)
        
        # Nose to chin vector
        nose_chin = chin - nose_tip
        nose_chin = nose_chin / (np.linalg.norm(nose_chin) + 1e-8)
        
        # Roll: angle of eye line from horizontal
        roll = np.arctan2(eye_vec[1], eye_vec[0])
        
        # Yaw: nose deviation from center
        face_center = (left_eye + right_eye) / 2
        nose_offset = nose_tip - face_center
        yaw = np.arctan2(nose_offset[0], np.linalg.norm(nose_offset[1:]) + 1e-8)
        
        # Pitch: nose vertical relative to eyes
        pitch = np.arctan2(nose_tip[1] - face_center[1], np.linalg.norm(nose_offset) + 1e-8)
        
        euler = np.array([pitch, yaw, roll], dtype=np.float32)
        quat = self._euler_to_quaternion(pitch, yaw, roll)
        
        return euler, quat

    def _smooth_head_pose(self, euler: np.ndarray) -> np.ndarray:
        """Apply smoothing to head pose Euler angles."""
        if not self._head_pose_smoother_initialized:
            self.head_pose_smoother = MultiEMAFilter(
                num_elements=3, element_shape=(), alpha=self.smoothing_config.alpha
            )
            self._head_pose_smoother_initialized = True
        
        return self.head_pose_smoother.update(euler)

    def _compute_confidence(self, landmarks: np.ndarray) -> float:
        """Compute overall confidence from landmark visibility."""
        # Use z-variance as proxy for confidence (lower variance = more stable)
        z_vals = landmarks[:, 2]
        z_std = np.std(z_vals)
        # Normalize: lower std = higher confidence
        confidence = max(0.0, min(1.0, 1.0 - z_std * 10))
        return confidence

    def _euler_to_quaternion(self, pitch: float, yaw: float, roll: float) -> np.ndarray:
        """Convert Euler angles (pitch, yaw, roll) to quaternion [x, y, z, w]."""
        cy = np.cos(yaw * 0.5)
        sy = np.sin(yaw * 0.5)
        cp = np.cos(pitch * 0.5)
        sp = np.sin(pitch * 0.5)
        cr = np.cos(roll * 0.5)
        sr = np.sin(roll * 0.5)
        
        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy
        
        return np.array([x, y, z, w], dtype=np.float32)

    def draw_landmarks(self, frame: np.ndarray, face_data: FaceData, 
                       draw_mesh: bool = True, draw_contours: bool = True) -> np.ndarray:
        """Draw face landmarks on frame."""
        h, w = frame.shape[:2]
        landmarks = face_data.landmarks
        
        if draw_mesh:
            # Draw tesselation (subsample for performance)
            for connection in self.face_connections:
                start_idx, end_idx = connection
                start = landmarks[start_idx]
                end = landmarks[end_idx]
                start_pt = (int(start[0] * w), int(start[1] * h))
                end_pt = (int(end[0] * w), int(end[1] * h))
                cv2.line(frame, start_pt, end_pt, (0, 255, 255), 1)
        
        if draw_contours:
            # Draw face contours
            for connection in self.face_contours:
                start_idx, end_idx = connection
                start = landmarks[start_idx]
                end = landmarks[end_idx]
                start_pt = (int(start[0] * w), int(start[1] * h))
                end_pt = (int(end[0] * w), int(end[1] * h))
                cv2.line(frame, start_pt, end_pt, (255, 255, 0), 2)
        
        # Draw irises
        for connection in self.face_irises:
            start_idx, end_idx = connection
            start = landmarks[start_idx]
            end = landmarks[end_idx]
            start_pt = (int(start[0] * w), int(start[1] * h))
            end_pt = (int(end[0] * w), int(end[1] * h))
            cv2.line(frame, start_pt, end_pt, (0, 255, 0), 2)
        
        # Draw key points
        key_indices = [1, 33, 263, 61, 291, 152]  # Nose, eyes, mouth, chin
        for idx in key_indices:
            pt = landmarks[idx]
            pt_px = (int(pt[0] * w), int(pt[1] * h))
            cv2.circle(frame, pt_px, 5, (255, 0, 255), -1)
        
        return frame

    def close(self) -> None:
        """Release MediaPipe resources."""
        self.face_mesh.close()


def create_face_tracker(config=None, smoothing_config=None) -> FaceTracker:
    """Factory function to create FaceTracker with config."""
    return FaceTracker(config, smoothing_config)