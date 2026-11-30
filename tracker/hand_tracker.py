"""
MotionBridge Hand Tracker

MediaPipe Hands integration for 21 3D landmarks per hand detection.
Computes finger curl angles and wrist orientation for rig driving.

IMPORTANT: MediaPipe returns 21 COORDINATE LANDMARKS per hand, NOT 21 physical bones.
These landmarks are used to compute joint angles and orientations that drive
Blender rig bones via the rig_mapper.
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, List, Dict, Tuple
from dataclasses import dataclass, field
from enum import Enum

from .config import get_config, MediaPipeConfig
from .smoothing import MultiEMAFilter, MultiOneEuroFilter, create_smoother


class HandLandmark(Enum):
    """MediaPipe Hands 21 landmark indices."""
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


# Finger landmark chains for curl computation
FINGER_CHAINS = {
    'thumb': [HandLandmark.WRIST, HandLandmark.THUMB_CMC, HandLandmark.THUMB_MCP, 
              HandLandmark.THUMB_IP, HandLandmark.THUMB_TIP],
    'index': [HandLandmark.WRIST, HandLandmark.INDEX_MCP, HandLandmark.INDEX_PIP,
              HandLandmark.INDEX_DIP, HandLandmark.INDEX_TIP],
    'middle': [HandLandmark.WRIST, HandLandmark.MIDDLE_MCP, HandLandmark.MIDDLE_PIP,
               HandLandmark.MIDDLE_DIP, HandLandmark.MIDDLE_TIP],
    'ring': [HandLandmark.WRIST, HandLandmark.RING_MCP, HandLandmark.RING_PIP,
             HandLandmark.RING_DIP, HandLandmark.RING_TIP],
    'pinky': [HandLandmark.WRIST, HandLandmark.PINKY_MCP, HandLandmark.PINKY_PIP,
              HandLandmark.PINKY_DIP, HandLandmark.PINKY_TIP],
}

# Simplified finger chains (MCP->PIP->DIP->TIP) for curl angle
FINGER_JOINTS = {
    'thumb': [HandLandmark.THUMB_CMC, HandLandmark.THUMB_MCP, HandLandmark.THUMB_IP, HandLandmark.THUMB_TIP],
    'index': [HandLandmark.INDEX_MCP, HandLandmark.INDEX_PIP, HandLandmark.INDEX_DIP, HandLandmark.INDEX_TIP],
    'middle': [HandLandmark.MIDDLE_MCP, HandLandmark.MIDDLE_PIP, HandLandmark.MIDDLE_DIP, HandLandmark.MIDDLE_TIP],
    'ring': [HandLandmark.RING_MCP, HandLandmark.RING_PIP, HandLandmark.RING_DIP, HandLandmark.RING_TIP],
    'pinky': [HandLandmark.PINKY_MCP, HandLandmark.PINKY_PIP, HandLandmark.PINKY_DIP, HandLandmark.PINKY_TIP],
}

# Palm landmarks for wrist orientation
PALM_LANDMARKS = [
    HandLandmark.WRIST,
    HandLandmark.INDEX_MCP,
    HandLandmark.MIDDLE_MCP,
    HandLandmark.RING_MCP,
    HandLandmark.PINKY_MCP,
]


@dataclass
class HandData:
    """Processed hand tracking data for one hand."""
    landmarks: np.ndarray          # (21, 3) normalized coordinates [0,1]
    handedness: str                # "Left" or "Right"
    handedness_score: float        # Classification confidence
    curl_angles: np.ndarray        # (5,) finger curl angles in radians [thumb, index, middle, ring, pinky]
    wrist_quat: np.ndarray         # (4,) wrist orientation quaternion [x, y, z, w]
    confidence: float              # Overall detection confidence
    raw_landmarks: np.ndarray      # (21, 3) raw MediaPipe landmarks (for debugging)


@dataclass
class HandsResult:
    """Complete hands tracking result."""
    left: Optional[HandData] = None
    right: Optional[HandData] = None
    timestamp: float = 0.0


class HandTracker:
    """
    MediaPipe Hands tracker with landmark smoothing and feature extraction.
    
    Detects 21 3D landmarks per hand and computes:
    - Finger curl angles (MCP-PIP-DIP-TIP joint angles)
    - Wrist orientation (quaternion from palm plane)
    - Handedness classification (Left/Right)
    """
    
    def __init__(self, config: Optional[MediaPipeConfig] = None, smoothing_config=None):
        self.config = config or get_config().mediapipe
        self.smoothing_config = smoothing_config or get_config().smoothing
        
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=self.config.max_num_hands,
            model_complexity=self.config.model_complexity,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        
        # Drawing utilities
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Smoothers for landmarks (21 per hand * 2 hands = 42)
        self.landmark_smoother = create_smoother(self.smoothing_config)
        self._landmark_smoother_initialized = False
        
        # Smoothers for curl angles (5 per hand * 2 = 10)
        self.curl_smoother = create_smoother(self.smoothing_config)
        
        # Smoothers for wrist quaternions (2 hands)
        self.wrist_smoother_left = create_smoother(self.smoothing_config)
        self.wrist_smoother_right = create_smoother(self.smoothing_config)
        
        # Hand connections for drawing
        self.hand_connections = self.mp_hands.HAND_CONNECTIONS

    def process(self, frame: np.ndarray, timestamp: float) -> HandsResult:
        """
        Process a frame and return hand tracking data.
        
        Args:
            frame: BGR image from OpenCV (H, W, 3)
            timestamp: Current timestamp in seconds
            
        Returns:
            HandsResult with left/right hand data
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        
        # Process with MediaPipe
        results = self.hands.process(rgb_frame)
        
        hands_result = HandsResult(timestamp=timestamp)
        
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                # Extract handedness
                hand_label = handedness.classification[0].label  # "Left" or "Right"
                hand_score = handedness.classification[0].score
                
                # Convert landmarks to numpy array (21, 3)
                raw_landmarks = np.array([
                    [lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark
                ], dtype=np.float32)
                
                # Apply landmark smoothing
                smoothed_landmarks = self._smooth_landmarks(raw_landmarks, hand_label)
                
                # Compute finger curl angles
                curl_angles = self._compute_finger_curls(smoothed_landmarks)
                curl_angles = self._smooth_curls(curl_angles, hand_label)
                
                # Compute wrist orientation quaternion
                wrist_quat = self._compute_wrist_orientation(smoothed_landmarks)
                wrist_quat = self._smooth_wrist(wrist_quat, hand_label)
                
                # Overall confidence
                confidence = hand_score * 0.5 + 0.5  # Combine with base confidence
                
                hand_data = HandData(
                    landmarks=smoothed_landmarks,
                    handedness=hand_label,
                    handedness_score=hand_score,
                    curl_angles=curl_angles,
                    wrist_quat=wrist_quat,
                    confidence=confidence,
                    raw_landmarks=raw_landmarks,
                )
                
                if hand_label == "Left":
                    hands_result.left = hand_data
                else:
                    hands_result.right = hand_data
        
        return hands_result

    def _smooth_landmarks(self, landmarks: np.ndarray, hand_label: str) -> np.ndarray:
        """Apply smoothing to hand landmarks."""
        # Reinitialize smoother if needed (42 landmarks total for 2 hands)
        if not self._landmark_smoother_initialized:
            self.landmark_smoother = MultiEMAFilter(
                num_elements=42, element_shape=(3,), alpha=self.smoothing_config.alpha
            )
            self._landmark_smoother_initialized = True
        
        # Determine offset (0 for left, 21 for right)
        offset = 0 if hand_label == "Left" else 21
        
        # Update smoother for this hand's landmarks
        all_smoothed = self.landmark_smoother.update(
            np.vstack([np.zeros((21, 3)), landmarks]) if offset == 21 
            else np.vstack([landmarks, np.zeros((21, 3))])
        )
        
        return all_smoothed[offset:offset+21]

    def _smooth_curls(self, curl_angles: np.ndarray, hand_label: str) -> np.ndarray:
        """Apply smoothing to finger curl angles."""
        # Simple EMA for curl angles (5 per hand)
        if not hasattr(self, '_prev_curls'):
            self._prev_curls = {'Left': None, 'Right': None}
        
        alpha = self.smoothing_config.alpha
        prev = self._prev_curls[hand_label]
        
        if prev is None:
            smoothed = curl_angles
        else:
            smoothed = alpha * curl_angles + (1 - alpha) * prev
        
        self._prev_curls[hand_label] = smoothed
        return smoothed

    def _smooth_wrist(self, wrist_quat: np.ndarray, hand_label: str) -> np.ndarray:
        """Apply smoothing to wrist quaternion using SLERP."""
        if not hasattr(self, '_prev_wrist'):
            self._prev_wrist = {'Left': None, 'Right': None}
        
        prev = self._prev_wrist[hand_label]
        alpha = self.smoothing_config.alpha
        
        if prev is None:
            smoothed = wrist_quat
        else:
            # Simple quaternion interpolation (not full SLERP for performance)
            # For small angles, linear interpolation + normalization is fine
            dot = np.dot(prev, wrist_quat)
            if dot < 0:
                wrist_quat = -wrist_quat
                dot = -dot
            smoothed = (1 - alpha) * prev + alpha * wrist_quat
            smoothed = smoothed / (np.linalg.norm(smoothed) + 1e-8)
        
        self._prev_wrist[hand_label] = smoothed
        return smoothed

    def _compute_finger_curls(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Compute finger curl angles from landmarks.
        
        Returns array of 5 angles (radians): [thumb, index, middle, ring, pinky]
        Each angle represents the average joint flexion for that finger.
        """
        curls = np.zeros(5, dtype=np.float32)
        
        finger_names = ['thumb', 'index', 'middle', 'ring', 'pinky']
        
        for i, finger in enumerate(finger_names):
            joints = FINGER_JOINTS[finger]
            if finger == 'thumb':
                # Thumb has 3 joints (CMC, MCP, IP, TIP) - compute angle at MCP and IP
                # Use vectors: CMC->MCP and MCP->IP for first angle, MCP->IP and IP->TIP for second
                v1 = landmarks[joints[1].value] - landmarks[joints[0].value]  # CMC->MCP
                v2 = landmarks[joints[2].value] - landmarks[joints[1].value]  # MCP->IP
                v3 = landmarks[joints[3].value] - landmarks[joints[2].value]  # IP->TIP
                
                angle1 = self._angle_between(v1, v2)
                angle2 = self._angle_between(v2, v3)
                curls[i] = (angle1 + angle2) / 2.0
            else:
                # Other fingers: MCP, PIP, DIP, TIP - compute angles at PIP and DIP
                v1 = landmarks[joints[1].value] - landmarks[joints[0].value]  # MCP->PIP
                v2 = landmarks[joints[2].value] - landmarks[joints[1].value]  # PIP->DIP
                v3 = landmarks[joints[3].value] - landmarks[joints[2].value]  # DIP->TIP
                
                angle1 = self._angle_between(v1, v2)
                angle2 = self._angle_between(v2, v3)
                curls[i] = (angle1 + angle2) / 2.0
        
        return curls

    def _compute_wrist_orientation(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Compute wrist orientation quaternion from palm landmarks.
        
        Uses palm plane (wrist + 4 MCPs) to define coordinate frame:
        - Origin: wrist
        - X: toward index MCP
        - Y: toward pinky MCP (approx)
        - Z: palm normal (cross product)
        
        Returns quaternion [x, y, z, w]
        """
        wrist = landmarks[HandLandmark.WRIST.value]
        index_mcp = landmarks[HandLandmark.INDEX_MCP.value]
        middle_mcp = landmarks[HandLandmark.MIDDLE_MCP.value]
        ring_mcp = landmarks[HandLandmark.RING_MCP.value]
        pinky_mcp = landmarks[HandLandmark.PINKY_MCP.value]
        
        # Palm normal (pointing out of palm)
        v1 = index_mcp - wrist
        v2 = pinky_mcp - wrist
        normal = np.cross(v1, v2)
        normal = normal / (np.linalg.norm(normal) + 1e-8)
        
        # Forward direction (along middle finger)
        forward = middle_mcp - wrist
        forward = forward / (np.linalg.norm(forward) + 1e-8)
        
        # Right direction (perpendicular to forward and normal)
        right = np.cross(normal, forward)
        right = right / (np.linalg.norm(right) + 1e-8)
        
        # Recompute normal to ensure orthogonality
        normal = np.cross(forward, right)
        
        # Build rotation matrix
        rot_matrix = np.column_stack([right, normal, forward])  # [R, N, F]
        
        # Convert to quaternion
        return self._rotation_matrix_to_quaternion(rot_matrix)

    def _angle_between(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Compute angle between two vectors in radians."""
        v1_norm = v1 / (np.linalg.norm(v1) + 1e-8)
        v2_norm = v2 / (np.linalg.norm(v2) + 1e-8)
        dot = np.clip(np.dot(v1_norm, v2_norm), -1.0, 1.0)
        return float(np.arccos(dot))

    def _rotation_matrix_to_quaternion(self, R: np.ndarray) -> np.ndarray:
        """Convert 3x3 rotation matrix to quaternion [x, y, z, w]."""
        trace = np.trace(R)
        
        if trace > 0:
            s = np.sqrt(trace + 1.0) * 2
            w = 0.25 * s
            x = (R[2, 1] - R[1, 2]) / s
            y = (R[0, 2] - R[2, 0]) / s
            z = (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
        
        return np.array([x, y, z, w], dtype=np.float32)

    def draw_landmarks(self, frame: np.ndarray, hands_result: HandsResult) -> np.ndarray:
        """Draw hand landmarks and connections on frame."""
        if hands_result.left and hands_result.left.raw_landmarks is not None:
            self._draw_hand(frame, hands_result.left.raw_landmarks, (0, 255, 0))
        if hands_result.right and hands_result.right.raw_landmarks is not None:
            self._draw_hand(frame, hands_result.right.raw_landmarks, (255, 0, 0))
        return frame

    def _draw_hand(self, frame: np.ndarray, landmarks: np.ndarray, color: tuple) -> None:
        """Draw single hand landmarks and connections."""
        h, w = frame.shape[:2]
        
        # Draw connections
        for connection in self.hand_connections:
            start_idx, end_idx = connection
            start = landmarks[start_idx]
            end = landmarks[end_idx]
            
            # Convert normalized to pixel coordinates
            start_pt = (int(start[0] * w), int(start[1] * h))
            end_pt = (int(end[0] * w), int(end[1] * h))
            
            cv2.line(frame, start_pt, end_pt, color, 2)
        
        # Draw landmarks
        for i, lm in enumerate(landmarks):
            pt = (int(lm[0] * w), int(lm[1] * h))
            cv2.circle(frame, pt, 4, color, -1)
            # Draw index number for debugging
            cv2.putText(frame, str(i), (pt[0] + 5, pt[1] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

    def close(self) -> None:
        """Release MediaPipe resources."""
        self.hands.close()


def create_hand_tracker(config=None, smoothing_config=None) -> HandTracker:
    """Factory function to create HandTracker with config."""
    return HandTracker(config, smoothing_config)