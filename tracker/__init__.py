"""
PIX 3D Tracking Realtime Tracker Package

Real-time webcam motion capture using MediaPipe Hands + Face Mesh.
"""

__version__ = "0.1.0"
__author__ = "Gowtham A (Pixar Prince Animation Studio)"

from .config import get_config, TrackerConfig, CameraConfig, UDPConfig, SmoothingConfig, MediaPipeConfig
from .hand_tracker import HandTracker, HandData, HandsResult, create_hand_tracker, HandLandmark
from .face_tracker import FaceTracker, FaceData, create_face_tracker
from .udp_sender import UDPSender, MotionPacket, HandPacket, FacePacket, create_udp_sender
from .smoothing import EMAFilter, OneEuroFilter, MultiEMAFilter, MultiOneEuroFilter, create_smoother

__all__ = [
    # Config
    'get_config',
    'TrackerConfig',
    'CameraConfig',
    'UDPConfig',
    'SmoothingConfig',
    'MediaPipeConfig',
    # Hand tracking
    'HandTracker',
    'HandData',
    'HandsResult',
    'create_hand_tracker',
    'HandLandmark',
    # Face tracking
    'FaceTracker',
    'FaceData',
    'create_face_tracker',
    # UDP
    'UDPSender',
    'MotionPacket',
    'HandPacket',
    'FacePacket',
    'create_udp_sender',
    # Smoothing
    'EMAFilter',
    'OneEuroFilter',
    'MultiEMAFilter',
    'MultiOneEuroFilter',
    'create_smoother',
]