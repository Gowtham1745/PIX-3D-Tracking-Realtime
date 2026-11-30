"""
MotionBridge Tracker Configuration

Central configuration for camera, UDP, smoothing, and MediaPipe settings.
Values can be overridden via environment variables (.env) or CLI arguments.
"""

import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

# Load .env file if present
load_dotenv()


@dataclass
class CameraConfig:
    """Camera acquisition settings."""
    index: int = int(os.getenv("CAMERA_INDEX", "0"))
    width: int = int(os.getenv("CAMERA_WIDTH", "3840"))
    height: int = int(os.getenv("CAMERA_HEIGHT", "2160"))
    fps: int = int(os.getenv("CAMERA_FPS", "30"))
    # Fallback resolutions if 4K not supported
    fallback_resolutions: list[tuple[int, int]] = field(default_factory=lambda: [
        (1920, 1080),
        (1280, 720),
        (640, 480),
    ])


@dataclass
class UDPConfig:
    """UDP transport settings."""
    host: str = os.getenv("UDP_HOST", "127.0.0.1")
    port: int = int(os.getenv("UDP_PORT", "5005"))


@dataclass
class SmoothingConfig:
    """Landmark/blendshape smoothing settings."""
    alpha: float = float(os.getenv("SMOOTHING_ALPHA", "0.3"))  # EMA factor (0-1)
    use_one_euro: bool = os.getenv("USE_ONE_EURO", "false").lower() == "true"
    # One-Euro params (if enabled)
    min_cutoff: float = 1.0
    beta: float = 0.01
    d_cutoff: float = 1.0


@dataclass
class MediaPipeConfig:
    """MediaPipe detection/tracking thresholds."""
    min_detection_confidence: float = float(os.getenv("MIN_DETECTION_CONFIDENCE", "0.5"))
    min_tracking_confidence: float = float(os.getenv("MIN_TRACKING_CONFIDENCE", "0.5"))
    max_num_hands: int = 2
    model_complexity: int = 1  # 0=lite, 1=full, 2=heavy


@dataclass
class PreviewConfig:
    """OpenCV preview window settings."""
    enabled: bool = False
    window_name: str = "MotionBridge Preview"
    draw_landmarks: bool = True
    draw_connections: bool = True
    draw_handedness: bool = True
    draw_face_mesh: bool = True
    max_fps: int = 30


@dataclass
class TrackerConfig:
    """Complete tracker configuration."""
    camera: CameraConfig = field(default_factory=CameraConfig)
    udp: UDPConfig = field(default_factory=UDPConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    mediapipe: MediaPipeConfig = field(default_factory=MediaPipeConfig)
    preview: PreviewConfig = field(default_factory=PreviewConfig)

    # Runtime state (not persisted)
    _camera_cap: Optional[object] = field(default=None, repr=False, init=False)


# Global config instance
CONFIG = TrackerConfig()


def get_config() -> TrackerConfig:
    """Get the global tracker configuration."""
    return CONFIG


def update_from_cli(args) -> None:
    """Update config from parsed CLI arguments."""
    if hasattr(args, 'camera') and args.camera is not None:
        CONFIG.camera.index = args.camera
    if hasattr(args, 'width') and args.width is not None:
        CONFIG.camera.width = args.width
    if hasattr(args, 'height') and args.height is not None:
        CONFIG.camera.height = args.height
    if hasattr(args, 'preview') and args.preview:
        CONFIG.preview.enabled = True
    if hasattr(args, 'no_smooth') and args.no_smooth:
        CONFIG.smoothing.alpha = 1.0  # Disable smoothing
    if hasattr(args, 'udp_host') and args.udp_host:
        CONFIG.udp.host = args.udp_host
    if hasattr(args, 'udp_port') and args.udp_port:
        CONFIG.udp.port = args.udp_port