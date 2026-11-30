#!/usr/bin/env python3
"""
PIX 3D Tracking Realtime Tracker - Main CLI Entry Point

Real-time webcam motion capture with MediaPipe Hands + Face Mesh.
Sends data via UDP to Blender add-on.
"""

import argparse
import sys
import time
import signal
import cv2
import numpy as np

from .config import get_config, update_from_cli, CameraConfig
from .hand_tracker import HandTracker, create_hand_tracker
from .face_tracker import FaceTracker, create_face_tracker
from .udp_sender import UDPSender, create_udp_sender


class TrackerApp:
    """Main tracker application."""
    
    def __init__(self, args):
        self.args = args
        self.config = get_config()
        update_from_cli(args)
        
        # Components
        self.cap = None
        self.hand_tracker = None
        self.face_tracker = None
        self.udp_sender = None
        self.running = False
        
        # FPS tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0.0
        
        # Signal handling for clean shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        print("\n[Tracker] Shutdown signal received...")
        self.running = False
    
    def initialize_camera(self) -> bool:
        """Initialize camera with fallback resolutions."""
        camera_config = self.config.camera
        
        # Try primary resolution first
        resolutions_to_try = [(camera_config.width, camera_config.height)] + camera_config.fallback_resolutions
        
        for width, height in resolutions_to_try:
            print(f"[Camera] Trying {width}x{height} @ {camera_config.fps}fps (index {camera_config.index})...")
            cap = cv2.VideoCapture(camera_config.index, cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY)
            
            if not cap.isOpened():
                cap.release()
                continue
            
            # Set properties
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, camera_config.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency
            
            # Verify actual settings
            actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = cap.get(cv2.CAP_PROP_FPS)
            
            print(f"[Camera] Actual: {actual_width}x{actual_height} @ {actual_fps:.1f}fps")
            
            # Test read
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"[Camera] Successfully initialized!")
                self.cap = cap
                # Update config with actual values
                camera_config.width = actual_width
                camera_config.height = actual_height
                return True
            
            cap.release()
        
        print("[Camera] ERROR: Could not initialize any resolution")
        return False
    
    def initialize_trackers(self) -> bool:
        """Initialize MediaPipe trackers."""
        try:
            print("[Tracker] Initializing MediaPipe Hands...")
            self.hand_tracker = create_hand_tracker(
                config=self.config.mediapipe,
                smoothing_config=self.config.smoothing,
            )
            
            print("[Tracker] Initializing MediaPipe Face Mesh...")
            self.face_tracker = create_face_tracker(
                config=self.config.mediapipe,
                smoothing_config=self.config.smoothing,
            )
            
            print("[Tracker] Trackers initialized successfully")
            return True
            
        except Exception as e:
            print(f"[Tracker] ERROR: Failed to initialize trackers: {e}")
            return False
    
    def initialize_udp(self) -> bool:
        """Initialize UDP sender."""
        try:
            print(f"[UDP] Connecting to {self.config.udp.host}:{self.config.udp.port}...")
            self.udp_sender = create_udp_sender(config=self.config.udp)
            return self.udp_sender.start()
        except Exception as e:
            print(f"[UDP] ERROR: Failed to initialize sender: {e}")
            return False
    
    def run(self) -> int:
        """Main tracking loop."""
        print("=" * 50)
        print("MotionBridge Tracker Starting...")
        print("=" * 50)
        
        # Initialize all components
        if not self.initialize_camera():
            return 1
        if not self.initialize_trackers():
            self.cleanup()
            return 1
        if not self.initialize_udp():
            self.cleanup()
            return 1
        
        self.running = True
        print("\n[Tracker] Running! Press 'q' in preview window or Ctrl+C to stop.")
        print("-" * 50)
        
        try:
            while self.running:
                loop_start = time.time()
                
                # Capture frame
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    print("[Tracker] Warning: Failed to read frame")
                    time.sleep(0.01)
                    continue
                
                timestamp = time.time()
                
                # Process hands
                hands_result = self.hand_tracker.process(frame, timestamp)
                
                # Process face
                face_data = self.face_tracker.process(frame, timestamp)
                
                # Send combined data via UDP
                self.udp_sender.send_combined(hands_result, face_data)
                
                # Update FPS
                self._update_fps()
                
                # Preview window
                if self.config.preview.enabled:
                    preview_frame = self._draw_preview(frame, hands_result, face_data)
                    cv2.imshow(self.config.preview.window_name, preview_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:  # q or ESC
                        break
                
                # Throttle to target FPS
                elapsed = time.time() - loop_start
                target_frame_time = 1.0 / self.config.camera.fps
                if elapsed < target_frame_time:
                    time.sleep(target_frame_time - elapsed)
                    
        except KeyboardInterrupt:
            print("\n[Tracker] Interrupted by user")
        except Exception as e:
            print(f"\n[Tracker] ERROR: {e}")
            import traceback
            traceback.print_exc()
            return 1
        finally:
            self.cleanup()
        
        return 0
    
    def _update_fps(self) -> None:
        """Update FPS counter."""
        self.fps_counter += 1
        now = time.time()
        if now - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter / (now - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = now
    
    def _draw_preview(self, frame: np.ndarray, hands_result, face_data) -> np.ndarray:
        """Draw tracking overlay on preview frame."""
        preview = frame.copy()
        h, w = preview.shape[:2]
        
        # Draw hands
        if self.config.preview.draw_landmarks and hands_result:
            preview = self.hand_tracker.draw_landmarks(preview, hands_result)
        
        # Draw face
        if self.config.preview.draw_face_mesh and face_data:
            preview = self.face_tracker.draw_landmarks(
                preview, face_data,
                draw_mesh=self.config.preview.draw_landmarks,
                draw_contours=self.config.preview.draw_connections,
            )
        
        # Draw HUD
        self._draw_hud(preview, hands_result, face_data)
        
        return preview
    
    def _draw_hud(self, frame: np.ndarray, hands_result, face_data) -> None:
        """Draw heads-up display info."""
        h, w = frame.shape[:2]
        
        # FPS
        cv2.putText(frame, f"FPS: {self.current_fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Resolution
        cv2.putText(frame, f"{w}x{h}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # UDP stats
        if self.udp_sender:
            stats = self.udp_sender.get_stats()
            cv2.putText(frame, f"UDP Sent: {stats['sent']} Dropped: {stats['dropped']}", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # Hand status
        y = 120
        if hands_result:
            if hands_result.left:
                cv2.putText(frame, f"Left Hand: {hands_result.left.confidence:.2f}", 
                           (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                y += 25
            if hands_result.right:
                cv2.putText(frame, f"Right Hand: {hands_result.right.confidence:.2f}", 
                           (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                y += 25
        else:
            cv2.putText(frame, "No hands detected", (10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            y += 25
        
        # Face status
        if face_data:
            cv2.putText(frame, f"Face: {face_data.confidence:.2f} | Pitch:{face_data.head_euler[0]:.2f} Yaw:{face_data.head_euler[1]:.2f} Roll:{face_data.head_euler[2]:.2f}",
                       (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        else:
            cv2.putText(frame, "No face detected", (10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    
    def cleanup(self) -> None:
        """Clean up all resources."""
        print("\n[Tracker] Cleaning up...")
        self.running = False
        
        if self.udp_sender:
            self.udp_sender.stop()
        
        if self.hand_tracker:
            self.hand_tracker.close()
        
        if self.face_tracker:
            self.face_tracker.close()
        
        if self.cap:
            self.cap.release()
        
        cv2.destroyAllWindows()
        print("[Tracker] Cleanup complete")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="PIX 3D Tracking Realtime Tracker - Real-time webcam motion capture",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    parser.add_argument(
        '--camera', '-c', type=int, default=None,
        help='Camera index (0, 1, 2...)'
    )
    parser.add_argument(
        '--width', '-w', type=int, default=None,
        help='Capture width'
    )
    parser.add_argument(
        '--height', type=int, default=None,
        help='Capture height'
    )
    parser.add_argument(
        '--preview', '-p', action='store_true',
        help='Show OpenCV preview window with landmark overlay'
    )
    parser.add_argument(
        '--no-smooth', action='store_true',
        help='Disable landmark smoothing'
    )
    parser.add_argument(
        '--udp-host', type=str, default=None,
        help='UDP destination host'
    )
    parser.add_argument(
        '--udp-port', type=int, default=None,
        help='UDP destination port'
    )
    parser.add_argument(
        '--version', action='version', version='PIX 3D Tracking Realtime Tracker 0.1.0'
    )
    
    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    args = parse_args()
    app = TrackerApp(args)
    return app.run()


if __name__ == '__main__':
    sys.exit(main())