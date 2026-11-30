"""
MotionBridge UDP Sender

Non-blocking UDP JSON packet sender for real-time motion data transmission.
Fire-and-forget design with minimal overhead.
"""

import socket
import json
import time
import threading
from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict
import numpy as np

from .config import get_config, UDPConfig
from .hand_tracker import HandsResult, HandData
from .face_tracker import FaceData


@dataclass
class HandPacket:
    """Serializable hand data for UDP transmission."""
    landmarks: list  # 21 x [x, y, z]
    curl: list       # 5 finger curl angles (radians)
    wrist_quat: list # [x, y, z, w]
    confidence: float


@dataclass
class FacePacket:
    """Serializable face data for UDP transmission."""
    blendshapes: Dict[str, float]
    head_euler: list  # [pitch, yaw, roll]
    head_quat: list   # [x, y, z, w]
    confidence: float


@dataclass
class MotionPacket:
    """Complete motion data packet for UDP transmission."""
    timestamp: float
    hands: Dict[str, Optional[HandPacket]]
    face: Optional[FacePacket]


class UDPSender:
    """
    Non-blocking UDP sender for motion data.
    
    Uses a background thread for sending to avoid blocking the main tracking loop.
    Fire-and-forget: packets are dropped if the send buffer is full.
    """
    
    def __init__(self, config: Optional[UDPConfig] = None):
        self.config = config or get_config().udp
        self._socket: Optional[socket.socket] = None
        self._running = False
        self._send_thread: Optional[threading.Thread] = None
        self._queue: list = []
        self._queue_lock = threading.Lock()
        self._max_queue_size = 10  # Drop oldest if queue full
        self._stats = {
            'sent': 0,
            'dropped': 0,
            'errors': 0,
            'last_send_time': 0.0,
        }
        
    def start(self) -> bool:
        """Initialize UDP socket and start send thread."""
        try:
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._socket.setblocking(False)
            # Set send buffer size
            self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
            
            self._running = True
            self._send_thread = threading.Thread(target=self._send_loop, daemon=True)
            self._send_thread.start()
            
            print(f"[UDP] Sender started on {self.config.host}:{self.config.port}")
            return True
            
        except Exception as e:
            print(f"[UDP] Failed to start sender: {e}")
            self._socket = None
            return False
    
    def stop(self) -> None:
        """Stop sender and close socket."""
        self._running = False
        if self._send_thread:
            self._send_thread.join(timeout=1.0)
        if self._socket:
            self._socket.close()
            self._socket = None
        print("[UDP] Sender stopped")
    
    def send_hands(self, hands_result: HandsResult) -> None:
        """Queue hand data for sending."""
        if not hands_result:
            return
        
        hands_dict = {}
        
        if hands_result.left:
            hands_dict['left'] = self._hand_data_to_packet(hands_result.left)
        else:
            hands_dict['left'] = None
            
        if hands_result.right:
            hands_dict['right'] = self._hand_data_to_packet(hands_result.right)
        else:
            hands_dict['right'] = None
        
        packet = MotionPacket(
            timestamp=hands_result.timestamp,
            hands=hands_dict,
            face=None,  # Face sent separately or combined
        )
        
        self._enqueue(packet)
    
    def send_face(self, face_data: FaceData) -> None:
        """Queue face data for sending."""
        if not face_data:
            return
        
        face_packet = FacePacket(
            blendshapes=face_data.blendshapes,
            head_euler=face_data.head_euler.tolist(),
            head_quat=face_data.head_quat.tolist(),
            confidence=face_data.confidence,
        )
        
        packet = MotionPacket(
            timestamp=face_data.timestamp,
            hands={'left': None, 'right': None},
            face=face_packet,
        )
        
        self._enqueue(packet)
    
    def send_combined(self, hands_result: HandsResult, face_data: FaceData) -> None:
        """Queue combined hand + face data in single packet."""
        hands_dict = {}
        
        if hands_result and hands_result.left:
            hands_dict['left'] = self._hand_data_to_packet(hands_result.left)
        else:
            hands_dict['left'] = None
            
        if hands_result and hands_result.right:
            hands_dict['right'] = self._hand_data_to_packet(hands_result.right)
        else:
            hands_dict['right'] = None
        
        face_packet = None
        if face_data:
            face_packet = FacePacket(
                blendshapes=face_data.blendshapes,
                head_euler=face_data.head_euler.tolist(),
                head_quat=face_data.head_quat.tolist(),
                confidence=face_data.confidence,
            )
        
        packet = MotionPacket(
            timestamp=time.time(),
            hands=hands_dict,
            face=face_packet,
        )
        
        self._enqueue(packet)
    
    def _hand_data_to_packet(self, hand_data: HandData) -> HandPacket:
        """Convert HandData to serializable HandPacket."""
        return HandPacket(
            landmarks=hand_data.landmarks.tolist(),
            curl=hand_data.curl_angles.tolist(),
            wrist_quat=hand_data.wrist_quat.tolist(),
            confidence=hand_data.confidence,
        )
    
    def _enqueue(self, packet: MotionPacket) -> None:
        """Add packet to send queue (thread-safe)."""
        with self._queue_lock:
            if len(self._queue) >= self._max_queue_size:
                self._queue.pop(0)  # Drop oldest
                self._stats['dropped'] += 1
            self._queue.append(packet)
    
    def _send_loop(self) -> None:
        """Background thread: send queued packets."""
        while self._running:
            packet = None
            with self._queue_lock:
                if self._queue:
                    packet = self._queue.pop(0)
            
            if packet:
                self._send_packet(packet)
            else:
                # Small sleep to avoid busy-waiting
                time.sleep(0.001)
    
    def _send_packet(self, packet: MotionPacket) -> None:
        """Serialize and send a single packet."""
        if not self._socket:
            return
        
        try:
            # Convert to dict for JSON serialization
            data = self._packet_to_dict(packet)
            json_bytes = json.dumps(data, separators=(',', ':')).encode('utf-8')
            
            # Send (non-blocking)
            self._socket.sendto(json_bytes, (self.config.host, self.config.port))
            
            self._stats['sent'] += 1
            self._stats['last_send_time'] = time.time()
            
        except BlockingIOError:
            # Send buffer full - drop packet
            self._stats['dropped'] += 1
        except Exception as e:
            self._stats['errors'] += 1
            if self._stats['errors'] <= 5:  # Limit error spam
                print(f"[UDP] Send error: {e}")
    
    def _packet_to_dict(self, packet: MotionPacket) -> Dict[str, Any]:
        """Convert MotionPacket to dictionary for JSON serialization."""
        hands_dict = {}
        
        if packet.hands.get('left'):
            hands_dict['left'] = asdict(packet.hands['left'])
        else:
            hands_dict['left'] = None
            
        if packet.hands.get('right'):
            hands_dict['right'] = asdict(packet.hands['right'])
        else:
            hands_dict['right'] = None
        
        face_dict = None
        if packet.face:
            face_dict = asdict(packet.face)
        
        return {
            'timestamp': packet.timestamp,
            'hands': hands_dict,
            'face': face_dict,
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get sender statistics."""
        return self._stats.copy()
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


def create_udp_sender(config=None) -> UDPSender:
    """Factory function to create UDPSender with config."""
    return UDPSender(config)