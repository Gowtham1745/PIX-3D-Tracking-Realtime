"""
PIX 3D Tracking Realtime Blender Add-on

Real-time motion capture data receiver for Blender 4.2.2 LTS.
Receives UDP packets from PIX 3D Tracking Realtime tracker and drives rig/shape keys.
"""

bl_info = {
    "name": "PIX 3D Tracking Realtime",
    "author": "Gowtham A (Pixar Prince Animation Studio)",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "View3D > N-Panel > PIX 3D Tracking",
    "description": "Real-time webcam motion capture receiver for Blender - PIX 3D Tracking Realtime",
    "warning": "Requires PIX 3D Tracking Realtime tracker running (Python + MediaPipe)",
    "doc_url": "https://github.com/Gowtham1745/PIX-3D-Tracking-Realtime",
    "category": "Animation",
}

import bpy
import socket
import json
import threading
import time
from bpy.props import (
    StringProperty, BoolProperty, IntProperty, FloatProperty,
    PointerProperty, EnumProperty, CollectionProperty
)
from bpy.types import Panel, Operator, PropertyGroup, Object

from .rig_mapper import RigMapper, get_rig_mapper, parse_udp_packet


# -----------------------------------------------------------------------------
# Property Groups
# -----------------------------------------------------------------------------

class MotionBridgeSettings(PropertyGroup):
    """Add-on settings stored in scene."""
    
    # Network
    udp_host: StringProperty(
        name="UDP Host",
        description="IP address to listen on (usually 127.0.0.1)",
        default="127.0.0.1",
    )
    
    udp_port: IntProperty(
        name="UDP Port",
        description="UDP port for receiving motion data",
        default=5005,
        min=1024,
        max=65535,
    )
    
    # Target objects
    armature_object: PointerProperty(
        name="Armature",
        description="Character armature for hand tracking",
        type=Object,
        poll=lambda self, obj: obj.type == 'ARMATURE',
    )
    
    mesh_object: PointerProperty(
        name="Face Mesh",
        description="Mesh with shape keys for face tracking",
        type=Object,
        poll=lambda self, obj: obj.type == 'MESH',
    )
    
    # Hand bone prefixes
    left_hand_prefix: StringProperty(
        name="Left Hand Prefix",
        description="Bone name prefix for left hand (e.g., 'hand.L.')",
        default="hand.L.",
    )
    
    right_hand_prefix: StringProperty(
        name="Right Hand Prefix",
        description="Bone name prefix for right hand (e.g., 'hand.R.')",
        default="hand.R.",
    )
    
    # Smoothing
    interpolation_factor: FloatProperty(
        name="Interpolation",
        description="Smoothing factor for incoming data (0=instant, 1=hold)",
        default=0.3,
        min=0.0,
        max=1.0,
    )
    
    # Runtime state
    is_streaming: BoolProperty(
        name="Streaming",
        description="Whether UDP receiver is active",
        default=False,
        options={'HIDDEN'},
    )
    
    # Stats
    packets_received: IntProperty(default=0, options={'HIDDEN'})
    last_packet_time: FloatProperty(default=0.0, options={'HIDDEN'})
    connection_status: StringProperty(default="Disconnected", options={'HIDDEN'})


# -----------------------------------------------------------------------------
# UDP Receiver Thread
# -----------------------------------------------------------------------------

class UDPReceiver:
    """Non-blocking UDP receiver running in background thread."""
    
    def __init__(self):
        self.socket = None
        self.thread = None
        self.running = False
        self.host = "127.0.0.1"
        self.port = 5005
        self.callback = None
        self._buffer = []
        self._buffer_lock = threading.Lock()
        self._max_buffer = 5
    
    def start(self, host: str, port: int, callback) -> bool:
        """Start receiver thread."""
        if self.running:
            return True
        
        self.host = host
        self.port = port
        self.callback = callback
        
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
            self.socket.bind((host, port))
            self.socket.setblocking(False)
        except Exception as e:
            print(f"[MotionBridge] Failed to bind UDP socket: {e}")
            if self.socket:
                self.socket.close()
                self.socket = None
            return False
        
        self.running = True
        self.thread = threading.Thread(target=self._receive_loop, daemon=True)
        self.thread.start()
        print(f"[MotionBridge] UDP receiver started on {host}:{port}")
        return True
    
    def stop(self) -> None:
        """Stop receiver thread."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if self.socket:
            self.socket.close()
            self.socket = None
        print("[MotionBridge] UDP receiver stopped")
    
    def _receive_loop(self) -> None:
        """Background thread: receive UDP packets."""
        while self.running:
            try:
                data, addr = self.socket.recvfrom(65536)
                if data:
                    try:
                        json_str = data.decode('utf-8')
                        with self._buffer_lock:
                            if len(self._buffer) >= self._max_buffer:
                                self._buffer.pop(0)
                            self._buffer.append(json_str)
                    except UnicodeDecodeError:
                        pass
            except BlockingIOError:
                time.sleep(0.001)  # Small sleep to avoid busy-wait
            except Exception as e:
                if self.running:
                    print(f"[MotionBridge] Receive error: {e}")
                time.sleep(0.01)
    
    def get_latest_packet(self) -> str | None:
        """Get and remove latest packet from buffer."""
        with self._buffer_lock:
            if self._buffer:
                # Motion capture is real-time: discard stale packets and apply
                # only the newest frame to avoid building animation latency.
                latest = self._buffer[-1]
                self._buffer.clear()
                return latest
        return None


# Global receiver instance
_receiver: UDPReceiver | None = None
_timer_registered = False


# -----------------------------------------------------------------------------
# Timer Callback (runs in Blender main thread)
# -----------------------------------------------------------------------------

def udp_timer_callback():
    """Timer callback for processing UDP packets (runs in main thread)."""
    global _receiver
    
    if not _receiver or not _receiver.running:
        return 0.016  # ~60fps
    
    # Get latest packet
    json_str = _receiver.get_latest_packet()
    if not json_str:
        return 0.016
    
    # Parse packet
    hands_data, face_data = parse_udp_packet(json_str)
    
    if hands_data is None and face_data is None:
        return 0.016
    
    # Get mapper and settings
    mapper = get_rig_mapper()
    settings = bpy.context.scene.motionbridge
    
    # Update mapper configuration
    mapper.set_hand_prefixes(settings.left_hand_prefix, settings.right_hand_prefix)
    
    # Apply hand data
    if hands_data:
        if hands_data.get('left'):
            mapper.apply_hand_data(hands_data['left'], is_left=True)
        if hands_data.get('right'):
            mapper.apply_hand_data(hands_data['right'], is_left=False)
    
    # Apply face data
    if face_data:
        mapper.apply_face_data(face_data)
    
    # Update stats
    settings.packets_received += 1
    settings.last_packet_time = time.time()
    settings.connection_status = "Connected"
    
    # Redraw viewport
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
    
    return 0.016  # Continue timer at ~60fps


def start_timer():
    """Register the timer callback."""
    global _timer_registered
    if not _timer_registered:
        bpy.app.timers.register(udp_timer_callback, persistent=True)
        _timer_registered = True


def stop_timer():
    """Unregister the timer callback."""
    global _timer_registered
    if _timer_registered:
        try:
            bpy.app.timers.unregister(udp_timer_callback)
        except ValueError:
            pass
        _timer_registered = False


# -----------------------------------------------------------------------------
# Operators
# -----------------------------------------------------------------------------

class MOTIONBRIDGE_OT_StartStreaming(Operator):
    """Start receiving motion data via UDP."""
    bl_idname = "motionbridge.start_streaming"
    bl_label = "Start Streaming"
    bl_description = "Start UDP receiver for motion capture data"
    bl_options = {'REGISTER', 'UNDO'}
    
    def execute(self, context):
        global _receiver
        
        settings = context.scene.motionbridge
        
        # Validate setup
        mapper = get_rig_mapper()
        mapper.set_armature(settings.armature_object)
        mapper.set_mesh(settings.mesh_object)
        mapper.set_hand_prefixes(settings.left_hand_prefix, settings.right_hand_prefix)
        
        valid, warnings = mapper.validate_setup()
        for w in warnings:
            self.report({'WARNING'}, w)
        
        if not settings.armature_object and not settings.mesh_object:
            self.report({'ERROR'}, "No armature or mesh object selected")
            return {'CANCELLED'}
        
        # Start UDP receiver
        _receiver = UDPReceiver()
        if _receiver.start(settings.udp_host, settings.udp_port, None):
            settings.is_streaming = True
            settings.connection_status = "Connecting..."
            settings.packets_received = 0
            start_timer()
            self.report({'INFO'}, f"MotionBridge streaming started on {settings.udp_host}:{settings.udp_port}")
        else:
            self.report({'ERROR'}, "Failed to start UDP receiver (port in use?)")
            return {'CANCELLED'}
        
        return {'FINISHED'}


class MOTIONBRIDGE_OT_StopStreaming(Operator):
    """Stop receiving motion data."""
    bl_idname = "motionbridge.stop_streaming"
    bl_label = "Stop Streaming"
    bl_description = "Stop UDP receiver"
    bl_options = {'REGISTER', 'UNDO'}
    
    def execute(self, context):
        global _receiver
        
        settings = context.scene.motionbridge
        
        if _receiver:
            _receiver.stop()
            _receiver = None
        
        stop_timer()
        settings.is_streaming = False
        settings.connection_status = "Disconnected"
        
        self.report({'INFO'}, "MotionBridge streaming stopped")
        return {'FINISHED'}


class MOTIONBRIDGE_OT_TestConnection(Operator):
    """Test connection by sending a dummy packet."""
    bl_idname = "motionbridge.test_connection"
    bl_label = "Test Connection"
    bl_description = "Send a test packet to verify UDP path"
    bl_options = {'REGISTER'}
    
    def execute(self, context):
        import socket
        import json
        import time
        
        settings = context.scene.motionbridge
        
        # Create test packet
        test_packet = {
            "timestamp": time.time(),
            "hands": {
                "left": {
                    "landmarks": [[0.5, 0.5, 0.0]] * 21,
                    "curl": [0.0, 0.5, 0.0, 0.0, 0.0],
                    "wrist_quat": [0.0, 0.0, 0.0, 1.0],
                    "confidence": 1.0
                },
                "right": None
            },
            "face": {
                "blendshapes": {"jawOpen": 0.5, "eyeBlinkLeft": 0.0},
                "head_euler": [0.0, 0.0, 0.0],
                "head_quat": [0.0, 0.0, 0.0, 1.0],
                "confidence": 1.0
            }
        }
        
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.sendto(json.dumps(test_packet).encode(), (settings.udp_host, settings.udp_port))
            sock.close()
            self.report({'INFO'}, f"Test packet sent to {settings.udp_host}:{settings.udp_port}")
        except Exception as e:
            self.report({'ERROR'}, f"Test failed: {e}")
            return {'CANCELLED'}
        
        return {'FINISHED'}


class MOTIONBRIDGE_OT_ValidateRig(Operator):
    """Validate current rig setup."""
    bl_idname = "motionbridge.validate_rig"
    bl_label = "Validate Rig"
    bl_description = "Check armature and mesh for required bones/shape keys"
    bl_options = {'REGISTER'}
    
    def execute(self, context):
        settings = context.scene.motionbridge
        mapper = get_rig_mapper()
        mapper.set_armature(settings.armature_object)
        mapper.set_mesh(settings.mesh_object)
        mapper.set_hand_prefixes(settings.left_hand_prefix, settings.right_hand_prefix)
        
        valid, warnings = mapper.validate_setup()
        
        if valid:
            self.report({'INFO'}, "Rig validation passed!")
        else:
            for w in warnings:
                self.report({'WARNING'}, w)
            self.report({'ERROR'}, f"Validation failed with {len(warnings)} warnings")
        
        return {'FINISHED'}


# -----------------------------------------------------------------------------
# UI Panel
# -----------------------------------------------------------------------------

class MOTIONBRIDGE_PT_MainPanel(Panel):
    """Main PIX 3D Tracking panel in 3D Viewport N-panel."""
    bl_label = "PIX 3D Tracking Realtime"
    bl_idname = "PIX3DTRACKING_PT_MainPanel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'PIX 3D Tracking'
    bl_options = {'DEFAULT_CLOSED'}
    
    def draw(self, context):
        layout = self.layout
        settings = context.scene.motionbridge
        
        # Connection Status
        box = layout.box()
        row = box.row()
        row.label(text="Connection Status:", icon='INFO')
        row = box.row()
        if settings.is_streaming:
            row.label(text=settings.connection_status, icon='LINKED')
            row = box.row()
            row.label(text=f"Packets: {settings.packets_received}")
        else:
            row.label(text=settings.connection_status, icon='UNLINKED')
        
        # Network Settings
        box = layout.box()
        box.label(text="Network", icon='NETWORK_DRIVE')
        row = box.row()
        row.prop(settings, "udp_host")
        row = box.row()
        row.prop(settings, "udp_port")
        
        # Target Objects
        box = layout.box()
        box.label(text="Target Objects", icon='OBJECT_DATA')
        row = box.row()
        row.prop(settings, "armature_object")
        row = box.row()
        row.prop(settings, "mesh_object")
        
        # Hand Bone Prefixes
        box = layout.box()
        box.label(text="Hand Bone Prefixes", icon='BONE_DATA')
        row = box.row()
        row.prop(settings, "left_hand_prefix")
        row = box.row()
        row.prop(settings, "right_hand_prefix")
        
        # Smoothing
        box = layout.box()
        box.label(text="Smoothing", icon='MOD_SMOOTH')
        row = box.row()
        row.prop(settings, "interpolation_factor")
        
        # Controls
        box = layout.box()
        box.label(text="Controls", icon='PLAY')
        row = box.row(align=True)
        if not settings.is_streaming:
            row.operator("motionbridge.start_streaming", icon='PLAY', text="Start Streaming")
        else:
            row.operator("motionbridge.stop_streaming", icon='PAUSE', text="Stop Streaming")
        
        row = box.row(align=True)
        row.operator("motionbridge.test_connection", icon='LINKED', text="Test Connection")
        row.operator("motionbridge.validate_rig", icon='CHECKMARK', text="Validate Rig")
        
        # Help/Info
        box = layout.box()
        box.label(text="Info", icon='HELP')
        row = box.row()
        row.scale_y = 0.8
        row.label(text="1. Start tracker: python -m tracker.run_tracker --preview")
        row = box.row()
        row.scale_y = 0.8
        row.label(text="2. Select Armature & Mesh in Blender")
        row = box.row()
        row.scale_y = 0.8
        row.label(text="3. Click 'Start Streaming'")
        row = box.row()
        row.scale_y = 0.8
        row.label(text="4. Move naturally - character follows!")
        row = box.row()
        row.scale_y = 0.8
        row.label(text="Developed by Gowtham A @ Pixar Prince Animation Studio")


# -----------------------------------------------------------------------------
# Registration
# -----------------------------------------------------------------------------

classes = (
    MotionBridgeSettings,
    MOTIONBRIDGE_OT_StartStreaming,
    MOTIONBRIDGE_OT_StopStreaming,
    MOTIONBRIDGE_OT_TestConnection,
    MOTIONBRIDGE_OT_ValidateRig,
    MOTIONBRIDGE_PT_MainPanel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    
    bpy.types.Scene.motionbridge = PointerProperty(type=MotionBridgeSettings)
    print("[PIX 3D Tracking Realtime] Add-on registered")


def unregister():
    global _receiver
    
    # Stop streaming if active
    if _receiver:
        _receiver.stop()
        _receiver = None
    stop_timer()
    
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    
    del bpy.types.Scene.motionbridge
    print("[PIX 3D Tracking Realtime] Add-on unregistered")


if __name__ == "__main__":
    register()