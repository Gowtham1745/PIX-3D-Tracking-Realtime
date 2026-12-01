"""
MotionBridge Blender Rig Mapper

Maps MediaPipe tracking data to Blender armature bones and mesh shape keys.
Handles missing bones/shape keys gracefully - never crashes.

Note: bpy and mathutils are imported lazily to allow module import outside Blender.
"""

import math
import json
from typing import Dict, List, Optional, Tuple, Any, TYPE_CHECKING

if TYPE_CHECKING:
    import bpy
    from mathutils import Quaternion as MathutilsQuaternion, Euler as MathutilsEuler

# Lazy imports for bpy/mathutils
_bpy = None
_mathutils = None


def _get_bpy():
    """Lazy import of bpy."""
    global _bpy
    if _bpy is None:
        try:
            import bpy as _bpy_module
            _bpy = _bpy_module
        except ImportError:
            _bpy = False
    return _bpy if _bpy is not False else None


def _get_mathutils():
    """Lazy import of mathutils."""
    global _mathutils
    if _mathutils is None:
        try:
            import mathutils as _mathutils_module
            _mathutils = _mathutils_module
        except ImportError:
            _mathutils = False
    return _mathutils if _mathutils is not False else None


def _get_quaternion(*args, **kwargs):
    """Get Quaternion constructor from mathutils."""
    mu = _get_mathutils()
    if mu:
        return mu.Quaternion(*args, **kwargs)
    # Fallback simple quaternion class for non-Blender testing
    class SimpleQuaternion:
        def __init__(self, *args):
            if len(args) == 1 and hasattr(args[0], '__len__') and len(args[0]) == 4:
                self.w, self.x, self.y, self.z = args[0]
            elif len(args) == 4:
                self.w, self.x, self.y, self.z = args
            else:
                self.w, self.x, self.y, self.z = 1.0, 0.0, 0.0, 0.0
        
        def __mul__(self, other):
            return self
        
        def to_euler(self, order='XYZ'):
            class SimpleEuler:
                def __init__(self):
                    self.x = self.y = self.z = 0.0
            return SimpleEuler()
    
    return SimpleQuaternion


# Blender shape key names that map to MediaPipe blendshapes
SHAPE_KEY_MAP = {
    # Jaw
    "jawOpen": "jawOpen",
    "jawLeft": "jawLeft",
    "jawRight": "jawRight",
    "jawForward": "jawForward",
    
    # Eyes
    "eyeBlinkLeft": "eyeBlinkLeft",
    "eyeBlinkRight": "eyeBlinkRight",
    "eyeLookUpLeft": "eyeLookUpLeft",
    "eyeLookDownLeft": "eyeLookDownLeft",
    "eyeLookInLeft": "eyeLookInLeft",
    "eyeLookOutLeft": "eyeLookOutLeft",
    "eyeLookUpRight": "eyeLookUpRight",
    "eyeLookDownRight": "eyeLookDownRight",
    "eyeLookInRight": "eyeLookInRight",
    "eyeLookOutRight": "eyeLookOutRight",
    "eyeSquintLeft": "eyeSquintLeft",
    "eyeSquintRight": "eyeSquintRight",
    "eyeWideLeft": "eyeWideLeft",
    "eyeWideRight": "eyeWideRight",
    
    # Brows
    "browInnerUp": "browInnerUp",
    "browDownLeft": "browDownLeft",
    "browDownRight": "browDownRight",
    "browOuterUpLeft": "browOuterUpLeft",
    "browOuterUpRight": "browOuterUpRight",
    
    # Mouth
    "mouthSmileLeft": "mouthSmileLeft",
    "mouthSmileRight": "mouthSmileRight",
    "mouthFrownLeft": "mouthFrownLeft",
    "mouthFrownRight": "mouthFrownRight",
    "mouthPucker": "mouthPucker",
    "mouthLeft": "mouthLeft",
    "mouthRight": "mouthRight",
    "mouthPressLeft": "mouthPressLeft",
    "mouthPressRight": "mouthPressRight",
    "mouthLowerDownLeft": "mouthLowerDownLeft",
    "mouthLowerDownRight": "mouthLowerDownRight",
    "mouthUpperUpLeft": "mouthUpperUpLeft",
    "mouthUpperUpRight": "mouthUpperUpRight",
    "mouthRollLower": "mouthRollLower",
    "mouthRollUpper": "mouthRollUpper",
    "mouthShrugLower": "mouthShrugLower",
    "mouthShrugUpper": "mouthShrugUpper",
    "mouthClose": "mouthClose",
    "mouthStretchLeft": "mouthStretchLeft",
    "mouthStretchRight": "mouthStretchRight",
    "mouthDimpleLeft": "mouthDimpleLeft",
    "mouthDimpleRight": "mouthDimpleRight",
    
    # Cheeks / Nose
    "cheekPuff": "cheekPuff",
    "cheekSquintLeft": "cheekSquintLeft",
    "cheekSquintRight": "cheekSquintRight",
    "noseSneerLeft": "noseSneerLeft",
    "noseSneerRight": "noseSneerRight",
}


# Hand bone mapping (finger curl → bone rotation)
# Assumes standard bone naming: finger.01, finger.02, finger.03 for each phalanx
FINGER_BONE_CHAINS = {
    'thumb': ['thumb.01', 'thumb.02', 'thumb.03'],   # CMC, MCP, IP (tip is 03)
    'index': ['index.01', 'index.02', 'index.03'],   # MCP, PIP, DIP
    'middle': ['middle.01', 'middle.02', 'middle.03'],
    'ring': ['ring.01', 'ring.02', 'ring.03'],
    'pinky': ['pinky.01', 'pinky.02', 'pinky.03'],
}

# Wrist bone name
WRIST_BONE_NAME = 'hand'


class RigMapper:
    """
    Maps tracking data to Blender rig.
    
    Safely handles:
    - Missing armature/mesh objects
    - Missing bones
    - Missing shape keys
    - Left/Right hand prefix configuration
    """
    
    def __init__(self):
        self.armature_obj: Optional[Any] = None
        self.mesh_obj: Optional[Any] = None
        self.left_prefix: str = "hand.L."
        self.right_prefix: str = "hand.R."
        self.face_mesh_name: str = ""
        self._bone_cache: Dict[str, Any] = {}
        self._base_bone_rotations: Dict[str, Any] = {}
        self._shape_key_cache: Dict[str, Any] = {}
        self._last_armature_name: str = ""
        self._last_mesh_name: str = ""
    
    def set_armature(self, obj: Any) -> bool:
        """Set the armature object for hand tracking."""
        bpy = _get_bpy()
        if bpy and obj and getattr(obj, 'type', None) == 'ARMATURE':
            self.armature_obj = obj
            self._bone_cache.clear()
            self._base_bone_rotations.clear()
            self._last_armature_name = getattr(obj, 'name', '')
            return True
        return False
    
    def set_mesh(self, obj: Any) -> bool:
        """Set the mesh object for face shape keys."""
        bpy = _get_bpy()
        if bpy and obj and getattr(obj, 'type', None) == 'MESH':
            self.mesh_obj = obj
            self._shape_key_cache.clear()
            self._last_mesh_name = getattr(obj, 'name', '')
            return True
        return False
    
    def set_hand_prefixes(self, left: str, right: str) -> None:
        """Set bone name prefixes for left/right hands."""
        self.left_prefix = left
        self.right_prefix = right
        self._bone_cache.clear()
    
    def _get_bone(self, name: str) -> Optional[Any]:
        """Get pose bone by name with caching."""
        if not self.armature_obj:
            return None
        
        if name in self._bone_cache:
            bone = self._bone_cache[name]
            if bone and getattr(bone, 'id_data', None) == self.armature_obj:
                return bone
        
        # Search in pose bones
        pose = getattr(self.armature_obj, 'pose', None)
        if pose:
            bone = pose.bones.get(name)
            if bone:
                self._bone_cache[name] = bone
                return bone
        
        return None
    
    def _get_shape_key(self, name: str) -> Optional[Any]:
        """Get shape key by name with caching."""
        if not self.mesh_obj:
            return None
        
        if name in self._shape_key_cache:
            sk = self._shape_key_cache[name]
            if sk and getattr(sk, 'id_data', None) == getattr(self.mesh_obj, 'data', None):
                return sk
        
        # Search in shape keys
        data = getattr(self.mesh_obj, 'data', None)
        shape_keys = getattr(data, 'shape_keys', None) if data else None
        if shape_keys:
            key_blocks = getattr(shape_keys, 'key_blocks', None)
            if key_blocks:
                key_block = key_blocks.get(name)
                if key_block:
                    self._shape_key_cache[name] = key_block
                    return key_block
        
        return None
    
    def apply_hand_data(self, hand_data: dict, is_left: bool) -> None:
        """
        Apply hand tracking data to armature bones.
        
        Args:
            hand_data: Dict with 'curl', 'wrist_quat', 'landmarks', 'confidence'
            is_left: True for left hand, False for right
        """
        if not self.armature_obj:
            return
        
        prefix = self.left_prefix if is_left else self.right_prefix
        curl_angles = hand_data.get('curl', [])
        wrist_quat = hand_data.get('wrist_quat', [])
        
        # Apply wrist rotation
        if len(wrist_quat) == 4:
            self._apply_wrist_rotation(prefix, wrist_quat)
        
        # Apply finger curls
        if len(curl_angles) >= 5:
            self._apply_finger_curls(prefix, curl_angles)
    
    def _apply_wrist_rotation(self, prefix: str, quat: list) -> None:
        """Apply wrist quaternion to wrist bone."""
        wrist_name = prefix + WRIST_BONE_NAME
        bone = self._get_bone(wrist_name)
        
        if not bone:
            # Try alternative names
            suffix = '.L' if prefix.startswith('hand.L') else '.R'
            for alt in [prefix + 'wrist', prefix + 'hand', 'wrist' + suffix]:
                bone = self._get_bone(alt)
                if bone:
                    break
        
        if bone:
            try:
                # Convert MediaPipe quaternion (x,y,z,w) to Blender Quaternion (w,x,y,z)
                Quaternion = _get_quaternion()
                q = Quaternion((quat[3], quat[0], quat[1], quat[2]))
                
                # Apply rotation (relative to bone's rest pose)
                rot_mode = getattr(bone, 'rotation_mode', 'QUATERNION')
                if rot_mode == 'QUATERNION':
                    bone.rotation_quaternion = q
                else:
                    bone.rotation_euler = q.to_euler(rot_mode)
            except Exception as e:
                print(f"[RigMapper] Warning: Failed to apply wrist rotation to {wrist_name}: {e}")
    
    def _apply_finger_curls(self, prefix: str, curl_angles: list) -> None:
        """
        Apply finger curl angles to bone chains.
        
        curl_angles order: [thumb, index, middle, ring, pinky]
        Each angle is in radians (average joint flexion).
        """
        finger_names = ['thumb', 'index', 'middle', 'ring', 'pinky']
        
        for i, finger in enumerate(finger_names):
            if i >= len(curl_angles):
                break
            
            curl = curl_angles[i]
            bone_chain = FINGER_BONE_CHAINS.get(finger, [])
            
            if not bone_chain:
                continue
            
            # Distribute curl across phalanges
            num_bones = len(bone_chain)
            
            for j, bone_suffix in enumerate(bone_chain):
                bone_name = prefix + bone_suffix
                bone = self._get_bone(bone_name)
                
                if bone:
                    try:
                        # Map curl angle to bone rotation
                        # Curl is 0 (extended) to ~1.5 (fully curled)
                        # Distribute: proximal gets more, distal gets less
                        if finger == 'thumb':
                            weights = [0.5, 0.3, 0.2]  # CMC, MCP, IP
                        else:
                            weights = [0.4, 0.35, 0.25]  # MCP, PIP, DIP
                        
                        weight = weights[j] if j < len(weights) else 1.0 / num_bones
                        angle = curl * weight
                        
                        # Apply as X-axis rotation (flexion)
                        Quaternion = _get_quaternion()
                        rot_mode = getattr(bone, 'rotation_mode', 'QUATERNION')
                        if bone_name not in self._base_bone_rotations:
                            if rot_mode == 'QUATERNION':
                                self._base_bone_rotations[bone_name] = bone.rotation_quaternion.copy()
                            else:
                                self._base_bone_rotations[bone_name] = bone.rotation_euler.copy()
                        base_rotation = self._base_bone_rotations[bone_name]
                        if rot_mode == 'QUATERNION':
                            q = Quaternion((math.cos(angle / 2), math.sin(angle / 2), 0, 0))
                            bone.rotation_quaternion = q @ base_rotation
                        else:
                            euler = base_rotation.copy()
                            euler.x += angle
                            bone.rotation_euler = euler
                            
                    except Exception as e:
                        print(f"[RigMapper] Warning: Failed to apply curl to {bone_name}: {e}")
    
    def apply_face_data(self, face_data: dict) -> None:
        """
        Apply face tracking data to mesh shape keys.
        
        Args:
            face_data: Dict with 'blendshapes', 'head_euler', 'head_quat'
        """
        if not self.mesh_obj:
            return
        
        blendshapes = face_data.get('blendshapes', {})
        head_quat = face_data.get('head_quat', [])
        
        # Apply shape keys
        self._apply_shape_keys(blendshapes)
        
        # Apply head rotation (if mesh is parented to head bone or has root bone)
        if len(head_quat) == 4:
            self._apply_head_rotation(head_quat)
    
    def _apply_shape_keys(self, blendshapes: dict) -> None:
        """Apply blendshape weights to mesh shape keys."""
        if not self.mesh_obj:
            return
        
        data = getattr(self.mesh_obj, 'data', None)
        shape_keys = getattr(data, 'shape_keys', None) if data else None
        if not shape_keys:
            return
        
        key_blocks = getattr(shape_keys, 'key_blocks', None)
        if not key_blocks:
            return
        
        for mp_name, sk_name in SHAPE_KEY_MAP.items():
            if mp_name in blendshapes:
                weight = blendshapes[mp_name]
                # Clamp to [0, 1]
                weight = max(0.0, min(1.0, weight))
                
                shape_key = key_blocks.get(sk_name)
                if shape_key:
                    try:
                        shape_key.value = weight
                    except Exception as e:
                        print(f"[RigMapper] Warning: Failed to set shape key {sk_name}: {e}")
                # Silently skip missing shape keys
    
    def _apply_head_rotation(self, quat: list) -> None:
        """Apply head rotation to mesh or armature head bone."""
        # Try to find head bone in armature
        if self.armature_obj:
            head_bone_names = ['head', 'Head', 'HEAD', 'neck', 'Neck', 'spine.006']
            for name in head_bone_names:
                bone = self._get_bone(name)
                if bone:
                    try:
                        Quaternion = _get_quaternion()
                        q = Quaternion((quat[3], quat[0], quat[1], quat[2]))
                        rot_mode = getattr(bone, 'rotation_mode', 'QUATERNION')
                        if rot_mode == 'QUATERNION':
                            bone.rotation_quaternion = q
                        else:
                            bone.rotation_euler = q.to_euler(rot_mode)
                        return
                    except Exception:
                        pass
        
        # Fallback: rotate mesh object directly
        if self.mesh_obj:
            try:
                Quaternion = _get_quaternion()
                q = Quaternion((quat[3], quat[0], quat[1], quat[2]))
                rot_mode = getattr(self.mesh_obj, 'rotation_mode', 'QUATERNION')
                if rot_mode == 'QUATERNION':
                    self.mesh_obj.rotation_quaternion = q
                else:
                    self.mesh_obj.rotation_euler = q.to_euler(rot_mode)
            except Exception:
                pass
    
    def validate_setup(self) -> Tuple[bool, List[str]]:
        """
        Validate current rig setup.
        
        Returns:
            (is_valid, list_of_warnings)
        """
        warnings = []
        
        if not self.armature_obj:
            warnings.append("No armature object selected for hand tracking")
        else:
            # Check for essential bones
            prefix = self.left_prefix
            wrist = self._get_bone(prefix + WRIST_BONE_NAME)
            if not wrist:
                warnings.append(f"Left wrist bone not found: {prefix}{WRIST_BONE_NAME}")
            
            for finger in ['index', 'middle']:
                bone = self._get_bone(prefix + FINGER_BONE_CHAINS[finger][0])
                if not bone:
                    warnings.append(f"Left {finger} bone not found: {prefix}{FINGER_BONE_CHAINS[finger][0]}")
        
        if not self.mesh_obj:
            warnings.append("No mesh object selected for face tracking")
        else:
            data = getattr(self.mesh_obj, 'data', None)
            shape_keys = getattr(data, 'shape_keys', None) if data else None
            if not shape_keys:
                warnings.append("Mesh has no shape keys")
            else:
                # Check for essential shape keys
                essential = ['jawOpen', 'eyeBlinkLeft', 'eyeBlinkRight']
                key_blocks = getattr(shape_keys, 'key_blocks', None)
                if key_blocks:
                    for sk in essential:
                        if sk not in key_blocks:
                            warnings.append(f"Essential shape key missing: {sk}")
        
        return len(warnings) == 0, warnings


# Global mapper instance
_mapper_instance: Optional[RigMapper] = None


def get_rig_mapper() -> RigMapper:
    """Get global RigMapper instance."""
    global _mapper_instance
    if _mapper_instance is None:
        _mapper_instance = RigMapper()
    return _mapper_instance


def parse_udp_packet(json_data: str) -> Tuple[Optional[dict], Optional[dict]]:
    """
    Parse UDP JSON packet into hand and face data dicts.
    
    Returns:
        (hands_dict, face_dict) or (None, None) on error
    """
    try:
        data = json.loads(json_data)
        
        hands_data = data.get('hands', {})
        face_data = data.get('face')
        
        return hands_data, face_data
        
    except json.JSONDecodeError as e:
        print(f"[RigMapper] JSON parse error: {e}")
        return None, None
    except Exception as e:
        print(f"[RigMapper] Parse error: {e}")
        return None, None