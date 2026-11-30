# PIX 3D Tracking Realtime Architecture

## System Overview

PIX 3D Tracking Realtime is a real-time motion capture pipeline that bridges webcam input to 3D character animation in Blender. The system consists of two main components:

1. **Tracker** (Python + MediaPipe) - Runs externally, captures webcam, detects landmarks, sends UDP
2. **Blender Add-on** - Receives UDP, maps to rig bones and shape keys

**Developer:** Gowtham A  
**Studio:** Pixar Prince Animation Studio

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           MOTIONBRIDGE PIPELINE                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐  │
│  │  Webcam  │───▶│  MediaPipe   │───▶│ Processing  │───▶│   UDP Send   │  │
│  │ (4K/1080)│    │ Hands + Face │    │ + Smoothing │    │ 127.0.0.1:5005│  │
│  └──────────┘    └──────────────┘    └─────────────┘    └──────┬───────┘  │
│                                                                   │        │
│                                                                   ▼        │
│  ┌──────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐  │
│  │ Blender  │◀───│ bpy.app.     │◀───│  UDP Recv   │◀───│  JSON Parse  │  │
│  │ 4.2.2    │    │ timers poll  │    │ (non-block) │    │  & Validate  │  │
│  └──────────┘    └──────────────┘    └─────────────┘    └──────────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Component Details

### 1. Camera Acquisition (`tracker/run_tracker.py`)

- **Configurable camera index** (0, 1, 2...)
- **Resolution fallback chain**: 4K → 1080p → 720p → 480p
- **Low latency settings**: Buffer size = 1, target FPS configurable
- **Cross-platform**: CAP_DSHOW on Windows, default on Linux/macOS

### 2. Human Landmark Detection

#### MediaPipe Hands (`tracker/hand_tracker.py`)

- **Model**: MediaPipe Hands (0.10.14)
- **Output**: 21 3D landmarks per hand (normalized 0-1)
- **Landmark indices**:

| Index | Name | Description |
|-------|------|-------------|
| 0 | WRIST | Wrist center |
| 1-4 | THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP | Thumb joints |
| 5-8 | INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP | Index finger |
| 9-12 | MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP | Middle finger |
| 13-16 | RING_MCP, RING_PIP, RING_DIP, RING_TIP | Ring finger |
| 17-20 | PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP | Pinky finger |

**⚠️ CRITICAL**: These are **21 coordinate landmarks**, NOT 21 physical bones.  
The landmarks are used to **compute joint angles and orientations** that drive Blender rig bones.

#### MediaPipe Face Mesh (`tracker/face_tracker.py`)

- **Model**: MediaPipe Face Mesh with `refine_landmarks=True`
- **Output**: 478 3D landmarks + 52 blendshape weights + head pose
- **Key landmark indices**:
  - 1: Nose tip
  - 33/263: Left/Right eye inner corners
  - 61/291: Left/Right mouth corners
  - 152: Chin
  - 468-477: Iris landmarks (when refined)

### 3. Processing & Smoothing (`tracker/smoothing.py`)

#### Exponential Moving Average (EMA)
```
y[t] = α × x[t] + (1-α) × y[t-1]
```
- **α (alpha)**: 0.1-0.5 typical (default 0.3)
- Lower α = smoother but more latency
- Applied per-landmark, per-blendshape, per-angle

#### One-Euro Filter (Optional)
Adaptive cutoff based on signal derivative:
- Preserves fast movements
- Smooths slow jitter
- Parameters: `min_cutoff`, `beta`, `d_cutoff`

### 4. UDP Transport (`tracker/udp_sender.py`)

- **Protocol**: UDP (fire-and-forget, no TCP overhead)
- **Address**: 127.0.0.1:5005 (configurable)
- **Format**: JSON (human-readable, easy to debug)
- **Threading**: Background send thread, non-blocking socket
- **Queue**: Small buffer (10 packets), drops oldest when full

#### Packet Schema

```json
{
  "timestamp": 1699999999.123,
  "hands": {
    "left": {
      "landmarks": [[x,y,z], ...],  // 21 × 3
      "curl": [thumb, index, middle, ring, pinky],  // radians
      "wrist_quat": [x, y, z, w],   // quaternion
      "confidence": 0.98
    },
    "right": { ... } | null
  },
  "face": {
    "blendshapes": {"jawOpen": 0.42, "eyeBlinkLeft": 0.05, ...},
    "head_euler": [pitch, yaw, roll],  // radians
    "head_quat": [x, y, z, w],
    "confidence": 0.95
  } | null
}
```

### 5. Blender Integration (`blender_addon/`)

#### Non-blocking Polling (`bpy.app.timers`)

```python
def udp_timer_callback():
    # Runs in Blender main thread at ~60fps
    packet = receiver.get_latest()
    if packet:
        parse_and_apply(packet)
    return 0.016  # Continue timer
```

**Advantages:**
- Never blocks Blender UI
- Runs at Blender's frame rate
- Thread-safe (all Blender API calls in main thread)

#### Rig Mapping (`blender_addon/rig_mapper.py`)

**Hand Mapping:**
```
MediaPipe curl angles (5 per hand) → Blender bone rotations
- thumb: CMC, MCP, IP bones (X-axis rotation)
- index/middle/ring/pinky: MCP, PIP, DIP bones (X-axis rotation)
- wrist: quaternion from palm plane
```

**Face Mapping:**
```
MediaPipe blendshapes (52) → Blender Shape Keys (by name)
- Direct name mapping (jawOpen → jawOpen, eyeBlinkLeft → eyeBlinkLeft, etc.)
- Missing shape keys: SILENTLY IGNORED (no crash)
- Values clamped to [0, 1]
```

**Head Pose:**
```
head_quat → Head bone rotation (if armature)
         → Mesh object rotation (fallback)
```

---

## Webcam Depth Reality

### What MediaPipe Provides

MediaPipe's `z` coordinate is **relative depth**, not metric depth:
- **Range**: Approximately -1 to +1 (normalized)
- **Reference**: Relative to wrist (hands) or nose (face)
- **Scale**: Not calibrated to real-world units
- **Accuracy**: Good for relative ordering (finger in front of palm), poor for absolute distance

### Normalization Strategy

1. **Landmarks normalized to [0, 1]** in image coordinates (x, y) + relative z
2. **Wrist/palm as origin** for hand depth
3. **Nose as origin** for face depth
4. **No metric conversion attempted** - drives relative rig poses only

### Implications for Rigging

- **Finger curl**: Uses 2D+relative 3D joint angles → robust
- **Wrist orientation**: Uses palm plane normal → robust
- **Absolute hand position**: NOT reliable from single webcam
- **Solution**: Parent hand rig to tracked head/body, or use inverse kinematics targets

---

## Coordinate Spaces

### MediaPipe (Normalized Image Coordinates)
- **Origin**: Top-left of image
- **X**: Right (0 to 1)
- **Y**: Down (0 to 1)
- **Z**: Relative depth (negative = closer)

### Blender (World Space)
- **Origin**: Scene origin
- **X**: Right
- **Y**: Forward
- **Z**: Up
- **Units**: Meters (typically)

### Mapping Strategy

The add-on applies rotations directly to bones in **pose space** (local to parent).
No position mapping from webcam coordinates - only orientation/curl.

---

## Performance Considerations

### Tracker (Python)
| Stage | Typical Time (ms) |
|-------|-------------------|
| Camera read | 2-5 |
| MediaPipe Hands | 8-15 |
| MediaPipe Face | 12-25 |
| Smoothing | <1 |
| JSON serialize | 1-2 |
| UDP send | <1 |
| **Total** | **25-50ms** (~20-40 FPS) |

### Blender Add-on
- Timer callback: <1ms per frame
- Bone/shape key updates: ~1-2ms
- Viewport redraw: Depends on scene complexity

### Latency
- **End-to-end**: ~50-100ms (webcam → Blender)
- **Dominant factors**: Camera exposure, MediaPipe inference, UDP+OS scheduling
- **Optimization**: Lower camera resolution, reduce model complexity, disable preview

---

## Error Handling & Graceful Degradation

| Failure Mode | Behavior |
|--------------|----------|
| Camera disconnected | Retry with fallback resolutions |
| No hands detected | Send null hand data, continue face |
| No face detected | Send null face data, continue hands |
| UDP port in use | Clear error, don't start |
| Missing bone in rig | Warning, skip that bone |
| Missing shape key | Silent skip (no crash) |
| JSON parse error | Drop packet, continue |
| Blender timer error | Auto-unregister, log error |

---

## Extensibility Points

1. **Additional trackers**: Body pose, eye gaze, tongue
2. **Alternative transports**: WebSocket, OSC, ZeroMQ
3. **AI enhancement**: NVIDIA Nemotron for gesture classification
4. **Multi-camera**: Stereo depth, 360° capture
5. **Unreal Engine**: Live Link plugin (JSON schema compatible)
6. **Recording**: Save/playback .jsonl motion files