# PIX 3D Tracking Realtime

> **Move Naturally. Animate Digitally.**  
> Bridging real-world movement with 3D creativity.

An accessible, real-time webcam-to-3D motion capture and rig-driving system for independent Blender artists, Unreal Engine developers, VFX artists, and CGI creators—reducing reliance on expensive motion-capture hardware.

**Developer:** Gowtham A  
**Studio:** Pixar Prince Animation Studio

> [!IMPORTANT]
> **🌐 Live Web Preview — [Try PIX 3D Tracking](https://pix-3d-tracking-web.vercel.app)**
> This is an experimental browser preview for testing real-time face and hand landmark tracking. It is not the full Blender character-animation experience. For character animation, use the desktop tracker with a compatible rigged 3D character in Blender. Laptop/desktop recommended; mobile support is not yet validated.

---

## 🎯 Project Status

| Feature | Status | Notes |
|---------|--------|-------|
| **Webcam acquisition (4K with fallback)** | ✅ Demonstrated | Configurable camera index & resolution |
| **MediaPipe Hands (21 landmarks/hand)** | ✅ Demonstrated | Left/Right hand detection, curl/orientation |
| **MediaPipe Face Mesh (blendshapes + head pose)** | ✅ Demonstrated | 478 landmarks, normalized weights 0–1 |
| **EMA / One-Euro smoothing** | ✅ Demonstrated | Per-landmark & per-blendshape |
| **UDP JSON transport (localhost:5005)** | ✅ Demonstrated | Non-blocking, fire-and-forget |
| **Blender 4.2.2 LTS add-on** | ✅ Demonstrated | `bpy.app.timers` polling, safe mapping |
| **Shape Key driving (jaw, eyes, brows, mouth)** | ✅ Demonstrated | Graceful fallback if keys missing |
| **Hand rig driving (21 landmarks → bones)** | ✅ Demonstrated | Wrist orientation + finger curl |
| **OpenCV live preview overlay** | ✅ Demonstrated | Toggle with `--preview` |
| **NVIDIA Nemotron / DGX Spark AI modules** | 🚧 In Development | Optional, fails gracefully without API key |
| **Unreal Engine Live Link plugin** | 🚧 In Development | JSON schema compatible |
| **Multi-camera / depth sensor fusion** | 🚧 In Development | Research phase |
| **Body pose (MediaPipe Pose)** | 🚧 In Development | Lower body tracking |

---

## 🏗 Architecture Overview

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│   Webcam    │────▶│ MediaPipe    │────▶│  Processing │────▶│   UDP JSON   │
│  (4K/1080p) │     │ Hands + Face │     │ Smoothing   │     │ 127.0.0.1:5005│
└─────────────┘     └──────────────┘     └─────────────┘     └──────┬───────┘
                                                                      │
                                                                      ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│  Blender    │◀────│  bpy.app.    │◀────│   UDP Rx    │◀────│  JSON Parse  │
│  4.2.2 LTS  │     │  timers poll │     │  (non-block)│     │  & Validate  │
└─────────────┘     └──────────────┘     └─────────────┘     └──────────────┘
```

**Key Design Decisions:**
- **21 landmarks ≠ 21 bones**: MediaPipe Hands returns 21 *coordinate landmarks* per hand. These drive bone transforms via curl angles + wrist orientation, not 1:1 bone mapping.
- **Webcam depth is relative**: Standard webcams provide 2D + *estimated* depth (MediaPipe's `z` is relative, not metric). Normalization handles this.
- **Non-blocking everywhere**: UDP send, Blender timer poll, camera read—all async-safe so UI never freezes.

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.10–3.12** (3.11 recommended)
- **Blender 4.2.2 LTS** (or newer 4.x)
- Webcam (4K preferred, 1080p works)
- Windows / Linux / macOS

### 1. Clone & Setup
```bash
git clone https://github.com/Gowtham1745/PIX-3D-Tracking-Realtime.git
cd PIX-3D-Tracking-Realtime

# Create virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env if you have NVIDIA_API_KEY for optional AI modules
# (Tracker works fully without it)
```

### 3. Run the Tracker
```bash
# Basic run (no preview window)
python -m tracker.run_tracker

# With OpenCV landmark overlay preview
python -m tracker.run_tracker --preview

# Custom camera / resolution
python -m tracker.run_tracker --camera 0 --width 1920 --height 1080 --preview
```

**Tracker CLI Options:**
| Flag | Description | Default |
|------|-------------|---------|
| `--camera` | Camera index (0, 1, 2...) | `0` |
| `--width` | Capture width | `3840` (4K) |
| `--height` | Capture height | `2160` (4K) |
| `--preview` | Show OpenCV overlay window | `False` |
| `--no-smooth` | Disable EMA smoothing | `False` |
| `--udp-host` | UDP destination host | `127.0.0.1` |
| `--udp-port` | UDP destination port | `5005` |

Press `q` in preview window or `Ctrl+C` in terminal to stop cleanly.

### 4. Install Blender Add-on
1. Open **Blender 4.2.2 LTS**
2. Go to **Edit → Preferences → Add-ons → Install…**
3. Select `PIX-3D-Tracking-Realtime/blender_addon/__init__.py` (or zip the `blender_addon` folder)
4. Enable **PIX 3D Tracking Realtime** checkbox
5. Press `N` in 3D Viewport → **PIX 3D Tracking** tab appears

### 5. Connect in Blender
1. In the **PIX 3D Tracking** panel (N-panel):
   - **Armature Object**: Select your character rig
   - **Mesh Object**: Select mesh with Shape Keys (for face)
   - **Hand Left/Right Bone Prefixes**: e.g., `hand.L.`, `hand.R.` (or your naming)
2. Click **Start Streaming**
3. Run the tracker (step 3) — character animates in real-time!

---

## 📦 Project Structure

```
PIX-3D-Tracking-Realtime/
├── README.md                 # This file
├── LICENSE                   # MIT License
├── .gitignore                # Python, Blender, OS ignores
├── .env.example              # NVIDIA_API_KEY=
├── requirements.txt          # Pinned dependencies
├── tracker/
│   ├── __init__.py
│   ├── config.py             # Central config (camera, UDP, smoothing)
│   ├── smoothing.py          # EMA / One-Euro filters
│   ├── hand_tracker.py       # MediaPipe Hands 21-landmark extractor
│   ├── face_tracker.py       # Face Mesh blendshapes + head pose
│   ├── udp_sender.py         # Non-blocking UDP JSON sender
│   └── run_tracker.py        # CLI entry point
├── blender_addon/
│   ├── __init__.py           # Blender 4.2.2 add-on (UI, operators, timer)
│   └── rig_mapper.py         # Safe mapping: landmarks → bones/shapekeys
└── docs/
    ├── ARCHITECTURE.md       # Pipeline diagram, landmark vs bone, depth notes
    └── ROADMAP.md            # Demonstrated vs In-Development detail
```

---

## ⚙️ Configuration

### `tracker/config.py` (or environment variables)
```python
CAMERA_INDEX = 0
CAMERA_WIDTH = 3840
CAMERA_HEIGHT = 2160
CAMERA_FPS = 30

UDP_HOST = "127.0.0.1"
UDP_PORT = 5005

SMOOTHING_ALPHA = 0.3          # EMA factor (0–1, lower = smoother)
USE_ONE_EURO = False           # Enable One-Euro filter (experimental)
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
```

### Environment Variables (`.env`)
```bash
NVIDIA_API_KEY=your_key_here  # Optional: for Nemotron/DGX Spark modules
CAMERA_INDEX=0
UDP_PORT=5005
```

---

## 🔬 Technical Details

### MediaPipe Hands — 21 Landmarks per Hand
```
0: WRIST
1–4:   THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP
5–8:   INDEX_FINGER_MCP, PIP, DIP, TIP
9–12:  MIDDLE_FINGER_MCP, PIP, DIP, TIP
13–16: RING_FINGER_MCP, PIP, DIP, TIP
17–20: PINKY_FINGER_MCP, PIP, DIP, TIP
```
**These are 3D coordinate landmarks (x, y, z normalized 0–1), NOT physical bones.**  
`hand_tracker.py` computes:
- **Finger curl angles** (MCP→PIP→DIP→TIP vectors)
- **Wrist orientation** (from palm landmarks 0, 5, 9, 13, 17)
- **Handedness** (Left/Right classification confidence)

### MediaPipe Face Mesh — Blendshapes + Head Pose
- **478 landmarks** → **52 blendshape weights** (0.0–1.0)
- **Head pose**: `head_euler = [pitch, yaw, roll]` in radians
- Key blendshapes mapped to Blender Shape Keys:
  - `jawOpen`, `eyeBlinkLeft`, `eyeBlinkRight`
  - `mouthSmileLeft`, `mouthSmileRight`
  - `browInnerUp`, `browDownLeft`, `browDownRight`
  - `eyeLookUpLeft`, `eyeLookDownLeft`, etc.

### UDP Packet Schema (JSON)
```json
{
  "timestamp": 1699999999.123,
  "hands": {
    "left": {
      "landmarks": [[x,y,z], ...],  // 21 × 3
      "curl": [thumb, index, middle, ring, pinky],  // radians
      "wrist_quat": [x,y,z,w],      // wrist orientation quaternion
      "confidence": 0.98
    },
    "right": { ... }
  },
  "face": {
    "blendshapes": {"jawOpen": 0.42, "eyeBlinkLeft": 0.05, ...},
    "head_euler": [0.1, -0.05, 0.02],
    "confidence": 0.95
  }
}
```

---

## 🎨 Blender Rig Requirements

### Armature (Hand Rig)
- Bone naming convention (configurable in add-on):
  - Wrist: `hand.L` / `hand.R`
  - Fingers: `thumb.01.L`, `thumb.02.L`, `thumb.03.L`, `index.01.L`… etc.
- The add-on maps **curl angles → bone rotation (X-axis)** and **wrist quat → wrist bone rotation**.

### Mesh (Face Rig)
- Shape Keys with **exact names** matching blendshapes:
  - `jawOpen`, `eyeBlinkLeft`, `eyeBlinkRight`
  - `mouthSmileLeft`, `mouthSmileRight`
  - `browInnerUp`, `browDownLeft`, `browDownRight`
  - `eyeLookUpLeft`, `eyeLookDownLeft`, `eyeLookInLeft`, `eyeLookOutLeft` (and Right)
- **Missing shape keys are ignored silently** — no crashes.

---

## 📱 Social Media Summary

### LinkedIn Post
> **PIX 3D Tracking Realtime: Move Naturally. Animate Digitally.** 🎬
> 
> Built a real-time webcam→3D motion capture pipeline for indie artists. No $10k mocap suits—just a 4K webcam + Python + Blender.
> 
> ✅ MediaPipe Hands (21 landmarks) + Face Mesh (52 blendshapes)
> ✅ EMA/One-Euro smoothing for jitter-free fingers & eyelids
> ✅ UDP JSON → Blender 4.2 LTS via non-blocking `bpy.app.timers`
> ✅ Graceful fallbacks: missing shape keys, hands leaving frame, no API key
> 
> Developed by **Gowtham A** @ **Pixar Prince Animation Studio**
> 
> Open source, MIT licensed. Perfect for VFX, game dev, virtual production.
> 
> #MotionCapture #Blender3D #ComputerVision #IndieDev #OpenSource #VFX #PIX3DTracking

### Instagram Caption
> Your webcam is now a motion capture studio. 🎥➡️🧍‍♂️
> 
> PIX 3D Tracking Realtime bridges real movement with digital animation—no markers, no suits, no budget required.
> 
> • 21 hand landmarks per hand → finger curl + wrist drive
> • 52 facial blendshapes → shape key animation
> • Low-latency localhost UDP streaming
> • Runs in Blender 4.2 LTS with zero UI freeze
> 
> Developed by Gowtham A @ Pixar Prince Animation Studio 💙
> 
> #PIX3DTracking #Mocap #BlenderArtist #GameDev #VFX #IndieAnimation #ComputerVision #OpenSource

---

## 🚢 GitHub Launch Checklist

- [ ] `git init && git add . && git commit -m "Initial commit: PIX 3D Tracking Realtime v0.1"`
- [ ] Create GitHub repo (public, MIT license) named **PIX-3D-Tracking-Realtime**
- [ ] `git remote add origin https://github.com/Gowtham1745/PIX-3D-Tracking-Realtime.git`
- [ ] `git push -u origin main`
- [ ] Enable **GitHub Pages** for docs (optional)
- [ ] Add **topics**: `motion-capture`, `blender`, `mediapipe`, `computer-vision`, `real-time`, `animation`, `open-source`, `python`, `pixar-prince-animation-studio`
- [ ] Create **Release v0.1.0** with tagged commit
- [ ] Pin `README.md` preview in repo settings

---

## 🤝 Contributing

1. Fork → feature branch → PR
2. Follow existing code style (type hints, docstrings)
3. Add tests for new tracking features
4. Update `ROADMAP.md` if adding demonstrated features

---

## 📄 License

MIT License — see `LICENSE` file.

---

## ⚠️ Disclaimer

> **MediaPipe** (Google) and **NVIDIA Nemotron/DGX** are third-party technologies. PIX 3D Tracking Realtime integrates them per their respective licenses.  
> **No API keys are hardcoded** — all optional AI features fail gracefully if `NVIDIA_API_KEY` is unset.  
> This is an **independent project** not affiliated with Google, NVIDIA, or Blender Foundation.  
> **Developed by Gowtham A @ Pixar Prince Animation Studio**