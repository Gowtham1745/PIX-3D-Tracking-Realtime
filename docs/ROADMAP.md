# PIX 3D Tracking Realtime Roadmap

## Version 0.1.0 (Current - Demonstrated Features)

### ✅ Core Pipeline
- [x] Webcam acquisition with configurable resolution fallback (4K → 1080p → 720p)
- [x] MediaPipe Hands: 21 landmarks/hand, left/right classification
- [x] MediaPipe Face Mesh: 478 landmarks, 52 blendshapes, head pose
- [x] EMA smoothing for landmarks, blendshapes, and joint angles
- [x] One-Euro filter (optional, experimental)
- [x] UDP JSON transport (127.0.0.1:5005, non-blocking)
- [x] Blender 4.2.2 LTS add-on with `bpy.app.timers` polling
- [x] Hand rig mapping: curl angles → bone rotations, wrist quat → wrist bone
- [x] Face rig mapping: blendshapes → shape keys (safe, missing keys ignored)
- [x] OpenCV preview window with landmark overlay
- [x] Clean shutdown on Ctrl+C / SIGTERM
- [x] Comprehensive logging and statistics

### ✅ Developer Experience
- [x] CLI with all common options (camera, resolution, preview, smoothing, UDP)
- [x] Environment variable configuration (`.env` support)
- [x] `.gitignore` for Python, Blender, OS files
- [x] MIT License
- [x] Complete README with setup, usage, social media templates
- [x] Architecture documentation
- [x] Requirements.txt with pinned dependencies

---

## Version 0.2.0 (Near Term - In Development)

### 🚧 Hand Tracking Enhancements
- [ ] **Improved finger curl computation** - Use all joint angles (MCP, PIP, DIP) separately
- [ ] **Thumb opposition tracking** - Better thumb rotation from CMC joint
- [ ] **Hand scale estimation** - Normalize curl angles by hand size
- [ ] **Finger tip velocity** - For predictive smoothing
- [ ] **Hand mesh reconstruction** - Optional 3D hand mesh overlay

### 🚧 Face Tracking Enhancements
- [ ] **Eye gaze direction** - From iris landmarks (refine_landmarks=True)
- [ ] **Tongue tracking** - For facial rigging (MediaPipe supports this)
- [ ] **Head position (X,Y,Z)** - Not just orientation, for full head tracking
- [ ] **Blendshape calibration** - Per-user calibration for better shape key mapping

### 🚧 Smoothing & Quality
- [ ] **Adaptive smoothing** - Reduce smoothing during fast motion
- [ ] **Temporal consistency** - Kalman filter for landmark trajectories
- [ ] **Confidence-weighted smoothing** - Trust high-confidence frames more
- [ ] **Jitter metrics** - Real-time quality display

### 🚧 Blender Add-on
- [ ] **Auto-detect bone prefixes** - Scan armature for common naming conventions
- [ ] **Shape key auto-mapping** - Fuzzy match MediaPipe names to Blender shape keys
- [ ] **Recording/Playback** - Save motion data to `.jsonl`, replay in Blender
- [ ] **Multiple character support** - Switch between rigs
- [ ] **IK target mode** - Drive IK targets instead of FK bones
- [ ] **Viewport overlay** - Show received data in 3D viewport

---

## Version 0.3.0 (Medium Term)

### 🚧 Body Tracking
- [ ] **MediaPipe Pose integration** - 33 body landmarks
- [ ] **Full body rig mapping** - Spine, legs, feet
- [ ] **Root motion** - Character translation from body position
- [ ] **Foot contact detection** - For grounded animation

### 🚧 Multi-Camera / Depth
- [ ] **Stereo camera support** - Two webcams for depth
- [ ] **Depth sensor integration** - Intel RealSense, Azure Kinect, LiDAR
- [ ] **Multi-view fusion** - Combine multiple camera angles
- [ ] **Calibration toolkit** - Intrinsic/extrinsic calibration

### 🚧 Unreal Engine Integration
- [ ] **Live Link plugin** - Native Unreal Live Link source
- [ ] **MetaHuman mapping** - Direct drive MetaHuman face/body
- [ ] **Control Rig integration** - Drive Control Rigs
- [ ] **Sequencer recording** - Record to Level Sequences

### 🚧 AI Enhancement (Optional - Requires NVIDIA_API_KEY)
- [ ] **NVIDIA Nemotron 3 Ultra** - Gesture classification, intent recognition
- [ ] **NVIDIA DGX Spark** - Cloud inference for heavy models
- [ ] **Audio-driven face** - Lip sync from microphone input
- [ ] **Text-to-motion** - Generate animation from text prompts

---

## Version 1.0.0 (Long Term - Production Ready)

### 🚧 Stability & Polish
- [ ] **Comprehensive test suite** - Unit + integration tests
- [ ] **CI/CD pipeline** - GitHub Actions for testing, building
- [ ] **Binary distribution** - Pre-built wheels, Blender add-on zip
- [ ] **Installer** - One-click setup for non-technical users
- [ ] **Auto-update** - Check for updates from GitHub releases

### 🚧 Documentation & Community
- [ ] **Video tutorials** - Setup, rigging, troubleshooting
- [ ] **Example rigs** - Ready-to-use Blender files
- [ ] **Discord/Forum** - Community support
- [ ] **Contributor guide** - Code style, PR process

### 🚧 Advanced Features
- [ ] **Motion retargeting** - Map to different skeleton proportions
- [ ] **Physics simulation** - Cloth, hair, secondary motion
- [ ] **Streaming to web** - WebRTC/WebSocket for browser viewers
- [ ] **Mobile companion** - iOS/Android app using ARKit/ARCore

---

## Feature Status Summary

| Feature | v0.1 | v0.2 | v0.3 | v1.0 |
|---------|------|------|------|------|
| **Webcam + MediaPipe Hands** | ✅ | ✅ | ✅ | ✅ |
| **MediaPipe Face Mesh** | ✅ | ✅ | ✅ | ✅ |
| **MediaPipe Pose (Body)** | ❌ | 🚧 | ✅ | ✅ |
| **EMA Smoothing** | ✅ | ✅ | ✅ | ✅ |
| **One-Euro Filter** | ✅ | ✅ | ✅ | ✅ |
| **UDP JSON Transport** | ✅ | ✅ | ✅ | ✅ |
| **WebSocket/OSC** | ❌ | 🚧 | ✅ | ✅ |
| **Blender Add-on** | ✅ | ✅ | ✅ | ✅ |
| **Unreal Live Link** | ❌ | 🚧 | ✅ | ✅ |
| **Recording/Playback** | ❌ | 🚧 | ✅ | ✅ |
| **Multi-Camera** | ❌ | 🚧 | 🚧 | ✅ |
| **Depth Sensors** | ❌ | 🚧 | 🚧 | ✅ |
| **AI Enhancement** | ❌ | 🚧 | 🚧 | ✅ |
| **Auto-rig Detection** | ❌ | 🚧 | ✅ | ✅ |
| **Binary Distribution** | ❌ | ❌ | 🚧 | ✅ |

---

## Contributing

### Priority Areas for Contributors

1. **Rig Mapping Presets** - Add bone prefix presets for popular rigs (Rigify, Auto-Rig Pro, Mixamo, MetaHuman)
2. **Shape Key Libraries** - Curated shape key name mappings for common face rigs
3. **Test Rigs** - Share Blender files that work well with PIX 3D Tracking Realtime
4. **Documentation** - Translate, expand, add screenshots/video
5. **Platform Testing** - Test on Linux, macOS, different Blender versions

### Development Setup

```bash
# Fork & clone
git clone https://github.com/yourfork/PIX-3D-Tracking-Realtime.git
cd PIX-3D-Tracking-Realtime

# Create dev environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
pip install -e .  # If setup.py added

# Run tracker
python -m tracker.run_tracker --preview

# Test Blender add-on
# Install blender_addon folder as add-on in Blender 4.2+
```

### Code Style

- **Python**: Black formatter, type hints, Google docstrings
- **Blender**: Follow Blender Python API conventions
- **Commits**: Conventional commits (feat:, fix:, docs:, etc.)

---

## Release Process

1. **Version bump** in `blender_addon/__init__.py` (`bl_info["version"]`)
2. **Changelog** update in `CHANGELOG.md`
3. **Tag** release: `git tag v0.2.0`
4. **GitHub Release** with:
   - Source code zip
   - Blender add-on zip (`blender_addon` folder)
   - Windows/macOS/Linux tracker binaries (future)
5. **Announce** on social media, Blender Artists, etc.

---

## License & Legal

- **Code**: MIT License (see `LICENSE`)
- **MediaPipe**: Apache 2.0 (Google)
- **NVIDIA APIs**: Subject to NVIDIA terms (optional features only)
- **Blender**: GPL compatible (add-on is separate, communicates via UDP)

**No user data collected. All processing local.**