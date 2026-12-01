# PIX 3D Tracking — Web Demo

A browser-based prototype of PIX 3D Tracking Realtime. It uses MediaPipe Tasks Vision in the browser and Three.js to render live face landmarks and up to two hand skeletons in a 3D scene.

## Run locally

Camera access is restricted by browsers to secure contexts (HTTPS or localhost). Do not open `index.html` directly with `file://`.

From the repository root:

```bash
python -m http.server 8000 --directory web-demo
```

Then open http://localhost:8000 in a modern browser and allow camera access.

## Deploy

The `web-demo` directory is a static website and can be deployed to any static host. For Vercel, set the project root directory to `web-demo`. No build command or environment variables are required.

## Privacy

Camera frames are processed in the browser by MediaPipe. This prototype does not send camera video to a project backend or store recordings. The page downloads the MediaPipe runtime and model files from their public CDNs.

## Current scope and limitations

- Face landmark point-cloud visualisation.
- Up to two hand landmark skeletons.
- WebGL rendering with Three.js.
- GPU delegate with CPU fallback.
- No connection to the desktop Python tracker or Blender yet.
- This is an experimental prototype; performance depends on the visitor's device, browser, camera and lighting.

## Troubleshooting

- Use HTTPS on a deployed site, or localhost for local testing.
- If camera permission was denied, reset the site's camera permission in the browser.
- Close other apps using the camera.
- If model loading fails, check the network connection and retry.
