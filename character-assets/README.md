# PIX 3D Character Asset Module

The isolated Character Lab is available at `/character-lab.html` in the web demo. It loads two real Quaternius humanoid glTF assets rather than constructing a human from primitive spheres.

## Included models
- Male: `web-demo/assets/characters/Superhero_Male_FullBody.gltf`
- Female: `web-demo/assets/characters/Superhero_Female_FullBody.gltf`
- Each model includes its matching `.bin` skin/geometry buffer.
- Compact glTF copies keep base-colour and eye maps; larger normal/roughness maps are removed. Hair/skin/eye images are currently referenced from the public source mirror. Bundle and checksum them locally before production.

## Verified source structure
The source glTFs each contain 69 scene nodes, 3 meshes and one skin with 65 joints. The joint list includes both arm chains and articulated thumb/index/middle/ring/pinky chains. The models are humanoid game-ready assets with a creator-stated CC0 licence. See `ASSET-SOURCE.md`.

## Current limitations — do not overstate
The supplied models have no embedded animation clips and no facial morph targets. The Character Lab verifies model loading, skinned mesh presence, joint count, finger-joint naming and manual joint rotations. It does not yet claim live webcam body/hand retargeting or facial-expression retargeting. Those require a dedicated retargeter and facial morph-target preparation.

## Next preparation stage
Use Blender 4.2+ to export each GLTF to binary FBX, then use the Apache-2.0 VideoIntoBlenderModel `prepare-rig` pipeline to normalise the humanoid skeleton and synthesise 52 ARKit facial morph targets. Preserve the original Quaternius assets unchanged. Validate the resulting FBX and GLB in Blender and the browser before connecting MediaPipe Pose, Hand and Face outputs. Reference: https://github.com/s0ck3t/VideoIntoBlenderModel (see its README sections 5.4 and 10).
