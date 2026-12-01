# PIX 3D Character Asset Module

## Included models
- `models/Superhero_Male_FullBody.gltf` — Quaternius Universal Base Characters, male superhero model.
- `models/Superhero_Female_FullBody.gltf` — Quaternius Universal Base Characters, female superhero model.
- Matching binary geometry and skinning buffers are stored beside each glTF.
- The compact web copies keep base-colour/eye maps; larger normal and roughness maps are omitted. The remaining hair/skin/eye textures are loaded from the public source mirror listed below.

## Provenance and licence
Creator: Quaternius. Pack: Universal Base Characters (August 2025). Official page: https://quaternius.com/packs/universalbasecharacters.html. Official download: https://quaternius.itch.io/universal-base-characters. The creator marks the pack CC0 1.0 Universal and permits personal, educational and commercial use. Source mirror: https://github.com/olccamy/CanvasPro/tree/master/assets/characters/quaternius/universal-base. See ASSET-SOURCE.md.

## Rig facts
The source glTF files contain a skinned humanoid model, a single skin, 69 scene nodes and 3 meshes. They are game-ready bases (approximately 13k triangles per official pack description) with humanoid retargeting rigs and finger bones. The source models do **not** contain ARKit facial morph targets or baked animation clips. Do not describe facial expression retargeting as complete until morph targets have been generated and validated.

## Planned pipeline
1. Load each model in the isolated character viewer and verify mesh, materials, skeleton, bone names and bounds.
2. Convert a copy to FBX in Blender 4.2+.
3. Use the Apache-2.0 `VideoIntoBlenderModel` `prepare-rig` workflow to normalise the humanoid skeleton and generate 52 ARKit morph targets. Preserve original GLTF files as immutable source assets.
4. Export the prepared characters back to GLB, then validate morph targets, hand bones, arm bones and animation mixer in browser and Blender.
5. Only after these checks pass, connect webcam pose/hand/face landmarks to the rigs in the PIX demo.

## Important
This is a separate asset branch and module. It does not overwrite the existing PIX tracking pipeline or Blender add-on. Some texture files are hot-linked from the public source mirror for now; bundle and checksum them locally before production release.
