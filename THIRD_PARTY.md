# Asset provenance and upstream software

SAM 3D Objects (Meta / facebookresearch) produced the Gaussian and mesh reconstructions. Its code and gated checkpoints retain their upstream license and access terms: https://github.com/facebookresearch/sam-3d-objects and https://huggingface.co/facebook/sam-3d-objects . No checkpoints are redistributed.

Source photographs, product identities, calibration measurements, and reconstruction metadata are retained under `assets/`. Product names and trademarks identify the source objects; no manufacturer endorsement is implied. Generated geometry should not be mistaken for manufacturer CAD or verified engineering dimensions.

The optional runtime archive contains imported Digit robot geometry, DAS gripper geometry, and the room texture used by the frozen scenes. File identities and hashes are recorded in `configs/runtime_scene_assets.json`; source/import notes are retained in `scene/`, `assets/`, and the import scripts. These third-party materials retain their original rights and terms. This release does not grant a blanket license to upstream assets.

MuJoCo, Blender, gsplat, PyTorch, MoGe, SAM 3D Objects, and OpenPI are separate upstream projects. See `tools/source-revisions.json` and runtime snapshots for the tested versions. The repository documents simulation data generation, not a trained pi0.5 model or verified real-robot transfer.
