# Real2Sim Environment using SAM 3D

A research pipeline for reconstructing tabletop objects with **SAM 3D Objects**, simulating contact-based pick-and-place in **MuJoCo**, and collecting synchronized demonstrations for future **pi0.5** policy training.

The current task uses a fixed-body Digit robot with a right-arm gripper to transfer a screwdriver, pliers, or adjustable wrench from a blue tote into a gray tote. SAM-derived visual assets are attached to simulated rigid bodies; separate collision geometry drives the physics.

**Current status:** 2,000 successful, three-view episodes per item have been collected locally (6,000 total). The dataset is not included in this repository. No pi0.5 training has been run.

**SAM 3D Objects was used to create the 3D Gaussian Splatting (3DGS) assets** and reconstructed meshes used by this environment. Metric 3DGS, meshes, collision parts, source images, and masks are included.

## Demonstration videos

Each approximately one-minute video contains **two complete successful episodes**, played faster for presentation. The layout is chin RGB (top left), wrist fisheye RGB (top right), side RGB (bottom left), and a moving elevated point-cloud view (bottom right).

| Item | Video | Playback |
| --- | --- | --- |
| Screwdriver | [Watch / download](docs/videos/screwdriver_two_episodes_60s.mp4) | 2.27x |
| Pliers | [Watch / download](docs/videos/pliers_two_episodes_60s.mp4) | 2.25x |
| Wrench | [Watch / download](docs/videos/wrench_two_episodes_60s.mp4) | 2.41x |

All three compact demonstration videos are included directly in `docs/videos/`. The original recorded training data remains at its native timing.

## Pipeline

1. Prepare object images and inspect foreground masks.
2. Reconstruct Gaussian appearance and meshes with SAM 3D Objects.
3. Calibrate metric dimensions and prepare collision geometry.
4. Import robot geometry, assemble the MuJoCo room/table/totes scene, and configure cameras and control assumptions.
5. Map successful initial positions and yaw angles through IK screening and complete physics rollouts.
6. Sample fresh poses near observed successful support, including supported angles in partially successful XY regions.
7. Retain audited full pick-and-place trajectories and render synchronized RGB views.
8. Adapt the saved observations/actions to a policy-training format in a separate, later stage.

### Roles of the main tools

- **SAM 3D Objects:** image-conditioned object reconstruction. Masks in this project are prepared by background segmentation and reviewed; SAM 3D is the 3D reconstruction stage, not a claim that every mask was generated automatically by SAM.
- **MuJoCo:** rigid-body/contact physics, robot kinematics, trajectory execution, state replay, and native robot/room rendering.
- **gsplat / PyTorch:** rigid-body Gaussian rendering of the reconstructed tools, totes, and table, composited with native MuJoCo visuals using approximate expected-depth occlusion.
- **Blender:** optional geometry inspection and offline rendering tools. Blender 4.5.3 LTS was smoke-tested; the recorded three-camera RGB dataset is rendered by MuJoCo/gsplat, not Blender.
- **NumPy / SciPy:** sampling, geometry, Jacobian IK, neighborhood queries, and analysis. FFmpeg handles review-video assembly and validation.

## Environment and assets

Run commands from the project root on Linux. The tested workstation has one RTX 5090. Local runtime snapshots are in `tools/simulation-requirements.lock.txt`, `tools/sam3d-runtime.freeze.txt`, and `tools/source-revisions.json`. These are records of the working installation, not a universal one-command installer.

Two Python environments separate lightweight physics (`.sim-env`) from GPU reconstruction/rendering (`.sam3d-env`). The rendering environment needs compatible CUDA-enabled PyTorch, gsplat, MuJoCo/EGL, Pillow, imageio, and FFmpeg. Reconstruction additionally uses the SAM 3D dependency stack and its checkpoints. Obtain upstream code, model weights, and robot assets under their applicable access and license terms; model weights and upstream source trees are not vendored here. Curated reconstructed assets are included, and native robot/room runtime files are distributed separately.

For the lightweight environment, the existing snapshot can be used as a starting point:

```bash
python3 -m venv .sim-env
.sim-env/bin/python -m pip install -r tools/simulation-requirements.lock.txt
```

Install the planner additions with `.sim-env/bin/python -m pip install -r tools/planner-requirements.txt`. The GPU environment requires the upstream SAM 3D installation procedure and compatible compiled extensions; the freeze file documents the tested environment rather than guaranteeing compatibility on every platform.

### Download runtime scene assets

```bash
gh release download v1.0.0 --repo kaushikb258/Real2Sim-SAM3D \
  --pattern runtime_scene_assets.tar.gz --pattern SHA256SUMS
# Check the runtime archive against SHA256SUMS before extraction.
sha256sum --check --ignore-missing SHA256SUMS
tar -xzf runtime_scene_assets.tar.gz
.sim-env/bin/python scripts/prepare_workspace.py --check
.sim-env/bin/python scripts/prepare_workspace.py --initialize-collection
```

The archive supplies native Digit/gripper meshes and the room texture. `configs/runtime_scene_assets.json` records each file and its SHA256. Initialization copies the published finite-study support labels and frozen scenes, rewrites their original root paths for this checkout, and refuses to overwrite an existing collection. It starts neither simulation nor training. Legacy research scripts may still require their historical study outputs; the bootstrap supports the documented collection path.

### SAM 3D weights and reconstruction setup

Weights are **not included**. Request access and download them from **[facebook/sam-3d-objects on Hugging Face](https://huggingface.co/facebook/sam-3d-objects)**. Follow the [official SAM 3D Objects setup](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md) for its environment and compiled dependencies. The tested source revision is recorded in `tools/source-revisions.json`.

```bash
git clone https://github.com/facebookresearch/sam-3d-objects.git
cd sam-3d-objects
git checkout f91db411c50efee93d8db7aeb323885650f6f722
cd ..
hf auth login
hf download facebook/sam-3d-objects --local-dir sam-3d-objects/checkpoints/hf-download
mv sam-3d-objects/checkpoints/hf-download/checkpoints sam-3d-objects/checkpoints/hf
hf download Ruicheng/moge-vitl model.pt --local-dir models/moge-vitl
```

The reconstruction script expects `sam-3d-objects/checkpoints/hf/pipeline.yaml` and `models/moge-vitl/model.pt`. Existing metric assets allow simulation without rerunning reconstruction or downloading these weights. Reconstruction skips assets with an existing `reconstruction/result.json`; to reconstruct an included asset again, first back up its reconstruction directory and remove that completion marker. Raw reconstruction outputs are intentionally excluded from Git.

## Running the workflow

### Reconstruct and inspect assets

With source images/catalog entries and the SAM 3D runtime/checkpoints available:

```bash
.sam3d-env/bin/python scripts/prepare_sam_inputs.py
# Inspect outputs/mask_review.jpg before reconstruction.
.sam3d-env/bin/python scripts/reconstruct_assets.py --asset stanley_stht60039
```

`calibrate_scene_assets.py`, `calibrate_tools.py`, and `build_tool_collision.py` implement metric calibration and collision preparation. Review generated dimensions and thin geometry before using them for physics. `render_splats.py` and `export_novel_views.py` support visual inspection.

Optional Blender environment check (replace the executable path with your installation):

```bash
blender --background --python scripts/blender_smoke.py
```

Robot/scene construction scripts include `import_digit_v4.py`, `build_digit_scene.py`, and `benchmark_digit.py`. The accepted collection uses frozen scenes and controller settings from the studies, rather than rebuilding a scene with potentially different defaults.

### Identify green and yellow regions

The mapping studies retain failed starts as well as successful placements. Position and orientation both matter: an XY location with some successful angles does not imply all angles will work there.

| Item | Completed mapped poses | Full placements | Ordered grasp strategy |
| --- | ---: | ---: | --- |
| Screwdriver | 24,000 | 3,014 | Black-handle midpoint |
| Pliers | 24,000 | 440 | Handle A 20%, A 25%, then B 40% |
| Wrench | 4,504 | 631 | Handle 20%, then 80% |

The wrench study stopped early at the requested 4,504 poses; its historical output directory still contains `24000` in its name. Grasp retries reset the identical initial pose. The pliers study uses a provisional 100 g mass, wrench 170 g, and screwdriver 70 g; these are the studied simulation configurations.

Entry points are `study_xy_yaw_24000.py`, `study_dewalt_best3_24000.py`, and `study_stanley_wrench_best2_24000.py`, with corresponding plotting/audit scripts. They depend on earlier frozen scene, grasp, and home-pose artifacts. Do not run them as fresh standalone examples without those prerequisites: some create new output directories and intentionally reject existing ones.

Green denotes observed successful full pick-and-place support. Yellow/partial regions contribute only their observed successful angle neighborhoods. These finite maps do not establish a guaranteed continuous feasible zone. See [GREEN_ZONES.md](GREEN_ZONES.md) for coordinate conventions, denominators, parameters, and study provenance.

### IK planning and physics validation

The active Digit controller is in `benchmark_digit.py`. It uses damped Jacobian IK for position/orientation targets, bounded joint updates, and finite simulation joint ranges. `refined_pickup_workspace.py` screens candidate pregrasps and vertical descent paths; `digit_home_motion.py` handles collision-checked home-to-pregrasp motion. The study configuration uses up to 48 starts per vertical orientation, 600 IK iterations, and 5 mm path waypoints.

Passing IK is only a screening result. Execution must also establish a physical grasp, lift and hold the object, transport it, release it, and leave it settled inside the destination. Rollouts use contact physics, not an artificial object attachment. A successful release may drop the object into the tote; it is not necessarily a gentle supported set-down.

### Collect fresh demonstrations

`collect_green_zone_data.py` samples fresh proposals near successful map support: a bounded 2 mm XY disk and +/-2 degrees yaw. Nearest-neighbor checks use periodic yaw and reject proposals closer to failed support. Frozen 20 mm XY cells reserve validation/test neighborhoods. The collected 6,000 demonstrations use training-support cells; held-out evaluation remains a later step.

Initialize from the published support labels and scenes (only once, after extracting runtime assets):

```bash
.sim-env/bin/python scripts/prepare_workspace.py --initialize-collection
```

For a small physics-only run in that newly initialized collection:

```bash
.sim-env/bin/python scripts/collect_green_zone_data.py --item screwdriver --target 1
```

To render available successful trajectories:

```bash
PATH="$PWD/.sam3d-env/bin:$PATH" MUJOCO_GL=egl \
  .sam3d-env/bin/python scripts/render_green_zone_data.py --item screwdriver --limit 1
```

The full orchestrator is `run_green_zone_collection.py`: two CPU physics workers and one GPU renderer, progressing sequentially through screwdriver, pliers, and wrench to 2,000 successful recordings each. It resumes existing results and never launches training. The existing local collection is already complete; do not rerun `--prepare` against it.

### Saved episode format

Each accepted episode contains:

| File | Contents |
| --- | --- |
| `rgb.tar` | Ordered chin RGB, wrist fisheye RGB, and side RGB JPEGs at 10 Hz |
| `robot_state_actions.npz` | Native 50 Hz state/action data, action intervals, image-to-state indices, timestamps, camera poses, and stage labels |
| `privileged_replay.npz` | Full simulator state for reproducible review/re-rendering; excluded from policy observations |
| `metadata.json` | Task text, source pose/candidate, calibration and audit metadata |
| `READY.json` | Verification of complete recording and full pick-and-place success |

Chin/side images are 640x360; wrist images are 360x360 with the configured 180-degree equidistant fisheye projection. Robot state contains 13 joint coordinates. Desired joint targets and applied actuator controls are recorded distinctly, with explicit action time intervals. No RealSense depth is recorded.

### Review videos and point clouds

`render_episode_quad.py` combines the three saved RGB streams with replay-derived point clouds. `preview_hybrid_depth.py` uses the same reconstructed table, tote, and tool appearance as the recordings, alongside native robot/floor/wall surfaces. The point cloud is reconstructed from simulated expected depth, not measured sensor depth; gaps and edge artifacts can remain.

Example using an existing screwdriver episode:

```bash
PATH="$PWD/.sam3d-env/bin:$PATH" MUJOCO_GL=egl \
  .sam3d-env/bin/python scripts/render_episode_quad.py \
  --item screwdriver --episode 0 --sequence-index 1 --speed 2.2716666667
```

Select only episodes whose audits and READY markers pass. The final showcase manifest records source episodes, playback speeds, camera position, and video validation. Presentation speed changes do not modify the underlying training recordings.

## Future pi0.5 policy training

These demonstrations can be adapted for **pi0.5** fine-tuning using **chin RGB + wrist fisheye RGB**, robot proprioception, and task text as inputs, with recorded robot actions as targets. Side RGB is for review, not a policy input. Object state and other privileged simulator information must remain outside the policy observation.

A model-specific dataset adapter, action normalization/chunking, observation/action alignment checks, and training/evaluation configuration still need to be implemented and validated. The planned single-RTX-5090 approach is LoRA; the local OpenPI revision has a JAX LoRA path. This is a training plan, not a claim of a trained policy, measured training memory, or demonstrated sim-to-real transfer. Training requires a separate explicit go-ahead.

## Keeping the repository lightweight

Git stores source, frozen support labels/configuration, documentation, source photos/masks, and curated metric SAM 3D assets. Model weights, all 6,000 episode recordings, environments, caches, raw reconstruction duplicates are excluded. The three approved MP4 demonstrations are included; native robot/room runtime assets are a separate release download. See [THIRD_PARTY.md](THIRD_PARTY.md) for provenance and upstream terms.
