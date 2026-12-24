> Historical working notes. See [README.md](README.md) for the current published workflow and status.

# Real2Sim project status

The 13 SAM 3D reconstructions are complete: ten tools, the workbench, and separate blue and gray totes. The first hybrid scene preview is available. A first contact-based screwdriver transfer has completed and its 17.6-second review video is rendered. **It remains a draft, not accepted training data. No trained policy exists yet.**

## Generated artifacts

- `assets/catalog.json`: ten tool and three scene asset manifests with image provenance and dimensions.
- `assets/<asset>/reconstruction/gaussians_raw.ply`, `mesh_raw.glb`: SAM 3D outputs.
- `gaussians_metric.ply`, `mesh_metric.glb`, `mesh_metric.obj`, `calibration.json`: metric versions and scale assumptions for all 13 assets.
- `splat_views.jpg`, `splat_turntable.mp4`: actual Gaussian render previews for each asset.
- `outputs/reconstructed_assets.jpg`: contact sheet.
- `outputs/scene_preview/overview.png`, `head_rgb.png`, `right_wrist_rgb.png`: static hybrid appearance preview.
- `outputs/review/draft_episode_000/`: first physics-transfer review recording, including overview video, head/wrist RGB, auxiliary depth and validation metadata. Rendering completed; see `logs/draft-episode-render.log`.
- Tool `collision/` directories: CoACD convex decompositions. These remain provisional pending contact/grasp validation.

## Installed and verified

- SAM 3D Objects official code (`sam-3d-objects/`), revision recorded in `tools/source-revisions.json`.
- SAM checkpoint: 31 files, 13,167,431,508 bytes, size-verified against Hugging Face metadata (`logs/sam3d-download-verification.json`).
- `.sam3d-env`: RTX 5090 inference and gsplat rendering passed; PyTorch 2.8.0+cu128, Kaolin 0.18.0, PyTorch3D 0.7.9 built for sm_120. Overlay over the project-local `.runtimes/sam-base` copy; the original shared environment remains unchanged.
- Local MoGe weights verified; DINO parameters load from the SAM checkpoints without an extra pretrained download.
- MuJoCo 3.17.0 in `.sim-env`; physics stepping and headless EGL rendering passed.
- Blender 4.5.3 LTS under `tools/`; archive checksum and background Cycles rendering passed.
- Official Unitree G1 + Dex3 sources in `vendor/unitree_ros` and `vendor/unitree_mujoco`.
- Official OpenPI code in `vendor/openpi`. π0.5 base checkpoint is complete: all 29 files passed MD5 verification (`models/pi05_base/DOWNLOAD_COMPLETE.json`). Both OpenPI submodules are checked out at their pinned revisions.

## Simulation and recording

`scene/layout.xml` fixes the pelvis, legs, waist and unused left arm. Seven right-arm joints and seven Dex3 hand joints remain active. Open tote shells use both external and internal listing dimensions. The table uses its lowest listed height, 30.625 inches. Gravity, friction, actuator limits, contact solving and native shadows are enabled.

`TASK_SPEC.json` records the agreed task: one of ten tools per episode, completely inside the robot-relative right half of the blue tote, transferred to the gray tote with contact-based grasping. Privileged state and IK drive the teacher. Head and right-wrist RGB plus proprioception and language are intended policy inputs. Depth is auxiliary only. A sample episode must be reviewed before bulk generation.

`recording.py` saves synchronized RGB, depth, intrinsics, camera poses, timestamps and robot commands. Privileged simulator replay state is separate. The recorder supports both native MuJoCo RGB and the rigid-body Gaussian compositor in `hybrid_renderer.py`. A two-frame artificial-pose smoke test verified moving splat transforms and synchronized recording (`outputs/setup/hybrid_recording_smoke`); this is not a physical episode. Depth uses MuJoCo geometry, which can differ from Gaussian surfaces.

`ik.py` checks endpoint feasibility with joint limits and penetration penalties. It is not a collision-checked motion planner. `diagnose_real_tool.py` exercises the reconstructed screwdriver with convex collision geometry and physical contact only. Its latest diagnostic lifts, transfers, releases and settles the screwdriver inside the gray tote. Whole-tool source/destination containment and settling checks pass; peak contact penetration is about 1.93 mm. Minor hand contacts with the tote rims and provisional dynamics remain, so outputs are explicitly unaccepted for training. No weld, teleport or artificial grasp attachment is used.

## Limitations requiring validation

- Single-image reconstruction does not establish hidden geometry or physical properties. All reconstructions require shape review.
- Slotted screwdriver: the source specifies a 4-inch shaft; overall length is estimated from image landmarks, not measured.
- Klein stripper: photographed open pose differs from nominal closed-tool length, making scaling provisional.
- Drill bit: uniform length scaling yields about 9 mm width rather than the specified 6.35 mm; its reconstructed end also has an artifact. Repair and review are required before physical use.
- Tool masses and friction values are placeholders, not measured product values. Collision decomposition is capped at 16 hulls and can exceed the requested concavity tolerance.
- Table/tote Gaussian envelopes are fitted to dimensions; tote collision interiors use separate specified dimensions. Appearance/collision alignment needs further inspection.
- Robot contact exclusions extend up to three ancestor links to avoid overlaps in imported collision envelopes. Non-adjacent and environment collisions remain enabled; exclusions need review before accepting demonstrations.
- Head and wrist camera mounts/FOV are simulation approximations, not calibrated physical RealSense models. Duplicate robot collision surfaces are hidden to avoid visual overlap.
- Hybrid preview uses splat appearance with native robot/room and proxy-cast shadows. Expected splat depth provides approximate occlusion; it is not fully relit photorealistic rendering.

## Next work

Review the draft, improve arm/rim clearance, and calibrate physical parameters. `sample_spawn.py` provides seeded geometric proposals with entire-tool right-half containment; these still require settling, IK and collision checks. Then implement seeded episode randomization, dataset export, π0.5 fine-tuning and held-out evaluation.

## Relation to LEGS

[LEGS, sections 3 and appendix G](https://arxiv.org/html/2606.01458) separates physics from appearance, records reusable motion, uses privileged procedural primitives, and retains verified successes. Its main renderer uses a scanned Gaussian background with mesh foreground; its controller is whole-body SONIC. This project keeps the separation and verification principles but uses the requested SAM-generated splats for movable assets, fixed-body arm control, and an added wrist camera. Those changes require independent validation; the paper's performance does not establish performance here.

Novel-view images are saved in `/home/kb/Real2Sim/novel_views`: 13 per-item four-view PNGs and a combined overview JPG.

## Project location

The canonical root is `/home/kb/Real2Sim`. The former Documents project directory and Desktop image folder have been moved here. SAM 3D, MuJoCo, Blender, OpenPI/π0.5, Unitree sources, models, images, scripts, logs, outputs and project-local Python runtimes are contained here.

- `.runtimes/sam-base`: local Python 3.10/PyTorch base for `.sam3d-env`.
- `.runtimes/python311`: local base for `.sim-env`.
- `.runtimes/python314`: local base for `.hf-download-env`.
- `.cache`: local Torch/DINO, Gaussian extension and subsequent SAM runtime caches.

System GPU drivers, CUDA toolkit and operating-system libraries remain system installations. Existing shared Conda environments were preserved; this project now uses its local runtime copies. Historical logs may contain the former path.


## Planner corrections under validation (2026-12-18)

Nine legacy episodes are verified/rendered in `outputs/episodes_10`; Stanley slip-joint pliers remain unsuccessful after 1,890 logged trials across changing controllers. These are development counts, not fixed-policy success rates. Existing accepted episodes have not been regenerated with the corrections below.

User requests a vertical Cartesian descent above an assumed center along the long axis, slowing near the object. For pliers, target one handle instead of both. `scripts/com_approach.py` implements these target choices and a monitored vertical approach (40 mm/s cruise, 8 mm/s final approach, slowing across 60–30 mm clearance). It rejects actual horizontal errors above 5 mm, premature tool displacement, unreachable waypoints, and excess penetration. `scripts/check_com_approach.py` saves bounded checks under `outputs/com_approach_checks`. Current checks fail pregrasp alignment; this controller is not validated or the default generator yet.

User also requests grip force based on product weight. Existing fingers use position servos with fixed torque limits, not weight-adaptive contact-force control. Klein 11046 manufacturer mass verified at 122 g and added to its asset manifest. Future generated models now read known manifest masses; other tool masses remain explicitly provisional. Historical scenes/episodes retain their original masses. Remaining work: verify net tool weights (exclude shipping/set weights), add contact-force and slip feedback with joint torque limits, account for off-center grasp moments, validate vertical reachability, then regenerate episodes. A weight/friction calculation alone does not establish grasp stability.


## Corrected tote order and current scene

Blue tote is on the robot's LEFT (+Y), gray tote on its RIGHT (-Y); both long axes parallel to the table long axis. Centers are (0.45,+0.325,0.777875) and (0.45,-0.325,0.777875), yaw 90 degrees. The source region is the robot-relative right half of BLUE: world Y 0.05195 to 0.325, toward the central gap/gray tote. Geometric spawn containment checked for all 10 tools; right-arm reachability still needs trajectory validation. Corrected previews: outputs/scene_preview_blue_left_hd.

Current layout uses official G1 mode-15 Dex1-1 model with two coupled sliding fingers, original 20 N per-slide actuator limits, and mesh-derived opening constrained to approximately 5.88–85 mm. Old Dex3 episode generator is blocked for the new model. No new Dex1 pick-and-place success has been verified yet. Static previews are 1920x1080, future triple-view videos configured to 1280x720 per camera. Room has CC0 texture materials, baseboards, and new lighting; provenance is in assets/room_materials/sources.json. Historical videos retain their original layout and hand.

Placement update: source is blue-right and destination gray-left (robot-relative). New sample_transfer_plan.py supplies paired poses with 8 mm boundary margins and a near-robot/central-gap bias. All 100 geometric pairs (10 seeds x 10 tools) passed containment; IK and grasp/placement physics remain unvalidated for Dex1.

Latest layout: tote rims touch (zero gap, no overlap). Pair shifted 4 cm toward robot right: blue Y=+0.2648, gray Y=-0.3448. Both remain on table. Four offsets compared using bounded endpoint IK (outputs/layout_offset_checks/results.json); -4 cm passed 2/8 sampled endpoints, same as centered, with lower aggregate error. This is preliminary and does not establish a higher episode success rate. New preview: outputs/scene_preview_touching_totes_hd.


## Dex1 controller audit and fixed benchmark (2026-12-18)

Active path: scripts/benchmark_dex1.py; seven right-arm actuators plus two coupled Dex1 slide actuators, official joint limits and per-jaw force caps. Legacy Dex3 generator rejects the Dex1 model. Pickup descent is vertical, capped at 40 mm/s, tapering from 60 to 30 mm above the tool top to 8 mm/s, with final stopping deceleration. Actual tracking is checked separately.

Fixed benchmark: 10 seeded attempts per tool, 100 total, touching totes and current near-robot placement bias. All failures counted; no replacement retries. Results: 0/100 successes. Failure counts: {"pregrasp_ik_unreachable": 99, "descent_tracking_error": 1}. This does not demonstrate a layout improvement; no matched old-layout baseline was run. Controls are migrated but successful Dex1 pick/place is not yet validated. Most failures occur in pre-grasp IK; solve_pose rejection is not proof of physical unreachability.

Protocol, seeds, scene/controller hashes, per-attempt results and per-tool counts: outputs/dex1_benchmark_v1/. Masses remain mostly provisional. Controller copied the tool axis before projection to avoid modifying MuJoCo state.


# Dex1 reachability diagnosis

The fixed-body model can reach all 10 sampled target positions if gripper orientation is unconstrained. This does not mean those poses are collision-free or suitable for grasping. With the required vertical orientation and tested tool-aligned jaw orientation, only the two near-grey targets pass pose and collision checks. An independent bounded SciPy least-squares solver, using rotation-vector errors and 12 deterministic starts, reproduces the source difficulty. This is a diagnostic sample, not an episode success-rate benchmark.

A geometric bound confirms that the first failed screwdriver target cannot be reached vertically in the current scene. The sum of shoulder-to-wrist link translations is 0.415394 m, an optimistic upper bound. With the 0.1815 m wrist-to-grasp offset pointing down, the wrist must be directly above the object. The sampled source requires 0.4324 m shoulder-to-wrist distance at pre-grasp and 0.4392 m at grasp, exceeding that bound. Removing joint limits alone cannot resolve these two target poses.

Freeing jaw yaw helps some near-blue positions but does not make the sampled source reachable. Lower blue poses also reveal tote-wall and robot self-collision constraints. Wrist joint limits are active in several solutions. The original IK cross-product orientation residual also has a 180-degree degeneracy, but an independent rotation-vector solver did not resolve the source geometry.

The scene preview grasp site is 0.1715 m from the wrist whereas the benchmark deliberately overrides it to 0.1815 m near the fingertips. This 10 mm discrepancy should be unified when calibrating the controller. It cannot explain the entire 100-attempt failure rate; the sampled source exceeds the conservative chain bound even with the preview offset.

No tote positions, joint limits or contact rules were changed for this diagnosis. Preserve vertical final descent and its 8 mm/s near-object speed. Next, evaluate a closer reachable source region and arm clearance through the tote opening, then validate one complete contact-based episode before another success-rate benchmark.

Files: results.json (position/full-pose/collision diagnostics and geometric bound), free_yaw_results.json (vertical axis with free jaw yaw). The scripts are scripts/diagnose_dex1_reach.py and scripts/diagnose_dex1_free_yaw.py.


# Matched lateral-offset benchmark

100 attempts per offset (10 per tool), identical seeds and controller. All failures counted. Positive offsets below mean robot-right; blue remains left of grey, totes touching.

| Rightward offset | Successful episodes | Passed pre-grasp planning |
|---|---:|---:|
| 4 cm | 0/100 | 1/100 |
| 8 cm | 0/100 | 4/100 |
| 12 cm | 0/100 | 9/100 |
| 14 cm | 0/100 | 13/100 |

## Failure counts

- 4 cm: pregrasp_ik_unreachable: 99, descent_tracking_error: 1
- 8 cm: pregrasp_ik_unreachable: 96, cartesian_ik_unreachable: 3, descent_tracking_error: 1
- 12 cm: pregrasp_ik_unreachable: 91, endpoint_tracking_error: 1, cartesian_ik_unreachable: 6, descent_tracking_error: 2
- 14 cm: pregrasp_ik_unreachable: 87, endpoint_tracking_error: 1, cartesian_ik_unreachable: 10, descent_tracking_error: 2

## Validation and limitations

Same 100 tool/seed pairs, identical spawn orientations, spawn translations equal offset differences, identical controller hash, touching totes fully on table.

End-to-end simulated pick/place from initialized pregrasp; no parked-arm approach; provisional masses; current controller only. Pregrasp passes are NOT successful episodes.

No evidence of increased end-to-end success unless successful episodes are recorded. Saved scenes and per-attempt logs are in the neighboring dex1_offset_*cm directories.

Active layout set provisionally to 14 cm robot-right after the comparison, because it had the highest pre-grasp pass count. This is 10 cm farther right than the previous 4 cm layout; full pick/place remains unvalidated. Totes touch and remain fully supported by the table.


# Table height comparison

Same 100 asset/seed pairs, spawn XY and rotations; only vertical translation changes. Same controller hash, fixed 14 cm robot-right offset, touching totes. All relative heights and clearances translated equally.

| Tabletop height | Increase | Pre-grasp passes | Successful episodes |
|---|---:|---:|---:|
| 77.8 cm | +0 cm | 13/100 | 0/100 |
| 82.8 cm | +5 cm | 3/100 | 0/100 |
| 87.8 cm | +10 cm | 0/100 | 0/100 |

## Failures

- +0 cm: pregrasp_ik_unreachable: 87, endpoint_tracking_error: 1, cartesian_ik_unreachable: 10, descent_tracking_error: 2
- +5 cm: pregrasp_ik_unreachable: 97, endpoint_tracking_error: 1, descent_tracking_error: 1, cartesian_ik_unreachable: 1
- +10 cm: pregrasp_ik_unreachable: 98, source_containment: 2

Baseline outcomes reproduce prior 14 cm offset run: True.

Current controller; initialization at pregrasp rather than a parked-arm path; mostly provisional masses. IK rejection does not prove mathematical unreachability. Initial robot/object settling is part of each attempt.

Raised configurations are saved under outputs/dex1_height_plus5cm/scenes/ and outputs/dex1_height_plus10cm/scenes/. These scenes contain full collision geometry; Gaussian visual bindings must translate by the same table rise if rendered.

Conclusion: raising the table by 5 or 10 cm did not improve episode success and reduced pregrasp passes with unchanged table-relative clearances. Active canonical scene remains at 0.777875 m tabletop height and 14 cm robot-right offset; raised test scenes are preserved.

User confirms the successful office setup used Agility Robotics Digit with BOTH torso and base fixed. Do not attribute the difference to Digit using whole-body motion. Exact Digit version, arm/gripper geometry and office distances are not yet known.


## Digit migration and development tests — 2026-12-19

User confirmed Digit V4, fixed torso/base, GenRobot DAS device mounted on the robot, chin RGB plus wrist fisheye, and authorized plausible simulation-only assumptions for missing parameters. This supersedes earlier notes about unknown Digit version or needing hardware calibration before simulation tests.

Downloaded NVIDIA's Digit V4 USD (metadata V4 Alpha) and official GenRobot DAS Controller V3 flange URDF/meshes. Imported right-arm geometry/kinematics with seven arm joints; body/legs/left arm fixed. Source references and import diagnostics are in vendor/digit_v4 and scene/digit_v4. Active environment routing is scene/active_environment.json; legacy G1 scene/layout.xml remains available.

Moved candidate Digit 3 cm toward the table: no static table penetration at 0 or 3 cm; 5 and 8 cm caused overlap. This is a static-clearance choice, not a controlled proof that moving closer improves success.

Current repeatable development batch: **28/100 complete successes** (10 attempts per tool), under biased source placement and orientations, not a held-out generalization estimate. Per-tool: DeWalt pliers 0/10; Klein stripper 6/10; Milwaukee lineman pliers 0/10; Milwaukee 6-inch wrench 0/10; Milwaukee 10-inch wrench 0/10; drill bit 4/10; Stanley wrench 5/10; Stanley slotted screwdriver 7/10; Stanley multi-bit screwdriver 6/10; Stanley slip-joint pliers 0/10. Report: outputs/digit_evaluation_100/report.md. All failures counted.

Earlier digit_v12 configuration: 10/30 successes across six tool types, including Milwaukee lineman pliers. A later grip-preload experiment: 14/50 across five types; it did not solve the difficult tools. Keep these runs separate rather than pooling tuning attempts into one rate. scripts/benchmark_digit.py restored to the 100-attempt configuration; each study stores its own controller source, scenes, protocol, and results.

Assumptions: +/-2.8 rad arm limits; arm PD 2500/100 proximal and 700/30 distal; torque caps100/25 Nm; source gripper mimic linkage and assumed rubber pads; 1 ms physics, consistent 2 ms contact response; approximate torque-to-grip-force mapping and mostly estimated masses. Shoulder-socket and connected-linkage exclusions compensate convex-envelope overlap. See scene/digit_v4/candidate_metadata.json and study protocol. No hardware-performance claim.

Actual equidistant fisheye compositor implemented from six square cubemap renders. Analytic ray-color test passes (<1 color-level max error). Chin/wrist mount and intrinsics remain assumed. Saved high-resolution first-success video: outputs/digit_review/first_success_three_views.mp4, 3840x784, 10fps, 38.1s, chin RGB | wrist fisheye RGB | room side. It uses earlier digit_v3 Klein success, explicitly labeled in preview_provenance.json. SAM3D Gaussian assets composited with native room/robot. Both policy-view image streams saved for this rendered episode; later successful trajectories are not all rendered yet.

Success requires suspended two-finger hold, transfer, release, whole-tool left-half-grey containment and stable settling. No object weld/attachment/teleport is used during motion. Arm initialization at pregrasp is still a limitation; parked-to-pregrasp trajectories remain unvalidated. Independent saved-state audits cover vertical pose, approach XY, hold height, final containment and fixed-body/no-weld model structure.

Not complete: ten distinct successful tools in one configuration, the requested all-ten video, full RGB training dataset conversion, pi0.5 training/evaluation. Remaining work is gripper clearance/retention and orientation tracking, then render the retained trajectories and review before scaling data generation.


## Screwdriver focus and training hold
User explicitly requires confirmation before pi0.5 training; DO NOT start training. Focus current trials on Stanley STHT60039 slotted screwdriver. Running 20 fresh seeds in digit_screwdriver_focus_20, unchanged physical controller. Render-only fixes restore USD part materials (teal shells) and 1 mm camera near plane.

Screwdriver focus completed: 14/20 successes on fresh seeds; all14 passed saved-state audit. Failures:2 descent_tracking_error,2 vertical_orientation_tracking,1 endpoint_tracking_error,1 pregrasp_ik_unreachable. User requests one sequential video of2-3 successes: rendering attempts000/001 to review/episode_01 and episode_02, then concatenate. Chin lens moved forward to torso-local(.15,0,.50), aimed at(.60,-.12,-.30),FOV50 to clear torso. White translucent head and teal shells restored from source/material approximations.

Completed review video: /home/kb/Real2Sim/outputs/digit_screwdriver_focus_20/review/screwdriver_two_successful_episodes.mp4. Two verified screwdriver successes in sequence; 995 frames, 3840x784 at10fps. Chin torso visibility audit:0pixels in24sampled states. No pi0.5 training started.

## Fixed-home / centered-handle protocol
User requires one identical fixed home in every episode and approximate black-handle midpoint grasp. Implemented home at TCP ~(.38,-.16,1.12)m, fixed arm configuration in scene/digit_v4/fixed_home.json. Actuator-driven motion to pregrasp, direct collision-checked path or bounded RRT-Connect; no pregrasp state reset. Grasp local midpoint(.048,0,0)m; force-bearing gripper contacts restricted to central handle x=.025..073m. Whole-tool COM not claimed measured. Five validation attempts all succeeded and passed trajectory audit; all start at identical joint configuration. Earlier videos/70% baseline predate these requirements and must not be counted as new-protocol successes. Starting200balanced yaw trials with uniform XY over feasible right-half-blue placements. All failures counted. pi0.5 training remains paused.

User corrected home: gripper must begin near chest, not above totes or beside waist. Active fixed_home.json is TCP(.24,-.12,1.40)m in world frame, with open gripper; same arm qpos every trial. Superseded digit_screwdriver_angles_200 stopped after7completed trials and markedCANCELLED; exclude from new rates. The earlier full batch was subsequently deleted at user request. User away30min and explicitly asks completing all200 and reporting angle-bin pie charts. No training.



### Source boundary clearance update
User requested screwdriver spawns away from tote boundaries. Future Digit screwdriver benchmark and full-yaw studies now enforce 30 mm clearance for the entire mesh (shaft and handle) from the source half-tote bounds, replacing 8 mm. This also preserves 30 mm from the half-tote dividing line. Random XY/yaw and fixed chest home remain. Geometry validation: all 360 integer yaw angles feasible; 20 production conditioned spawns passed full-mesh clearance checks. Retired study data subsequently deleted; no new episode batch or training started.


### Pickup green zones and observed XY scatter
Mapped 360 XY/yaw grid poses under 3 cm whole-tool boundary clearance and conservative posture checks; 248 failed initial geometric fit, 16 passed all screens. All 16 selected poses then succeeded in one full physics attempt each; independent saved-state audit passed all 16. Actual maximum pickup extension ratio .89970. This is a selected pilot, not a 100% continuous-zone success claim. Outputs and scatter plots: outputs/digit_pickup_green_zones/. Ordinary screwdriver Episode initialization and angle-study scheduling now screen proposals for <=.90 extension, >=.15 rad joint margin, normalized Jacobian sigma>=.06, collision-free vertical pickup path and home route. Proposal rejections recorded; max200 draws then explicit failure. Retired study data subsequently deleted. Training remains paused.


### Dexterity constraints disabled at user request
Removed the additional 0.15 rad joint-limit-margin and 0.06 Jacobian singular-value rejection checks from future pickup screening. Both metrics remain diagnostic only. Retained <=0.90 extension ratio, 3 cm whole-tool clearance, vertical descent/lift feasibility and collision checks, and home-route feasibility. Ordinary IK joint bounds remain. Historical maps, source snapshots, and 16/16 pilot results retain their original policy; no new episode batch run for this change.


### Full-yaw reach-margin study in progress
User authorized another 200 physical episodes and revised scatter plots, with reachability and 3 cm boundary margins; no dexterity rejection constraints. Running outputs/digit_screwdriver_reach_margin_200, seed2026123100, balanced12 yaw bins. Hard angle bins required screening continuation and varying IK/RRT seed with proposals; accepted seed is persisted as planner_seed and reproduced during execution. Fixed-seed accepted poses remain valid and preserved. Original geometry remains unchanged (digit_base X=.03). A read-only +3/+5 cm diagnostic helped a 15-degree pose, and an isolated +5 cm physical check succeeded, but these layout changes were NOT applied to this study or saved scene. Completion driver scripts/complete_reach_margin_run.py runs screening continuations, physical episodes, audits and plots. Training paused.


### Revised 200-episode study COMPLETE: 196/200 (98%)
All 200 physical episodes completed, with 16–17 attempts in each of twelve yaw bins across0–360 degrees. 196 successes,3 transfer IK failures after grasp,1 handle-grip failure. No physical failures replaced. All200 fixed-home audits and all196 independent success audits passed. Dex constraints disabled; reach ratio<=.90,3 cm whole-tool boundary inset, vertical pickup feasibility and home-path screening retained. Scene geometry and physics were unchanged during this study. Adaptive proposals and persisted/reused planner seeds were needed for hard angle bins; at least21,112 proposals recorded, plus interrupted searches. This is selected-pose performance, not uniform-workspace success. Folder outputs/digit_screwdriver_reach_margin_200 contains revised scatter plots, full_blue_tote_xy.png, angle pies, report.md, raw trajectories and audits. No robot/table move was applied. pi0.5 training remains paused.

### Retired study removed at user request
Deleted the earlier chest-home study data and all derived comparison plots. Do not display or regenerate that retired result. The current 196/200 study, its raw trajectories, audits, and full-blue-tote scatter remain. Further XY exploration should use spatially balanced sampling; the current cloud is conditioned on screening and adaptive proposals. No new runs or training started.

### Workspace boundary exploration completed
User prioritizes locating green zones over success rates. Balanced 400-attempt run saved in outputs/digit_pickup_boundary_400: 341 pre-motion screen rejections, 59 executed, 58 completed successfully. These are not 400 moving episodes. Coarse planning grid in outputs/digit_pickup_boundary tested 2016 XY/yaw poses. User then requested plot vertical coordinates below -0.05 m; explicitly interpreted as world X<0.40 (plot horizontal=0.1648-worldY, vertical=worldX-0.45). Dense scan outputs/digit_pickup_near_edge covers 336 XY cells, 24 yaw angles, two planner seeds per clearance-valid pose. 8064 poses checked, 152 initial-clearance-valid, 64 planning passes across 19 XY cells. Feasible plot vertical centers -0.10275 to -0.05480 m; lateral centers 0.11215 to 0.17066 m. Not a filled feasible rectangle. New plot near_edge_boundary.png uses green for any feasible angle, darker by fraction of clearance-valid angles; red for no planning pass, gray for no sampled yaw fitting clearance. No new physical episodes in dense scan; no policy training. All reach, clearance, home-path and vertical-pickup checks retained; dexterity gate remains disabled.

### Refined IK map and matched failure replay complete
User asked finer cells and more IK effort, then prioritized checking identical earlier failed poses and requested scatter plots while away. All work finished. New screen_refined in scripts/refined_pickup_workspace.py uses 300 IK iterations, 24 starts per equivalent vertical orientation, checks complete descent/lift collisions and extension <=0.90 plus fixed-home path before accepting each candidate. No dexterity rejection, no scene changes. benchmark_digit.py only gained optional ik_max_iterations attribute; its default remains100. The new search is used for diagnostic maps/replays, not silently substituted into ordinary production Episode planning.
First selection audit found one of24 extension-rejected poses had an acceptable other vertical orientation (attempt27). Matched replay then preselected23 earlier rejection poses by category/attempt order from retained400study (not retired deletedstudy). Original screen rejected all23 on replay; refined screen recovered attempt78, which completed physical pick-and-place and passed independent saved-state audit. Other22 remain rejected. Paths: outputs/digit_refined_matched_replay/{matched_pose_scatter.png,report.md,results.jsonl,saved_state_audit.json}. No failure replacement.
Refined full right-half map outputs/digit_pickup_refined:34x28=952XY cells (~1cm),24yaw samples=22848poses,2148initialclearance-valid,555planningpasses across131XYcells. Max accepted extension .89992449. Raw records unique and complete, audit passed. Saved refined_boundary.png/pdf, refined_xy_scatter.png/pdf, refined_by_yaw.png, report.md, candidate configurations in map.jsonl. Green means >=1 yaw planning-feasible; shade by fraction of initial-clearance-valid tested yaws. Red means no planner solution found, gray no yaw fitsclearance. Not a guarantee of contact grasp, nor proof red geometrically impossible. Global green coordinate extents not a filled rectangle. No smoothed forced curve. Grid and yaw differ from earlier maps, so compare cautiously.
All scan and replay processes finished; no training started. All files under Real2Sim. User focus remains identification of green region, not aggregate success rate.

### Dense lower-strip scan, 400 physical episodes, and current robot render COMPLETE
User requested more cases with finer planner for plot Y<-0.05, then at least400 actual episodes, then plot X>=0.02. Coordinates remain plot horizontal=0.1648-worldY; vertical=worldX-0.45. New scan outputs/digit_pickup_refined_near_edge_5mm covers24x56=1344XY cells (~4.8mm),48yaw angles(7.5deg),64512poses. Refined planner unchanged:300iterations,24starts per vertical orientation, full descent/lift/reach/home-route checks; no dexterity rejection. 1470initialclearance-valid poses;829planningpasses at103XYcells. Feasible plot horizontal .0999558.. .1779701, vertical -.1003563..-.0523979; not a filled rectangle. Lower-X area WAS tested: X.02-.06 had9216/9216 clearance exclusions; X.06-.10 had10360 clearance exclusions,6 planner rejects,2passes. Physical constraints were not relaxed to force wider region. Gray geometry exclusions distinct from red planner rejection.
Ran400 actual physics episodes outputs/digit_near_edge_400_physics, round-robin over all103acceptedXYcells with random yaw order, no duplicateXY/yaw or failure replacement. All400 executed home transit and meet requestedX>=.02,Y<-.05. 398verified black-handle pickups/suspendedholds;2grasp-establishment failures.385full-task successes;13additional pickup successes failed later (11IK,1orientationtracking,1endpointtracking). Independent saved-state audit passed400homes/regions,385fullsuccesses,13additionalpickup successes.101cells had all tested pickups succeed;2cells had mixed outcomes. These are conditioned-on-planning candidates, not uniform workspace trials. Rawtrajectories, schedule, protocol, analysis, report and audits saved. Plot near_edge_boundary_and_400_pickups.png/pdf distinguishes planning map and physicalpickup scatter. Focus remains greenzone, not headline successrate.
User also requested one current robot image while runs continued. Saved1920x1080 outputs/digit_current_preview/digit_current_scene.png, shown in commentary. Current whiteface/tealDigit, GenRobotgripper,table,blue/grayGaussian totes. Savedphysical above_handle pose from matchedreplay78. Preview-onlyfilllighting added forvisibility, no simulatorgeometry/controlchanges. Script render_current_digit_image.py and metadata retained.
All runs, plots, and audits finished; no background processes remain, no pi0.5training. Everything under /home/kb/Real2Sim.

### Fresh uniform1000 study COMPLETE
User requested1000fromscratch, continuousuniform plotX .02.. .25 and plotY -.15.. .10, fullrandomyaw. Then explicitly requested moreIK/finerplanner. Preliminary300iter batch was stopped and moved to outputs/digit_uniform_xy_1000_superseded_300iter with CANCELLED.json; exclude those results. Final outputs/digit_uniform_xy_1000 uses seed202612241000,1000IID XY/yaw starts, predeclared schedule, no conditioning orreplacement. Refinedscreen now supports optional path_step(default.01); thisrun uses600IKiterations,48starts per verticalorientation,5mm descent/lift waypoints. Physical IK600too. Samefixedhome/verticalslowdescent/centralblackhandle/reach.90/clearance.03; dexterityrejectionoff. All3coordsindependentlyuniform;plot5mmcellsareaggregationonly,notquantizedsampling.
Finalcounts:1000sampledstarts,840clearance rejects(838initial,2settled),129planner rejects,31physicalepisodes.31verifiedpickups/suspendedholds;28fullpickandplace successes.3laterfailures:2cartesianIK,1verticalorientationtracking. All1000exactlymatchsaveduniformschedule;31physicaltrajectories and28finalplacements independentlyauditedpassed. Do notcallthis1000executedepisodes:969startsrejectedbeforearmmotion,explicitlydisclosedtouserbeforelaunch. Previous trials/green poses notusedforsampling. Sourceheldgraspconfigscomputedfreshperstart.
Plotsuniform_1000_pickup_scatter.png/pdf anduniform_1000_5mm_coverage.png saved;report.md,analysis.json,protocol,schedule,rawresults,pertrialdirs(attempt_0000fourdigits),physicaltrajectories,sampling_and_trajectory_audit.json retained.801/2300five-mmplotcellssampled.31observedpickupcoordinates x.07204.. .17577,y-.07730.. .03732;theseextremaarenotfilledgreenrectangleorfullboundary. Eachpointonlyoneyaw;otherangles/unfilledcellsuntested. Imagevisuallyinspected. No ongoingruns ortraining.

### 50 failed-pose handle-offset diagnostic COMPLETE
User requested trying slightly different descent targets along screwdriver axis on~50failures. Selected50uniformrandom(withoutreplacement,seed202612250050) from129clearance-valid planner rejects in retainedfreshuniform1000study. SameobjectXY/yaw,seed,scene,home,verticaldescent,reach.90,clearance.03. Baselineoriginalhandlecenter replay rejectedall50. Tried±5mm then±10mm tool-localX offsets, alternating initialsign bysourceattemptparity;stoppedatfirstfullsuccess. SamecentralhandlecontactROI [.025,.073]m;targetlocalX .038.. .058. No shaftgraspsorrelaxedphysics. Refined600iterations/48startsperorientation/5mmwaypoints.195offsettests,5planningsolutions,5physicalexecutions,5verifiedfullpickandplace recoveries;45sourceposesstillrejected. Recoveries:656(-10mm),17(-10mm),865(-10mm),446(+5mm),423(+10mm). Independentauditsallpassed;reportedbyuniqueoriginalpose,not195trialrate. Allfailedtestsretained. Runtimegraspfunctionsmonkeypatchedonlyinsideisolatedworkers;productiondefaultmidpointunchangedafterrun.
Outputs/digit_handle_offset_failures_50 contains handle_offset_recovery_scatter.png/pdf,report.md,analysis.json,protocol,selected_failures.json,results.jsonl,rawacceptedtrajectories,saved_state_audit.json,sourcecopies. Plotinspected. Allrunsfinished;notraining.
Duringrunuseraskedwhenfingersalign: explainedwristorientedduringhome-to-pregrasptransit,checkedabovehandle,pause,verticaldescentwithorientationfixed,fingerscloseonlyattarget. Auditedall5recovered:openfingercommandsduringapproach,maximumabove-handleorientationerror0.0225deg. Fingerlinkagerotatesduringclosurebutwristdoesnotplanreorientationneartool.
UseraskedifDigitslightlytiltedtowardtable. Checkedlayout:digit_basepos(.03,0,0),identityquat;torso_basepos(0,0,1.13413446874),identityquat. NOaddedforwardlean. Chinlooksdownwardonly. Explainedsmallfixedleanmighthelpbutneedsseparatecomparison;no leanchangeappliedornewleanstudyrequestedyet.
