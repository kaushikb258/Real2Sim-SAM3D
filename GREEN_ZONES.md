# Validated green-zone datasets

Project scope: three items—Stanley slotted screwdriver, DeWalt pliers, and Stanley adjustable wrench. All three have empirical successful-pose maps. Wrench was finalized early at the user’s request; none establishes a guaranteed continuous feasible region.

## Shared pose convention and sampling requirements

Screwdriver and pliers each sampled 1,000 XY locations × 24 angles. Wrench retained 4,504 completed poses at 188 XY locations (187 × 24 angles, one × 16).
- Plot x: [0.02, 0.25] m; plot y: [-0.15, 0.10] m; yaw: [0, 360) degrees.
- Coordinate mapping: plot x = 0.1648 - world Y; plot y = world X - 0.45.
- Fixed Digit, 15-degree forward lean, right arm only, vertical slow final descent, fixed chest-side home.
- Source: right half of blue tote; destination: left half of gray tote. Whole-object source clearance: 3 cm.
- Green means successful full pick-and-place, not merely pickup. Saved samples are empirical support, not proof of a continuous feasible volume.
- Later sample fresh nearby poses using simple nearest-neighbor support in (x, y, yaw), with periodic yaw distance (0 and 360 are adjacent), bounded neighborhoods and failure-aware rejection. Validate fresh samples in physics.
- Include yellow XY regions only through their successful angle neighborhoods. Do not treat all angles there as valid.
- Do not build a probability function. Preserve success and failure data plus coordinate/controller metadata in the future Git repository.
- Training and evaluation must use fresh poses; pi0.5 training still requires explicit user confirmation.

## Stanley slotted screwdriver — STHT60039

Dataset: `outputs/digit_xy_yaw_24000/`
- Complete and audited: 24,000 poses, 3,014 full placements across 327 XY locations.
- Mass: 70 g; nominal gripper force setting: 12 N.
- Grasp near black-handle midpoint; local target [0.048, 0, 0] m.
- Interactive map: `outputs/digit_xy_yaw_24000/xy_yaw_success_3d.html`
- XY maps: `outputs/digit_xy_yaw_24000/xy_angle_success_maps.png`
- Source labels and poses: `attempts.jsonl`, `schedule.json`, `per_location_results.json` in that directory.
- Verification: `READY.json`.

## DeWalt pliers — DWHT82821

Dataset: `outputs/digit_dewalt_best3_24000/`
- Complete: 24,000 poses, 440 full placements across 106 XY locations; successful trajectories audited.
- Hypothetical mass: 100 g; nominal gripper force setting: 40 N. This map does not describe the original heavier tool.
- Ordered fallback: handle A at 20%, then A at 25%, then handle B at 40%. Reset the identical initial pose for each retry; stop at first full placement.
- Fractions measured along handle centerline from the separation/hinge end toward the free tip. A is negative local Y; B is positive local Y.
- Winning candidates: A20=405, A25=8, B40=27.
- 440/445 placements among initially clearance-valid poses; 440/441 after settled clearance; 440/24,000 across all starts.
- Success samples: `outputs/digit_dewalt_best3_24000/successful_pose_samples.json`
- Interactive map: `outputs/digit_dewalt_best3_24000/plots/green_red_3d.html`
- XY maps: `outputs/digit_dewalt_best3_24000/plots/xy_success_maps.png`
- Preserve `attempts.jsonl`, `schedule.json`, `protocol.json`, `grasp_annotations.json`, `fixed_home.json`, `final_audit.json`, and `READY.json` alongside the samples.

Nominal force settings are controller limits, not direct measurements of finger contact force.

## Stanley MaxSteel adjustable wrench — 90-947

Dataset: `outputs/digit_stanley_wrench_best2_24000/` (historical directory name; final dataset is 4,504 poses).
- User-requested early stop; 4,504 unique completed poses, 188 XY locations; 187 locations have 24 angles and one has 16.
- 631 audited full placements across 68 XY locations. W20: 438; W80: 193.
- All-start placement rate: 631/4,504 = 14.01%. Initially clearance-valid: 631/1,202 = 52.50%.
- Provisional mass 170 g, nominal force setting 40 N.
- Ordered grasp: 20% from adjustment nut toward free handle tip, then 80% after reset of identical initial pose. Unchanged contact boxes.
- Final maps: `plots/green_red_3d.html`, `plots/xy_success_maps.png`.
- Success samples: `successful_pose_samples.json`; preserve `attempts.jsonl`, `schedule.json`, `protocol.json`, `grasp_annotations.json`, `complete.json`, `READY.json`.
- Unique pose, successful-candidate physics audit, and matching candidate spawn checks passed.
- Proposed reduced continuation was never executed. Job stopped; progress monitor removed.

## Authorized collection — 2,000 successful episodes per item

User authorized 2,000 fresh successful pick-and-place demonstrations for each of screwdriver, pliers and wrench: 6,000 total. First validate one complete recording per item, then collect the remaining episodes. Use the single RTX 5090 for rendering; pi0.5 LoRA training is a later stage. The local OpenPI implementation supports LoRA via JAX, not its current PyTorch training path; actual training memory still requires a smoke test.

Required order: (1) collect and validate all 6,000 episodes including RGB/state/action data, (2) choose GitHub destination with user and push simulator code, (3) start pi0.5 LoRA training. No training during collection. GitHub destination decision deferred until collection is complete.

Sample fresh positions and periodic yaw near observed successful poses, including successful angle neighborhoods of yellow XY locations. Green/yellow plot colors summarize tested-angle success fractions; no fixed numerical zone thresholds or continuous boundary have been established. Use nearest-neighbor support and physics validation, not a fitted probability function. Balance coverage across XY/yaw neighborhoods rather than repeatedly sampling easy points. Collection v1 samples uniformly across training XY locations having successes, then across their successful yaw anchors; it includes supported yellow neighborhoods without assigning unsupported continuous-zone labels or a fixed green/yellow quota. Fresh perturbations are bounded to a 2 mm XY disk and +/-2 degrees yaw; the nearest labeled neighbor in scaled periodic XY/yaw must be successful. Frozen 20 mm XY cells reserve validation/test regions before new sampling.

Count complete successful trajectories, not attempted starts, frames, or repeated renders. Save chin RGB, wrist 180-degree fisheye RGB, side-view RGB, robot state, actions, timestamps, task text, candidate and audit metadata. Only chin and wrist images are policy visual inputs; side-view is for review. RGB is stored at 10 Hz with exact replay-state indices; native 50 Hz state/actions and their applied time intervals are retained. No time compression for training data. No RealSense or other depth maps are stored. Preserve privileged full simulator replay, scene/assets and camera calibration so synthetic depth and a top-angle point-cloud video can be generated later. Object pose is excluded from policy inputs. Reset fallback attempts are separate episodes; never join a failed attempt and a reset success into a physically continuous demonstration. Retain rejected/failed attempts separately for diagnosis.

Reserve spatial/yaw neighborhoods and randomization seeds for validation and test before generating training data; do not split adjacent video frames across sets. Evaluate fresh rollouts per object and zone. Any future physical deployment needs real-robot evaluation; simulation success does not establish sim-to-real transfer.

Collection completed locally in `outputs/green_zone_6000_v1`: 2,000 successful recordings per item, 6,000 total. A physics success counts as a complete collected episode only after all three image streams and synchronization checks have READY markers. Training remains stopped until a separate explicit go-ahead.

## Accepted release behavior

User explicitly accepts releasing the wrench above the gray tote and letting it drop in, provided it settles fully inside. This is a successful pick, transfer and release, not necessarily a gentle supported set-down. Preserve the existing success criteria; do not reject these accepted drop-in outcomes or describe them as gentle placement.
