# Frozen collection inputs

These are finite green-zone support labels, failed-support coordinates, grasp annotations, fixed-home settings, and frozen MuJoCo scenes from the completed mapping studies. They do not contain any of the 6,000 recorded episodes, RGB frames, robot action trajectories, or model weights.

Use `scripts/prepare_workspace.py --initialize-collection` to create a fresh collection workspace after installing the runtime scene assets. Existing collections are never overwritten. The source mapping directory names are retained as provenance; the wrench map was finalized at 4,504 poses.
