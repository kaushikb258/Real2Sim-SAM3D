#!/bin/bash
set -euo pipefail
cd /home/kb/Real2Sim
.sim-env/bin/python -u scripts/study_stanley_wrench_best2_24000.py
.sam3d-env/bin/python scripts/plot_stanley_wrench_best2_24000.py
