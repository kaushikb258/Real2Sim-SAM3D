#!/bin/bash
set -euo pipefail
cd /home/kb/Real2Sim
while systemctl --user is-active --quiet real2sim-render-dewalt-best3.service; do sleep 10; done
.sim-env/bin/python -u scripts/study_stanley_wrench_sweep.py
.sam3d-env/bin/python scripts/report_stanley_wrench_sweep.py
