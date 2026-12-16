#!/usr/bin/env bash
set -euo pipefail
pip install -r requirements.txt
python -m pytest -q
for e in exp1_markovian_projection exp2_duality exp3_hjb_cascade exp4_uniqueness \
         exp5_strong_convexity exp6_aw2_continuity exp7_calibration exp8_valuation_stability; do
  python -m exp.$e
done
