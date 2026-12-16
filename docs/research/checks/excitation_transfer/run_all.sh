#!/bin/sh
# Production + convergence sweeps for the ground-hyperfine defect; progress in log_*.txt next to this file.
set -e
cd "$(dirname "$0")"
P="uv run --no-sync python prod.py"
V10=80.0,105.9,140.2,185.7,245.8,325.5,430.9,570.5,755.3,1000.0
V3=105.9,325.5,755.3
$P full 1 1 $V10 60 300 40 50 0.1 1.0 12
$P cA 1 1 $V3 40 100 20 50 0.1 1.0 12
$P cB 1 1 $V3 40 100 20 100 0.05 0.5 12
$P cC 1 1 $V3 40 100 20 50 0.1 1.0 12 1e-4
$P cD 1 1 $V3 40 300 60 50 0.1 1.0 12
$P cE 1 0 $V3 40 100 20 50 0.1 1.0 12
$P cF 0 0 400 40 100 20 50 0.1 1.0 12
$P inf 30 30 400 20 30 10 50 0.01 0.1 12
$P inf0 0 0 400 20 30 10 50 0.01 0.1 12
$P sudden40 0 0 400 60 300 40 50 0.1 1.0 12  # zero splitting: the sudden reference (arguments from sudden40.npz settings)
uv run --no-sync python analyse.py full.npz sudden40.npz full.json
echo ALLDONE
