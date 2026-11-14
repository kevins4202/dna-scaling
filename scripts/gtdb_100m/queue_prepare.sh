#!/usr/bin/env bash
set -euo pipefail
cd /home/ksong37/cis6200
source scripts/gpu7_env.sh
mkdir -p logs/gtdb-100m-v1 reports/gtdb-100m-v1 data/gtdb-100m-v1
exec 9>logs/gtdb-100m-v1/preparation.lock
flock -n 9 || exit 0
trap 'echo FAILED_PREPARATION > logs/gtdb-100m-v1/preparation-status' ERR
python -u scripts/gtdb_100m/prepare.py
