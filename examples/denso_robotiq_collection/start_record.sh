#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec /home/ktang/anaconda3/envs/lerobot_new/bin/python -B "$script_dir/start_record.py" "$@"
