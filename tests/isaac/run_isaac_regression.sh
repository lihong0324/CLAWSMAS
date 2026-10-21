#!/usr/bin/env bash
# Isaac Sim headless 回歸測試（見 isaac_regression.py 開頭的說明）
#
#   ./tests/isaac/run_isaac_regression.sh            # 約 4 分鐘；最後印 [RESULT] PASS / FAIL
#   ISAAC_SIM_DIR=~/isaacsim6.0.1 PORT=50690 ./tests/isaac/run_isaac_regression.sh
#
# 完整紀錄存在 tests/isaac/isaac_regression.log（不進 git）。
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAAC_SIM_DIR="${ISAAC_SIM_DIR:-$HOME/isaacsim6.0.1}"
LOG="$HERE/isaac_regression.log"

# python.sh 不能在 conda 環境裡跑；setsid = 自己一個 process group，結束時整組收掉（Isaac 會開很多子程序）
setsid env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_SHLVL -u PYTHONPATH -u PYTHONHOME PYTHONUNBUFFERED=1 \
    "$ISAAC_SIM_DIR/python.sh" "$HERE/isaac_regression.py" "${PORT:-50690}" > "$LOG" 2>&1 &
PG=$!
trap 'kill -- -$PG 2>/dev/null' EXIT

for _ in $(seq 1 600); do                  # 最多等 10 分鐘
    sleep 1
    grep -qa "^\[RESULT\]\|Traceback" "$LOG" && break
    kill -0 $PG 2>/dev/null || break
done
sleep 3
kill -- -$PG 2>/dev/null; sleep 2; kill -9 -- -$PG 2>/dev/null
trap - EXIT

grep -a "^\[CHECK\]\|^\[RESULT\]\|Traceback\|Error:" "$LOG" | grep -v platforminfo
grep -qa "^\[RESULT\] PASS" "$LOG"
