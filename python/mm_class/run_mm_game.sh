#!/usr/bin/env bash
# 一鍵啟動：Isaac Sim 端（mm_demo.usd + 手臂控制）+ 手勢 / 相機端
#
#   ./python/mm_class/run_mm_game.sh                     # 預設 DroidCam 192.168.50.251:4747
#   ./python/mm_class/run_mm_game.sh 192.168.1.23        # 其他手機 IP
#   ./python/mm_class/run_mm_game.sh /dev/video2         # DroidCam 虛擬攝影機
#   ./python/mm_class/run_mm_game.sh mouse               # 沒有相機：滑鼠模擬（左鍵握拳、右鍵食指）
#
# 可用環境變數覆寫：
#   ISAAC_SIM_DIR   Isaac Sim 安裝目錄（預設 ~/isaacsim6.0.1）
#   MM_PYTHON       手勢端的 python（預設 conda 環境 mm_class 的 python）
#   MM_ARGS         額外傳給 gesture_controller.py 的參數，例如 "--stick-mode anchor"
set -euo pipefail

SRC="${1:-192.168.50.251:4747}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAAC_SIM_DIR="${ISAAC_SIM_DIR:-$HOME/isaacsim6.0.1}"
MM_PYTHON="${MM_PYTHON:-$HOME/miniconda3/envs/mm_class/bin/python}"

if [[ ! -x "$MM_PYTHON" ]]; then
    echo "找不到手勢端 python: $MM_PYTHON（先照 README 建立 conda 環境 mm_class，或設定 MM_PYTHON）" >&2
    exit 1
fi

# Isaac Sim 的 python.sh 不能在 conda 環境裡跑：把 conda 相關變數清掉再啟動
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_SHLVL -u PYTHONPATH -u PYTHONHOME \
    "$ISAAC_SIM_DIR/python.sh" "$HERE/launch_mm_game.py" &
ISAAC_PID=$!
trap 'kill $ISAAC_PID 2>/dev/null || true' EXIT

echo "Isaac Sim 啟動中（PID $ISAAC_PID），手勢端會一直等到 Isaac 端回應..."
cd "$HERE"
# shellcheck disable=SC2086
"$MM_PYTHON" gesture_controller.py --source "$SRC" ${MM_ARGS:-}
