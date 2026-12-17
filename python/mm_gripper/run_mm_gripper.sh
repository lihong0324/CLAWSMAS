#!/usr/bin/env bash
# 一鍵啟動：Isaac Sim 端（mm_demo.usd + 桌子 / 物體 + 手臂 / 夾爪控制）+ 手勢 / 相機端
#
#   ./python/mm_gripper/run_mm_gripper.sh                       # MediaPipe；有接 USB 網路攝影機（Logitech C922）就用它，
#                                                         # 沒有就用 DroidCam 192.168.50.251:4747
#   ./python/mm_gripper/run_mm_gripper.sh usb                   # 一定要用 USB 網路攝影機
#   ./python/mm_gripper/run_mm_gripper.sh 192.168.1.23          # 其他手機 IP
#   ./python/mm_gripper/run_mm_gripper.sh /dev/video2           # DroidCam 虛擬攝影機
#   ./python/mm_gripper/run_mm_gripper.sh mouse                 # 沒有相機：滑鼠模擬
#   MM_ARGS="--backend yolo" ./python/mm_gripper/run_mm_gripper.sh    # 改用 YOLO26（先跑 train_yolo_hand.py）
#   MM_ARGS="--backend fusion" ./python/mm_gripper/run_mm_gripper.sh  # YOLO26 + MediaPipe 結合
#
# 可用環境變數覆寫：
#   ISAAC_SIM_DIR   Isaac Sim 安裝目錄（預設 ~/isaacsim6.0.1）
#   MM_PYTHON       手勢端的 python（預設 conda 環境 mm_game 的 python）
#   MM_ARGS         額外傳給 gesture_controller.py 的參數，例如 "--backend yolo --gain 0.8"
#   ISAAC_NICE      Isaac Sim 的優先權調低多少（預設 5；0 = 不調）
#   ISAAC_ARGS      額外傳給 launch_mm_gripper.py 的參數，例如 "--game-view"（只顯示遊玩畫面）
set -euo pipefail

SRC="${1:-auto}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 支援本機以官方封裝安裝的 Isaac，以及獨立的手勢 venv；明確指定的環境變數優先。
if [[ -z "${ISAAC_SIM_DIR:-}" && ! -x "$HOME/isaacsim6.0.1/python.sh" && -x "$HOME/Documents/Codex/isaacsim/python.sh" ]]; then
    ISAAC_SIM_DIR="$HOME/Documents/Codex/isaacsim"
fi
if [[ -z "${MM_PYTHON:-}" && ! -x "$HOME/miniconda3/envs/mm_game/bin/python" && -x "$HOME/.local/share/mm-gesture-control/venv/bin/python" ]]; then
    MM_PYTHON="$HOME/.local/share/mm-gesture-control/venv/bin/python"
fi
ISAAC_SIM_DIR="${ISAAC_SIM_DIR:-$HOME/isaacsim6.0.1}"
MM_PYTHON="${MM_PYTHON:-$HOME/miniconda3/envs/mm_game/bin/python}"

if [[ ! -x "$MM_PYTHON" ]]; then
    echo "找不到手勢端 python: $MM_PYTHON（先照 README 建立 conda 環境 mm_game，或設定 MM_PYTHON）" >&2
    exit 1
fi
if [[ ! -x "$ISAAC_SIM_DIR/python.sh" ]]; then
    echo "找不到 Isaac Sim: $ISAAC_SIM_DIR/python.sh（請設定 ISAAC_SIM_DIR 指向安裝目錄）" >&2
    exit 1
fi

# Isaac Sim 的 python.sh 不能在 conda 環境裡跑：把 conda 相關變數清掉再啟動
# nice：Isaac Sim 優先權調低一點，CPU 不夠時手勢 / 相機端先拿到（兩個同時跑時相機畫面比較不會卡）
# shellcheck disable=SC2086
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_SHLVL -u PYTHONPATH -u PYTHONHOME \
    nice -n "${ISAAC_NICE:-5}" "$ISAAC_SIM_DIR/python.sh" "$HERE/launch_mm_gripper.py" ${ISAAC_ARGS:-} &
ISAAC_PID=$!
# $ISAAC_PID 是 python.sh（bash），真正的 Isaac 是它底下的 python3：只 kill 外殼的話 Isaac 會留在背景，
# 下次再開就有兩個 Isaac 搶顯卡。先收掉子程序（Isaac 收到 SIGTERM 約 1 秒就結束），再收外殼
trap 'pkill -TERM -P $ISAAC_PID 2>/dev/null; kill $ISAAC_PID 2>/dev/null || true' EXIT

echo "Isaac Sim 啟動中（PID $ISAAC_PID），手勢端會一直等到 Isaac 端回應..."
cd "$HERE"
# shellcheck disable=SC2086
"$MM_PYTHON" gesture_controller.py --source "$SRC" ${MM_ARGS:-}
