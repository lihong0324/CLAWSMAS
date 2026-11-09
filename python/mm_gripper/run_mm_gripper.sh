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
#   MM_GIFT         掃碼換禮物伺服器（gift_server.py）：1 = 一起啟動（預設）、0 = 不啟動
#   MM_GIFT_PORT    伺服器埠號（預設 50580）；手機掃儀表板上的 QR code 連進來
#   MM_GIFT_BACKEND auto（預設：找得到 TRELLIS 環境就用 TRELLIS，否則照片盒子）/ trellis / photo
#   MM_TRELLIS_BASE / MM_TRELLIS_PYTHON   TRELLIS 研究資料夾與其 venv 的 python（預設 ~/Desktop/3d_point_cloud/research/model_comparison）
#   MM_GIFT_ARGS    額外傳給 gift_server.py 的參數，例如 "--no-warm --max-faces 30000"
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
GIFT_PID=""
if [[ "${MM_GIFT:-1}" != "0" ]]; then
    # 掃碼換禮物：手機上傳照片 -> TRELLIS 3D 模型 -> 換掉桌上禮物的外觀（物理不變）。TRELLIS 另開子程序，
    # 權重閒置時放 CPU，顯示記憶體留給 Isaac Sim；沒有 TRELLIS 環境或顯存不夠時自動改用「照片盒子」
    GIFT_PORT="${MM_GIFT_PORT:-50580}"
    # shellcheck disable=SC2086
    "$MM_PYTHON" "$HERE/gift_server.py" --port "$GIFT_PORT" --backend "${MM_GIFT_BACKEND:-auto}" ${MM_GIFT_ARGS:-} &
    GIFT_PID=$!
    MM_ARGS="${MM_ARGS:-} --gift-url http://127.0.0.1:$GIFT_PORT"
fi
trap 'kill $ISAAC_PID $GIFT_PID 2>/dev/null || true' EXIT

echo "Isaac Sim 啟動中（PID $ISAAC_PID），手勢端會一直等到 Isaac 端回應..."
cd "$HERE"
# shellcheck disable=SC2086
"$MM_PYTHON" gesture_controller.py --source "$SRC" ${MM_ARGS:-}
