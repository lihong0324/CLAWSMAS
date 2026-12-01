#!/usr/bin/env bash
# 螢幕 1：Isaac Sim 夾爪場景；螢幕 2：前置鏡頭 + 完整操作 HUD。
# ./python/mm_gripper/run_mm_dual_screen.sh [--dry-run | --list-monitors] [usb | mouse | 相機來源]
# MM_SIM_MONITOR / MM_CAMERA_MONITOR：primary / secondary / 編號（從 1 起）/ 接頭名稱。
# MM_SIM_GEOMETRY / MM_CAMERA_GEOMETRY：手動指定 WIDTHxHEIGHT+X+Y（必須一起設定）。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DISPLAY_PYTHON="${MM_PYTHON:-python3}"
SRC=usb
DRY_RUN=0
SOURCE_SET=0
LIST=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --list-monitors) LIST=1 ;;
        --help|-h)
            echo "用法：$0 [--dry-run | --list-monitors] [usb | mouse | 相機來源]"
            echo "MM_SIM_MONITOR=primary MM_CAMERA_MONITOR=secondary（也可用編號或接頭名稱）"
            echo "MM_SIM_GEOMETRY / MM_CAMERA_GEOMETRY 可一起指定 WIDTHxHEIGHT+X+Y"
            exit 0 ;;
        --*) echo "不認得的參數：$arg（使用 --help 查看用法）" >&2; exit 2 ;;
        *)
            if (( SOURCE_SET )); then
                echo "只能指定一個相機來源" >&2; exit 2
            fi
            SRC="$arg"; SOURCE_SET=1 ;;
    esac
done
if (( LIST )); then
    exec "$DISPLAY_PYTHON" "$HERE/display_layout.py" --list
fi

layout_args=(--sim-monitor "${MM_SIM_MONITOR:-primary}" --camera-monitor "${MM_CAMERA_MONITOR:-secondary}")
if [[ -n "${MM_SIM_GEOMETRY:-}" || -n "${MM_CAMERA_GEOMETRY:-}" ]]; then
    layout_args+=(--sim-geometry "${MM_SIM_GEOMETRY:-}" --camera-geometry "${MM_CAMERA_GEOMETRY:-}")
fi
# 先驗證配置；偵測失敗時不啟動任何一端。不要用 process substitution，否則讀不到失敗狀態。
layout="$("$DISPLAY_PYTHON" "$HERE/display_layout.py" "${layout_args[@]}")"
mapfile -t geometry <<< "$layout"
export ISAAC_ARGS="${ISAAC_ARGS:-} --dashboard --window-geometry ${geometry[0]} --fullscreen"
export MM_ARGS="${MM_ARGS:-} --ui dashboard --mode play --window-geometry ${geometry[1]} --fullscreen"
echo "Isaac Sim 夾爪場景：${geometry[0]}（遊玩儀表板／F11 切換全螢幕）"
echo "前置鏡頭與操作資訊：${geometry[1]}（來源 $SRC，F 切換全螢幕，Q 離開）"
if (( DRY_RUN )); then
    printf 'ISAAC_ARGS=%s\nMM_ARGS=%s\n' "$ISAAC_ARGS" "$MM_ARGS"
    exit 0
fi
exec bash "$HERE/run_mm_gripper.sh" "$SRC"
