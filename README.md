# mm-gesture-control

MM 課的手勢遙控遊戲：用相機拍雙手，透過 UDP 控制 Isaac Sim 裡的 FR3 七軸手臂 + 三指夾爪。

原本放在 [Three_jaw_clamp](https://github.com/lihong0324/Three_jaw_clamp) 的 `python/mm_class`、`python/mm_gripper`，
獨立成這個專案；目錄結構維持一樣，所以腳本裡的相對路徑都不用改。

## 目錄結構

```
.
├── mm_demo.usd                     # 遊戲場景（手臂 + 三指夾爪；桌子 / 物體由 mm_gripper_setup.py 執行時加進 session layer）
├── v2_frankaFR3_3Fingers.usdz      # 機器人資產包，mm_demo.usd 用相對路徑引用（要跟它放在同一層）
├── python/
│   ├── isaac_cjk_font.py           # python.sh 啟動時讓 omni.ui 面板顯示中文
│   ├── mm_class/                   # 手勢遙控遊戲：右手搖桿、左手油門控制手臂，吃金幣小遊戲（見其 README）
│   └── mm_gripper/                    # 手勢遙控夾爪版：手的位置（含深度）-> 手臂、手指彎曲 -> 三指夾爪，
│                                   # MediaPipe / YOLO26 / fusion 後端（見其 README）
└── tests/                          # 離線測試（不需要相機 / 模型 / Isaac Sim）
```

## 需求環境

- [Isaac Sim](https://developer.nvidia.com/isaac/sim) 6.0.1（預設裝在 `~/isaacsim6.0.1`，可用 `ISAAC_SIM_DIR` 覆寫）
- 手勢 / 相機端用 conda 環境 `mm_game`（mm_class 與 mm_gripper 共用），套件見各資料夾的 `requirements.txt`

## 快速開始

### 手勢遙控互動遊戲 (mm_class)

用 DroidCam 拍雙手控制 `mm_demo.usd` 裡的手臂：右手 = 搖桿（前後左右）、左手 = 油門（上下），
相機畫面上有操控圖示與吃金幣小遊戲。安裝與執行方式見 [python/mm_class/README.md](python/mm_class/README.md)：

```bash
./python/mm_class/run_mm_game.sh <手機 IP 或 /dev/videoN 或 mouse>
```

### 手勢遙控夾爪版 (mm_gripper)

右手在空間中怎麼移，手臂就怎麼移（左右 / 上下 / 前後，前後用手掌在畫面上的大小推算深度）；
大拇指 / 食指 / 中指彎曲 = 三指夾爪的 C / A / B 爪跟著彎（三指固定 120° 對稱）；
左手握拳 = 離合、比食指 = 轉視角。桌上有方塊 / 圓柱 / 長條，夾起來放進目標區得分。
手部關鍵點可以用 MediaPipe（預設）或自己訓練的 YOLO26-pose。見 [python/mm_gripper/README.md](python/mm_gripper/README.md)：

```bash
./python/mm_gripper/run_mm_gripper.sh <手機 IP 或 /dev/videoN 或 usb 或 mouse>
```

## 測試

```bash
conda activate mm_game
python -m pytest tests -q
```

## 協作

第一次設定：

```bash
git clone https://github.com/lihong0324/mm-gesture-control.git
cd mm-gesture-control
conda create -n mm_game python=3.11 -y && conda activate mm_game
pip install -r python/mm_gripper/requirements.txt     # 完整步驟（含 opencv 重裝）見 python/mm_gripper/README.md「安裝」
python -m pytest tests -q                          # 確認環境正常
```

- 專案放在哪個資料夾都可以，腳本只用相對路徑。Isaac Sim 不在 `~/isaacsim6.0.1`、conda 不在 `~/miniconda3`
  的話，用環境變數 `ISAAC_SIM_DIR` / `MM_PYTHON` 指定（見 `run_mm_gripper.sh` 檔頭）。
- 開發流程：從 `main` 開分支（例如 `feature/xxx`、`fix/xxx`），改完跑 `python -m pytest tests -q`，
  再開 Pull Request 合回 `main`，不要直接推 `main`。
- `mm_demo.usd` 是二進位檔，git 沒辦法合併：要改場景先跟其他人說一聲，避免兩個人同時改。
  桌子 / 物體 / 目標區是 `mm_gripper_setup.py` 執行時才加進去的，改這些只要改程式，不用動場景檔。
- 手部校正檔 `calib/hand_calib.json`、參數面板存檔 `calib/tuning.json` 是每個人自己的，不進 git。

## 版控規則

| 內容 | 進 git？ | 說明 |
|---|---|---|
| `python/mm_gripper/models/yolo26n-hand.pt` | 是 | 自己訓練的 YOLO26 手部權重，clone 下來就能用 YOLO 後端 |
| 其他 `models/`（`hand_landmarker.task`、`yolo26n-pose.pt`） | 否 | 第一次執行 / 訓練時自動下載 |
| `python/mm_gripper/runs/` | 否 | YOLO 訓練紀錄（重新訓練用 `python/mm_gripper/train_yolo_hand.py`，資料集下載到 `~/datasets/hand-keypoints`） |
| `python/mm_gripper/calib/` | 否 | 個人手部校正 / 參數面板存檔 |
| `python/mm_gripper/recordings/` | 否 | 相機錄影（`compare_backends.py` 用），檔案很大 |

## 授權

私有專案，尚未設定授權條款。
