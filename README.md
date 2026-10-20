# mm-gesture-control

MM 課的手勢遙控遊戲：用相機拍雙手，透過 UDP 控制 Isaac Sim 裡的 FR3 七軸手臂 + 三指夾爪。

原本放在 [Three_jaw_clamp](https://github.com/lihong0324/Three_jaw_clamp) 的 `python/mm_class`、`python/mm_yolo`，
獨立成這個專案；目錄結構維持一樣，所以腳本裡的相對路徑都不用改。

## 目錄結構

```
.
├── mm_demo.usd                     # 遊戲場景（手臂 + 三指夾爪；桌子 / 物體由 mm_yolo_setup.py 執行時加進 session layer）
├── v2_frankaFR3_3Fingers.usdz      # 機器人資產包，mm_demo.usd 用相對路徑引用（要跟它放在同一層）
├── python/
│   ├── isaac_cjk_font.py           # python.sh 啟動時讓 omni.ui 面板顯示中文
│   ├── mm_class/                   # 手勢遙控遊戲：右手搖桿、左手油門控制手臂，吃金幣小遊戲（見其 README）
│   └── mm_yolo/                    # 手勢遙控夾爪版：手的位置（含深度）-> 手臂、手指彎曲 -> 三指夾爪，
│                                   # MediaPipe / YOLO26 / fusion 後端（見其 README）
└── tests/                          # 離線測試（不需要相機 / 模型 / Isaac Sim）
```

## 需求環境

- [Isaac Sim](https://developer.nvidia.com/isaac/sim) 6.0.1（預設裝在 `~/isaacsim6.0.1`，可用 `ISAAC_SIM_DIR` 覆寫）
- 手勢 / 相機端用 conda 環境（`mm_class` 或 `mm_yolo`），套件見各資料夾的 `requirements.txt`

## 快速開始

### 手勢遙控互動遊戲 (mm_class)

用 DroidCam 拍雙手控制 `mm_demo.usd` 裡的手臂：右手 = 搖桿（前後左右）、左手 = 油門（上下），
相機畫面上有操控圖示與吃金幣小遊戲。安裝與執行方式見 [python/mm_class/README.md](python/mm_class/README.md)：

```bash
./python/mm_class/run_mm_game.sh <手機 IP 或 /dev/videoN 或 mouse>
```

### 手勢遙控夾爪版 (mm_yolo)

右手在空間中怎麼移，手臂就怎麼移（左右 / 上下 / 前後，前後用手掌在畫面上的大小推算深度）；
大拇指 / 食指 / 中指彎曲 = 三指夾爪的 C / A / B 爪跟著彎（三指固定 120° 對稱）；
左手握拳 = 離合、比食指 = 轉視角。桌上有方塊 / 圓柱 / 長條，夾起來放進目標區得分。
手部關鍵點可以用 MediaPipe（預設）或自己訓練的 YOLO26-pose。見 [python/mm_yolo/README.md](python/mm_yolo/README.md)：

```bash
./python/mm_yolo/run_mm_yolo.sh <手機 IP 或 /dev/videoN 或 usb 或 mouse>
```

## 測試

```bash
conda activate mm_yolo
python -m pytest tests -q
```

## 不進版控的資料

模型權重（`python/mm_yolo/models/`、`python/mm_class/models/`）、YOLO 訓練紀錄（`runs/`）、
個人手部校正檔（`calib/`）、相機錄影（`recordings/`）都是執行時產生或自動下載，不放進 git。
YOLO26 手部模型要用 `python/mm_yolo/train_yolo_hand.py` 自己訓練（資料集下載到 `~/datasets/hand-keypoints`）。

## 授權

私有專案，尚未設定授權條款。
