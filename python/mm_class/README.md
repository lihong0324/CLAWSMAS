# mm_class — 手勢遙控 FR3 互動遊戲

用手機（DroidCam）拍使用者的雙手，在 Isaac Sim 的 `mm_demo.usd` 裡操控 FR3 手臂：

| 手 | 手形 | 在圓圈裡怎麼移 | 效果 |
|---|---|---|---|
| 右手（手臂） | ✊ 握拳 | 上 / 下 / 左 / 右 | 手臂 前 / 後 / 左 / 右 |
| 右手（手臂） | ☝ 只伸食指 | 上 / 下 | 手臂 上升 / 下降 |
| 左手（視角） | ✊ 握拳 | 左 / 右 | 畫面繞著手臂往左 / 右環繞 |
| 左手（視角） | ✊ 握拳 | 上 / 下 | 放大 / 縮小 |
| 任一手 | 🖐 張開 | — | 放開，該手輸出歸零 |
| 雙手 | 🖐 張開舉高 1.5 秒 | — | 手臂回原位 |

**方向跟著視角走**：「前」永遠是遠離鏡頭（往畫面裡）、「右」永遠是畫面右邊。左手把視角繞到
哪裡，右手的前後左右就跟著轉，不用在腦中換算方位。速度都是搖桿式：離圓心越遠越快，中間是死區。

為什麼這樣設計：
- 右手一隻手要管 6 個方向。最常用的前後左右給最穩、最自然的握拳；升降用「食指往上指 / 往下指」，
  直覺而且 MediaPipe 很好分辨。換手形就換軸，不用把手移到別的位置；兩種手形之間判斷不確定時
  維持原本的模式，不會一轉手就放開。
- 左手的「左右移」做成環繞而不是平移：平移會讓手臂跑出畫面中心，環繞則讓工作空間永遠在正中間，
  只是換個角度看，可以看清楚深度（金幣到底在前面還是後面）。

相機畫面上的 HUD：簡約字型（Noto Sans TC DemiLight / Regular）+ 莫蘭迪色系
（鼠尾草綠 = 手臂水平、灰玫瑰 = 升降、霧藍 = 視角、奶茶沙 = 分數 / 金幣），
另有俯視小地圖（跟著視角轉）、高度計、分數與 5 分鐘倒數。
遊戲：場景裡出現赭金色的金幣，用末端（鼠尾草綠小球 = 目標點）碰到就 +1 分。

## 系統架構

```
 手機 DroidCam ──Wi-Fi MJPEG / v4l2──▶ gesture_controller.py（conda 環境 mm_class）
                                        │ camera_source.py   背景執行緒抓最新一幀（不累積延遲）
                                        │ hand_tracker.py    MediaPipe Hand Landmarker（21 點 × 2 手）
                                        │ gesture_logic.py   左右手分配、手形判斷（張開 / 握拳 / 食指）、
                                        │                    One-Euro 濾波、死區與曲線、回原位手勢
                                        │ hud.py             畫面上的遊戲操控圖示
                                        ▼
                         UDP 50555  {"jx","jy","jz","cam_orbit","cam_zoom","event"...}   30 Hz 心跳
                                        ▼
 Isaac Sim（mm_demo.usd）── mm_setup.py ── mm_isaac_arm_control.py
                                        │ 速度積分移動目標點（加速度限制、工作空間方塊 + 可達球、
                                        │ 目標最多領先末端 6 cm、指令中斷 0.5 秒自動停；手勢端 30 Hz 心跳）
                                        │ DLS Jacobian IK（控制點 fr3_hand_tcp、姿態固定、速度前饋、
                                        │ 同時送關節位置 + 速度目標、零空間拉回初始關節角）
                                        │ 環繞相機 /World/game（看著工作空間中心，方向跟著轉）
                                        │ 金幣遊戲、目標點 / 工作空間線框標記（session layer，不改場景檔）
                                        ▲
                         UDP 回傳遙測 {"tcp","target","limit","game"...}   約 15 Hz
```

為什麼拆兩個行程：MediaPipe 跟 Isaac Sim 內建 Python 的套件（protobuf、numpy 版本）容易打架，
而且影像推論放在 physics callback 裡會拖慢模擬。拆開之後 Isaac Sim 端只用標準函式庫，
手勢端掛掉手臂也只會停住（watchdog），兩邊可以各自重啟，也可以跑在不同電腦。

| 檔案 | 執行位置 | 說明 |
|---|---|---|
| `gesture_controller.py` | conda `mm_class` | 主程式：相機 → 手勢 → HUD → UDP |
| `gesture_logic.py` | 同上 | 純 numpy 手勢邏輯（有單元測試） |
| `hand_tracker.py` | 同上 | MediaPipe 包裝，第一次執行自動下載模型到 `models/` |
| `camera_source.py` | 同上 | DroidCam / webcam / 串流網址 |
| `hud.py` | 同上 | 畫面上的操控圖示（中文字用 Noto Sans CJK） |
| `mm_protocol.py` | 同上 | UDP 協定與埠號 |
| `mm_isaac_arm_control.py` | Isaac Sim | 接指令 + IK + 遊戲（Script Editor 貼上，或由啟動腳本執行） |
| `mm_setup.py` | Isaac Sim | 只初始化手臂（停用場景裡的空殼剛體 / 舊測試標記，不改場景檔），取代 `fr3_setup.py` |
| `launch_mm_game.py` | Isaac `python.sh` | 開 `mm_demo.usd` → `mm_setup.py` → `mm_isaac_arm_control.py` |
| `run_mm_game.sh` | 終端機 | 兩邊一起啟動 |

## 安裝

### 1. 手勢端 Python 環境（只需做一次）

```bash
conda create -n mm_class python=3.11 -y
conda activate mm_class
pip install -r python/mm_class/requirements.txt
```

### 2. DroidCam（二選一）

- **Wi-Fi 直連（推薦，不需要電腦端驅動）**：手機開 DroidCam App，電腦與手機在同一個網路，
  用 App 畫面上顯示的 Wi-Fi IP 當 `--source`，例如 `--source 192.168.1.23`
  （程式會讀 `http://192.168.1.23:4747/video`）。DroidCam 同時只能給一個客戶端，
  電腦上的 `droidcam` 視窗要先關掉。
- **虛擬攝影機**：開電腦上的 `droidcam` 客戶端連上手機，`ls /dev/video*` 找到裝置後用
  `--source /dev/videoN`。如果沒有 `/dev/video*`，代表 `v4l2loopback-dc` 模組沒載入：
  `sudo modprobe v4l2loopback-dc`。

手機建議橫放、固定在螢幕上方，畫面要拍得到雙手舉到胸前的範圍；光線充足、背景不要太雜。

## 執行

**一鍵啟動**（Isaac Sim + 手勢端）：

```bash
./python/mm_class/run_mm_game.sh                 # 預設相機 192.168.50.251:4747
./python/mm_class/run_mm_game.sh 192.168.1.23    # 其他手機
```

預設相機寫在 `camera_source.py` 的 `DEFAULT_SOURCE`，手機 IP 變了改那裡。

**分開啟動**（除錯時比較方便）：

1. Isaac Sim 端（擇一）
   - 命令列：`~/isaacsim6.0.1/python.sh python/mm_class/launch_mm_game.py`
     （在 conda 環境裡要先 `conda deactivate`）
   - Script Editor：開 `mm_demo.usd` → 貼上執行 `python/mm_class/mm_setup.py` → 貼上執行
     `python/mm_class/mm_isaac_arm_control.py`
2. 手勢端：
   ```bash
   conda activate mm_class
   cd python/mm_class
   python gesture_controller.py --source 192.168.1.23
   ```

**沒有相機時**：`python gesture_controller.py --source mouse`，滑鼠在畫面右半邊 = 右手（手臂）、
左半邊 = 左手（視角）；按住左鍵 = 握拳、按住右鍵 = 只伸食指、不按 = 張開。不需要 mediapipe，
可以先驗證 Isaac Sim 端與 UDP 連線。

### 操作

- 右手放進右邊的圓圈：**握拳**上下左右移 = 手臂前後左右；**只伸食指**上下移 = 升降；圓圈中間是死區
- 左手放進左邊的圓圈：**握拳**左右移 = 環繞、上下移 = 放大縮小
- 張開手 = 放開；雙手張開舉高 1.5 秒 = 回原位
- 視窗按鍵：`空白鍵` 暫停　`H` 回原位　`C` 重設視角　`R` 重新開始遊戲　`M` 切換鏡像　`Q`/`Esc` 離開
- Isaac Sim 的「MM 手勢遙控」面板（同一組莫蘭迪配色）：連線、手臂、視角、遊戲狀態，
  以及回原位 / 重設視角 / 重新開始 / 暫停輸入按鈕
- 用 `launch_mm_game.py` / `run_mm_game.sh` 啟動時也有 Script Editor（Window > Script Editor）

### 常用參數

| 手勢端參數 | 說明 |
|---|---|
| `--stick-mode fixed/anchor` | 兩個圓固定在畫面上（預設）/ 握下去那一刻的手掌位置就是圓心 |
| `--assign side/label` | 畫面右半邊的手 = 右手（預設）/ 用 MediaPipe 的左右手標籤 |
| `--deadzone 0.25` | 死區大小（0~0.9） |
| `--host 192.168.1.50` | Isaac Sim 在別台電腦時 |

| Isaac 端參數（`mm_isaac_arm_control.py` 開頭） | 說明 |
|---|---|
| `MM_ORBIT_AZIM_DEG` / `_ELEV_DEG` / `_DIST` | 遊戲相機初始方位（0 = 在手臂前方 +X）/ 仰角 15° / 距離 1.8 m |
| `MM_ORBIT_DIST_RANGE` | 放大縮小範圍（0.9 ~ 3.2 m） |
| `MM_ORBIT_SPEED_DEG` / `MM_ZOOM_SPEED` | 左手推到底的環繞速度（75°/s）/ 縮放速度 |
| `MM_ORBIT_INVERT` | 環繞方向相反（手往右 = 畫面往右轉） |
| `MM_ORBIT_CENTER` | 環繞中心；`None` = 工作空間中心（手臂可動範圍正中間） |
| `MM_MAX_SPEED_XY` / `MM_MAX_SPEED_Z` | 推到底的速度 |
| `MM_WS_MIN` / `MM_WS_MAX` | 工作空間方塊（場景中藍色線框） |
| `MM_REACH_RADIUS` / `MM_REACH_MIN_RADIUS` | 肩到腕部中心的距離上限 0.78 / 下限 0.34（夾爪固定朝下時腕部比 TCP 高約 0.21 m）。頂到時該軸像撞牆一樣停住 |
| `MM_LOW_REACH_Z` / `MM_LOW_REACH_RADIUS` | 貼近地面時手臂接近水平伸直、重力力矩超過肩關節上限會下垂，所以 z < 0.20 時上限線性縮小到 0.75 |
| `MM_STALL_LEAD` | 末端落後目標超過 3 cm 就停止往那個方向推並回報「到達邊界」 |
| `MM_COIN_HIT_RADIUS` | 吃到金幣的距離（0.06 m） |
| `MM_GAME_ENABLED` / `MM_GAME_DURATION` | 遊戲開關 / 一局秒數 |

## 測試

```bash
python -m pytest tests/test_mm_gesture_logic.py -q   # 手勢邏輯（只需要 numpy + pytest）
```

Isaac 端在 headless 下實測過（UDP 送搖桿指令）：各方向追蹤誤差 1–3 mm、純方向移動側向偏移 ≤ 1 mm、
指令中斷後完全停住、地板限制、回原位、吃金幣計分都正常。

## 常見問題

- **畫面顯示「等待 Isaac Sim」**：Isaac 端沒在跑、沒有按 Play，或埠號不同（兩邊預設 50555）。
  `mm_isaac_arm_control.py` 印出「UDP 埠綁定失敗」代表上一次的還開著——重跑 `mm_setup.py`
  會把它關掉。
- **「DroidCam 正被其他程式使用」**：電腦上的 `droidcam` 客戶端還開著（`pkill droidcam`），或瀏覽器還開著串流頁面。
- **Isaac 面板的中文變成 ???**：用 `isaac-sim.sh` 開時中文正常，是因為 Preferences > Language 選了繁體中文
  （裝了 `omni.kit.language.traditional_chinese`）；`python.sh` 啟動用的是另一套 app 設定，沒有這個擴充。
  `launch_mm_game.py` / `launch_mm_yolo.py` 已經用 `python/isaac_cjk_font.py` 在啟動參數帶入同一組字型；如果還是 ???，先用 `isaac-sim.sh` 開一次並在
  Preferences > Language 選繁體中文，讓擴充裝到 `~/.local/share/ov/data/exts/v2/`。
- **左右相反**：預設把相機畫面左右鏡像（像照鏡子）；相機在使用者背後時加 `--no-mirror`。
- **往前 / 往上推一點就不動了**：已經到可達極限（HUD 下方出現「到達邊界」）。夾爪朝下時 FR3 從原位
  往前 / 往上沒多遠就到底，先往後或往旁邊移就有空間。`MM_REACH_RADIUS` 已經是 0.78，
  再大手臂會接近拉直、跟不上目標。
- **往下壓不下去**：夾爪碰到桌上的物體（方塊、木塊）了，這是物理碰撞；目標點最多領先末端 6 cm，
  放開就不會彈。
- **前後左右跟畫面不一致**：方向是對應遊戲相機 `game` 的畫面；Viewport 切到別的相機時就不一致，
  從 Viewport 左上的相機選單切回 `game`。
- **食指 / 握拳一直跳**：手掌正對鏡頭、手離相機 40~80 cm、光線充足最穩；比食指時其他三指要確實彎起來。
- **找不到 Script Editor**：`python.sh` 的 app 預設沒載入，兩個啟動腳本已經用 `--enable` 加上；
  其他方式啟動的話 Window > Extensions 搜尋 `script_editor` 打開。
- **畫面底部有 using droidcam.app 浮水印**：DroidCam 免費版直接燒在影像裡，App 關不掉（Pro 版才沒有）；
  不影響手勢辨識。
- **手臂移動到一半停住**：看手勢端終端機印的 `[右手 · 手臂] 放開：...` / `[相機] ... 沒有新畫面`，就知道是
  手勢判斷、追丟還是相機卡住。
- **延遲大**：DroidCam App 降到 640x480；手勢端 FPS（畫面左上）應該要 25 以上。
