# CLAWSMAS

[![CLAWSMAS：手勢控制機器手臂夾禮物的聖誕遊戲](images/00_代表圖.jpg)](CLAWSMAS_代表圖.png)

MM 課的手勢遙控遊戲 **CLAWSMAS**：用相機拍雙手，透過 UDP 控制 Isaac Sim 裡的 FR3 七軸手臂 + 三指夾爪。

原本放在 [Three_jaw_clamp](https://github.com/lihong0324/Three_jaw_clamp) 的 `python/mm_class`、`python/mm_yolo`，
獨立成這個專案（`mm_yolo` 在這裡改名為 `mm_gripper`：預設用 MediaPipe，YOLO 只是可選的後端）。

## 遊戲畫面

| | |
|---|---|
| <img src="images/10_場景_預設視角.png" alt="預設視角"> | <img src="images/11_場景_夾著禮物到籃子上方.png" alt="夾著禮物到籃子上方"> |
| 預設視角：聖誕禮物工坊，桌上 3 個禮物、左後角是籃子 | 夾著禮物移到籃子上方，放手就得分 |
| <img src="images/14_場景_桌子正面計分.png" alt="桌子正面計分"> | <img src="images/15_場景_手臂寫字_CLAWSMAS.png" alt="手臂寫字 CLAWSMAS"> |
| 放進籃子的禮物，桌子正面的禮物盒會亮起來 | 一局結束後手臂跳舞、在空中寫出 CLAWSMAS |

外圍是一圈聖誕小鎮（左手比 V 拉遠就看得到）：

![聖誕小鎮全景](images/13_場景_聖誕小鎮全景.png)

## 系統架構

![系統架構](images/01_系統架構.png)

## 目錄結構

```
.
├── mm_demo.usd                     # 遊戲場景（手臂 + 三指夾爪；桌子 / 物體由 mm_gripper_setup.py 執行時加進 session layer）
├── v2_frankaFR3_3Fingers.usdz      # 機器人資產包，mm_demo.usd 用相對路徑引用（要跟它放在同一層）
├── python/
│   ├── isaac_cjk_font.py           # python.sh 啟動時讓 omni.ui 面板顯示中文
│   ├── isaac_realtime.py           # 啟動腳本的主迴圈：算圖太慢時多補幾步物理，模擬跟上真實時間
│   ├── mm_class/                   # 手勢遙控遊戲：右手搖桿、左手油門控制手臂，吃金幣小遊戲（見其 README）
│   └── mm_gripper/                 # CLAWSMAS 手勢遙控夾爪遊戲：手的位置（含深度）-> 手臂、手指彎曲 -> 三指夾爪，
│                                   # MediaPipe / YOLO26 / fusion 後端（見其 README）
└── tests/                          # 離線測試（不需要相機 / 模型 / Isaac Sim）
    └── isaac/                      # Isaac Sim headless 回歸測試（run_isaac_regression.sh，約 4 分鐘）
```

## 安裝

### 1. Isaac Sim

安裝 [Isaac Sim](https://developer.nvidia.com/isaac/sim) 6.0.1，預設路徑是 `~/isaacsim6.0.1`。
裝在別的地方的話，啟動前設定 `ISAAC_SIM_DIR`（例如 `export ISAAC_SIM_DIR=/opt/isaacsim`）。
Isaac Sim 端只用它自己的 Python 和標準函式庫，不需要另外安裝套件。

### 2. 手勢端 Python 環境（只需做一次）

mm_class 和 mm_gripper 共用同一個 conda 環境 `mm_game`。mm_gripper 的套件包含 mm_class 全部的套件，照下面裝好兩邊都能跑：

```bash
git clone https://github.com/lihong0324/CLAWSMAS.git
cd CLAWSMAS
conda create -n mm_game python=3.11 -y
conda activate mm_game
pip install -r python/mm_gripper/requirements.txt
# ultralytics 會另外裝 opencv-python，跟 mediapipe 的 opencv-contrib-python 互相覆蓋 cv2，最後重裝一次 contrib：
pip install --force-reinstall --no-deps "opencv-contrib-python==$(pip show opencv-python | sed -n 's/^Version: //p')"
python -m pytest tests -q                          # 全部通過 = 環境正常
```

- 只玩 mm_class 的話，`pip install -r python/mm_class/requirements.txt` 就夠了（不用 ultralytics，也不用重裝 opencv）。
- conda 不在 `~/miniconda3` 的話，啟動前設定 `MM_PYTHON` 指向環境裡的 python
  （例如 `export MM_PYTHON=~/anaconda3/envs/mm_game/bin/python`）。
- 第一次執行時會自動下載 MediaPipe 手部模型到 `models/`；YOLO26 手部權重 `yolo26n-hand.pt` 已經在 git 裡，
  不用自己訓練（要重新訓練見 [python/mm_gripper/README.md](python/mm_gripper/README.md#yolo26-後端選用訓練步驟)）。
- 中文字型：HUD 用 Noto Sans CJK，沒有的話 `sudo apt install fonts-noto-cjk`（沒裝也能跑，字會變成英文 / 問號）。

### 3. 相機（擇一）

- **USB 網路攝影機**（Logitech C922 等）：插上就好。mm_gripper 預設會先找 USB 攝影機，也可以用 `usb` 指定。
- **手機 DroidCam，Wi-Fi 直連**（推薦，不需要電腦端驅動）：手機開 DroidCam App，電腦與手機在同一個網路，
  用 App 畫面上顯示的 Wi-Fi IP 當相機來源，例如 `192.168.1.23`（程式會讀 `http://192.168.1.23:4747/video`）。
  DroidCam 同時只能給一個客戶端，電腦上的 `droidcam` 視窗要先關掉。
- **手機 DroidCam，虛擬攝影機**：開電腦上的 `droidcam` 客戶端連上手機，`ls /dev/video*` 找到裝置後用
  `/dev/videoN`。沒有 `/dev/video*` 代表 `v4l2loopback-dc` 模組沒載入：`sudo modprobe v4l2loopback-dc`。
- **沒有相機**：用 `mouse` 以滑鼠模擬雙手，可以先確認 Isaac Sim 端與 UDP 連線。
- **PS5 手把**（手勢不好操控的人用）：用 `gamepad`，USB 或藍牙接上就好，不用相機、不用校正和教學。

  | 手把 | 動作 |
  |---|---|
  | 右搖桿 | 手臂 前後左右（推多少走多快） |
  | R2 / L2 | 手臂 上 / 下 |
  | ✕ / ○ | 夾爪 合 / 開 |
  | 左搖桿 | 視角：左右 = 環繞、上下 = 放大縮小 |
  | OPTIONS | 同空白鍵：開始 / 換下一位 / 暫停 |
  | △ / □ | 手臂回原位 / 視角回預設 |
  | PS 鍵 | 顯示 / 關閉問卷 QR code（同鍵盤 S） |

  PS4、Xbox 手把也可以（按鍵位置一樣）。需要 `pygame`（已在 requirements.txt）。

  **遊戲中隨時切換手勢 / 手把**：用相機開遊戲（例如 `usb`、`0`），按鍵盤 **J** 或手把的 **CREATE** 鍵切換。
  換成手把時手臂停在原地、夾著的禮物不會掉，也不跑手部辨識（比較省 CPU）；換回手勢時右手、左手要先放回圓圈。
  用 `gamepad` 開（沒有相機）就只能用手把。

相機建議固定在螢幕上方，畫面要拍得到雙手舉到胸前的範圍；光線充足、背景不要太雜。
預設的手機 IP 寫在各資料夾 `camera_source.py` 的 `DEFAULT_SOURCE`，手機 IP 變了改那裡，或啟動時直接帶 IP。

### Windows

已在 Windows 11 + Isaac Sim 5.1（`C:\isaac-sim-5.1`）+ Anaconda 測過。環境照上面第 2 步建，最後多一步：

```powershell
conda env config vars set PYTHONUTF8=1 -n mm_game    # 避免 cp950 解碼錯誤
```

單一螢幕測試建議用測試面板（筆電鏡頭）：環境檢查、鏡頭預覽、單螢幕遊玩、左右分割模擬雙螢幕、
只開 Isaac / 只開手勢端、離線測試、全部停止都在同一個視窗；紀錄存在 `%TEMP%\clawsmas_logs`。

```powershell
python\mm_gripper\run_test_ui.bat
```

也可以直接用 `.bat` 啟動（`.sh` 需要 bash / `nice` / Isaac 的 `python.sh`，Windows 不能用）：

```powershell
python\mm_gripper\run_mm_gripper.bat              # 筆電內建 / 第一台鏡頭（裝置 0）；其他台用 1、2 ...
python\mm_gripper\run_mm_gripper.bat mouse        # 沒有相機
python\mm_gripper\run_mm_dual_screen.bat --list-monitors
python\mm_gripper\run_mm_dual_screen.bat --dry-run usb
python\mm_gripper\run_mm_dual_screen.bat usb      # 接外接螢幕後：螢幕 1 = Isaac、螢幕 2 = 鏡頭 + HUD
```

Isaac Sim / conda 不在預設位置的話，設 `ISAAC_SIM_DIR` / `MM_PYTHON`。中文字型用微軟正黑體，音效用 PowerShell 播放。

- 鏡頭用 Media Foundation 讀（DirectShow 在筆電鏡頭 720p 只有 10 fps）。
- 雙螢幕要交換（Isaac 放外接螢幕）：`setx MM_SIM_MONITOR secondary`、`setx MM_CAMERA_MONITOR primary`，
  `run_mm_dual_screen.bat` 會直接讀這兩個設定，不用重開 VS Code。
- Isaac 每秒最多畫 30 張（筆電顯卡不會一直滿載）：`MM_ISAAC_FPS=60` 改成 60，`0` = 不限。所有平台都套用。
- **省電模式**（筆電太燙時）：測試面板勾「Isaac 省電模式」，或 `set MM_ECO=1` 後再跑 `.bat`（Linux：`MM_ECO=1 ./run_mm_gripper.sh ...`，
  或 `launch_mm_gripper.py --eco`）。每秒 20 張、Viewport 半解析度、關掉反射 / 半透明 / 環境光遮蔽 / 間接光；
  物理、夾取、計分都不變，只是畫面比較糊。設定在 `python/isaac_eco.py`。
- B 鍵 = 雙手回預設位置：左右手都要放回自己的圓圈才重新生效（左右手認錯時也用它），手臂不動；H 才是手臂回原位。

## 快速開始

### 手勢遙控互動遊戲 (mm_class)

用 DroidCam 拍雙手控制 `mm_demo.usd` 裡的手臂：右手 = 搖桿（前後左右）、左手 = 油門（上下），
相機畫面上有操控圖示與吃金幣小遊戲。操作方式見 [python/mm_class/README.md](python/mm_class/README.md)：

```bash
./python/mm_class/run_mm_game.sh <手機 IP 或 /dev/videoN 或 mouse>
```

### CLAWSMAS：手勢遙控夾爪遊戲 (mm_gripper)

右手在空間中怎麼移，手臂就怎麼移（左右 / 上下 / 前後，前後用手掌在畫面上的大小推算深度）；
大拇指 / 食指 / 中指彎曲 = 三指夾爪的 C / A / B 爪跟著彎（三指固定 120° 對稱）；
左手握拳 = 離合、比食指 = 轉視角。桌上有方塊 / 圓柱 / 長條，夾起來放進籃子得分。
手部關鍵點可以用 MediaPipe（預設）或自己訓練的 YOLO26-pose。見 [python/mm_gripper/README.md](python/mm_gripper/README.md)：

![遊戲流程與操作](images/02_遊戲流程與操作.png)

完整的操作說明：[images/03_操作說明.png](images/03_操作說明.png)、[CLAWSMAS_操作說明.pdf](CLAWSMAS_操作說明.pdf)

```bash
./python/mm_gripper/run_mm_gripper.sh <手機 IP 或 /dev/videoN 或 usb 或 mouse>
```

雙螢幕使用：主螢幕全螢幕顯示 Isaac Sim 夾爪場景，第二螢幕顯示前置 USB 鏡頭與完整操作資訊：

```bash
./python/mm_gripper/run_mm_dual_screen.sh usb
```

可選擇或交換螢幕；啟動前先用 `--dry-run` 檢查配置。
詳見 [雙螢幕設定](python/mm_gripper/README.md#雙螢幕)。

夾爪場景預設為聖誕禮物工坊（樹、燈串、禮物與雪地）。用 `MM_SCENE_THEME=classic` 可切回原場景；
詳見 [聖誕場景](python/mm_gripper/README.md#聖誕場景)。

## 測試

```bash
conda activate mm_game
python -m pytest tests -q
```

## 協作

先照上面的「安裝」做一次，跑 `python -m pytest tests -q` 確認環境正常。

- 專案放在哪個資料夾都可以，腳本只用相對路徑。Isaac Sim / conda 不在預設位置的話，用環境變數
  `ISAAC_SIM_DIR` / `MM_PYTHON` 指定（見 `run_mm_gripper.sh` 檔頭）。
- 開發流程：從 `main` 開分支（例如 `feature/xxx`、`fix/xxx`），改完跑 `python -m pytest tests -q`，
  再開 Pull Request 合回 `main`，不要直接推 `main`。改到 Isaac 端（夾爪、物理、夾取、籃子、物體）的話，
  再跑一次 `./tests/isaac/run_isaac_regression.sh`（headless，最後一行 `[RESULT] PASS` 才算通過）。
- `mm_demo.usd` 是二進位檔，git 沒辦法合併：要改場景先跟其他人說一聲，避免兩個人同時改。
  桌子 / 物體 / 籃子是 `mm_gripper_setup.py` 執行時才加進去的，改這些只要改程式，不用動場景檔。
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
