# mm_gripper — 手勢遙控 FR3 + 三指夾爪（位置對應 + 深度 + 手指控制夾爪）

[mm_class](../mm_class/README.md) 的進化版：用手機（DroidCam）拍雙手，在 Isaac Sim 的 `mm_demo.usd` 裡
**手怎麼移、手臂就怎麼移（前後左右上下，含深度）**，**手指怎麼彎、三指夾爪就怎麼彎**，
把桌上的物體夾起來放進籃子。

| 手 | 動作 | 效果 |
|---|---|---|
| 右手 | 手掌在空間中移動 | **搖桿**（預設）：手離起點越遠，手臂往那個方向移得越快，回到起點附近就停（左右 / 上下 / 前後）；移出畫面 = 停住，**放回右邊中間的圓圈**重新起算 |
| 右手 | 大拇指彎曲 | **C 爪**彎曲（畫面上左前方那一爪） |
| 右手 | 食指彎曲 | **B 爪**彎曲（畫面上最遠的那一爪） |
| 右手 | 中指彎曲 | **A 爪**彎曲（畫面上右邊那一爪） |
| 左手 | ✊ 握拳 | （只有 `--two-hand` 雙手模式）離合：握著的時候右手才帶動手臂 |
| 左手 | ☝ 只伸食指 | 視角：左右 = 環繞、上下 = 放大縮小 |
| 雙手 | 🖐 張開舉高 1.5 秒 | 手臂回原位、視角重設（蓄力時手臂停住） |

- **手臂控制方式**（專業模式的「手臂控制方式」或 `--arm-mode rate/position` 切換，切換時從手現在的位置重新起算）：
  - **搖桿 `rate`（預設）**：手回到圓圈那一刻的位置是起點（畫面上會畫一個小圈 = 停止區、大圈 = 推到底）。
    手離起點超過 2.5 cm 手臂就往那個方向移動，越遠越快，12 cm 是最快 15 cm/s；手放回小圈裡手臂就停。
    前後另外留比較大的緩衝：手前後晃 7 cm 以內手臂不動（手掌大小推的深度比較抖），16 cm 才是最快（專業模式「前後緩衝」可調）。
    手往下移出畫面、手臂停在下面也沒關係：放回圓圈後手往上推，手臂就會一直往上，不用一次一次「搬」回來。
    每一軸分開算：只往右推，手臂不會順便往上 / 往前。最快速度、推多遠才最快都可以在專業模式調。
  - **位置 `position`**：手移多少、手臂就移多少（倍率 0.7）。手伸到底了要移出畫面、放回圓圈再繼續。
- **預設位置**：手離開畫面再回來，要先放回「預設位置」才重新生效——**右手 = 畫面右邊中間、左手 = 左邊中間**
  （畫面上會出現「右手放這裡」/「左手放這裡」的圓圈和一條指過去的線）。手掌中心要在圓圈裡**停 0.25 秒**
  （外圈跑滿，只是路過不算），那一刻就是新的起點，之後可以自由移到圓圈外面。手是從畫面邊緣進來的，一進畫面就起算的話起點永遠在邊緣，那個方向就沒有空間可以移動。
  夾爪不受影響（手還沒回到圓圈，手指照樣控制夾爪）。不想要這個行為加 `--no-home-zone`。
- **畫面上超過兩隻手**（旁邊有人、誤偵測）：模型最多找 3 隻手（`gesture_logic.py` 的 `max_hands`），再從裡面挑。已經回到預設位置的手用「延續追蹤」鎖定：
  每一幀只認離上一幀位置最近、而且在畫面寬 18% 以內的那一隻，別的手分數再高也不會搶走；正在控制的手不見時，
  別的手**不能頂替**它（手臂停住，要回到預設位置才繼續）。還沒回到預設位置的那一邊不鎖定，每一幀挑最靠近圓圈的手，
  所以旁邊有別人的手也不會卡住位置。同一隻手被偵測成兩個結果時只留一個。
- **敏感度**（位置模式）：預設倍率 0.7（手移 10 cm、手臂移 7 cm），手臂最快 0.30 m/s。執行中按 `-` / `=` 把倍率 ×0.8 / ×1.25
  （範圍 0.2~4，HUD 右下會顯示目前倍率；改倍率時會自動重新定錨，手臂不會跳）。
  另外有防抖死區：手的位置變化小於 4 mm（手掌大小推的深度是 10 mm）不會輸出，手的自然顫動不會傳到手臂。
- **前後怎麼算（深度）**：手靠近鏡頭時手掌在畫面上變大。用針孔相機模型
  `距離 = 焦距 × 手掌實際長度 / 手掌像素長度` 算出手到鏡頭的距離，再把手掌中心換算成公尺座標。
  三軸都用同一個距離換算，所以手掌長度設得不準也只差整體倍率，三軸比例還是一致。
  手掌大小取「長（手腕→中指根部）」與「寬（食指根部→小指根部）÷ 寬長比」中較大的那一個，
  手掌側過去或倒下時只會壓縮其中一軸，深度不會亂跳。
- **前 = 手往鏡頭推 = 手臂往畫面裡走**（「畫面」指 Isaac 的遊戲相機），左右上下也跟畫面一致，
  左手轉視角時方向跟著轉（同 mm_class）。習慣相反用 `--depth-invert`。
- **夾爪方向跟手一樣**：啟動時會轉第七軸（`fr3_joint7`，約 -102°），讓 C 爪在遊戲畫面的**左前方**
  （`mm_gripper_setup.py` 的 `MY_C_JAW_VIEW_DEG = 60`：0 = 正對鏡頭、90 = 正左、180 = 最遠；`None` = 不轉）。
  這樣從畫面看過去，C 爪（拇指）在左下、B 爪（食指）在中間最遠、A 爪（中指）在右邊，跟相機畫面裡的右手一樣。
  食指控制 B 爪、中指控制 A 爪是因為三爪從上面看是 C → B → A 順時針，手也是拇指 → 食指 → 中指順時針；
  想換回來把 `mm_gripper_isaac_control.py` 的 `MY_JAW_JOINTS` 裡 `"A"` / `"B"` 的值對調。
  第七軸限位是 ±172.8°，手臂移到畫面最左邊時會用到 -167°；角度設得更靠近鏡頭（例如 30）的話，
  籃子那一帶第七軸會頂到限位。長條會跟著轉成跟 C 爪垂直的方向。
- **三爪佈局固定在 120° 對稱**（A_1 = -30°、B_1 = +30°），食指中指張開或併攏都不影響；
  要改成 A/B 兩指平行對 C，把 `mm_gripper_isaac_control.py` 的 `MY_SPREAD_FIXED` 改成 ±90°。
- **手指對應夾爪**（`--grip-mode fingers` 時；預設的簡單模式是握拳 / 張開三爪一起）：C 爪 = 大拇指，跟人手一樣是「拇指對兩指」；B 爪 = 食指、A 爪 = 中指。
  每根手指分兩段：根部彎曲（MCP）→ 該爪的 `_2` 關節；中段 + 末段彎曲（PIP + DIP）→ 該爪的 `_3` 關節。
  手指讀數經過濾波 + 防抖死區（變化小於 2% 不動，張開 / 握到底直接到 0 / 1）。大拇指的彎曲度估得最抖
  （錄影重播：末段每幀跳 1.3%，其他手指 0.1~0.3%），C 爪濾得比較重、死區 5%：重播的抖動降到 0.46%，代價是慢約 75 ms。
  夾爪的 `_2` 從 -45°（開）到 15°（閉），`_3` 在「跟著根部保持指腹平行」的基準上最多再往內勾 35°
  （這些方向是 headless 實測量出來的：角度變大 = 指尖往夾爪中心收）。
- **夾爪不受手臂停住影響**：手臂停住時，夾爪照樣跟著手指。
  右手追丟時夾爪**維持最後姿態**，夾著的東西不會掉；`O` 張開、`G` 鎖住。
- **接觸限壓**：夾爪關節目標最多領先實際角度 15°。碰到物體後就算手握到底，夾持力也有上限，
  不會把物體擠飛（mm_demo.usd 夾爪驅動的阻尼幾乎是 0，執行時會調成 stiffness × 0.05，不改場景檔）。
- **給小朋友玩的設計**：
  - 物體做大、做輕、高摩擦：方塊 8.1 cm、圓柱直徑 8.1 cm 高 9.9 cm、長條 5.4×14.4×5.4 cm（原本 9 cm 那一版縮小 10%），都是 40 g，
    紅 / 黃 / 藍三種顏色；籃子內側 22 cm 見方、牆高 6 cm（有碰撞），放進去、鬆手、停下來就得分（斜靠著牆也算）
  - **簡單夾爪模式**（`--grip-mode simple`，選用；預設是每根手指分別控制）：只分「握拳 = 夾、張開 = 放」，三爪一起動；
    用食指 + 中指判斷，中間有緩衝（彎到 55% 才夾、張開到 30% 才放），手指半彎不會誤觸。
    （預設是 `--grip-mode fingers`：拇指 / 食指 / 中指分別控制三爪）
  - **套住就夾住**（`MY_GRASP_ASSIST`，預設開）：夾爪**套在物體上**（指尖比物體頂面低 2 cm 以上、物體離夾爪中心 9 cm 內）
    再握拳就夾住；**手張開到 80% 才放下**（有點黏：握得不夠緊、手指抖一下都不會掉）。做法是每一步給物體一個朝三指中間的速度（像有彈性的磁鐵），不是硬性瞬移。
    **不能懸空夾**：夾爪懸在物體上方握拳不會夾（畫面提示「再往下一點，套住物體才能夾」）；夾住後物體要能滑進三指中間，
    0.8 秒內進不來、或還沒進來就抬起手臂，就會放掉（提示「沒夾好：手張開再夾一次」，手張開過才能再夾）。
    想練真實夾取就把 `MY_GRASP_ASSIST = False`
  - **落點圓圈**：夾爪正下方的桌面上有個圓圈，灰色 = 還不能夾、**綠色 = 握拳就能夾**；相機畫面下方也會出現
    「可以夾了：握拳！」「夾住了！張開手就放下」
  - **物體外框**：落點圓圈變綠（對準、可以夾）時，那個物體出現**綠框**；夾住時變成**琥珀色框**，放開就沒有框，物體本身的顏色不變。
    用 Isaac 的「選取外框」做的（`MY_SHOW_OUTLINE` / `MY_OUTLINE_READY` / `MY_OUTLINE_HELD`）。外框粗細是 Isaac 的全域設定
    （預設 2 像素），要粗一點：Viewport 上方齒輪圖示的 Settings > Selection Line Width（1~15，平常選取物件的外框也會一起變）
  - **靠近減速**：張開的指尖離物體 / 桌面 8 cm 以內、而且還在靠近時，手臂跟手的比例逐漸降到 40%（1.5 cm 以內最慢）；
    往外離開時一律全速。撞上物體的速度變慢比較不會穿模，最後對準也比較好對（`MY_SLOW_NEAR` / `MY_SLOW_FAR` / `MY_SLOW_MIN`，
    專業模式畫面下方會出現「靠近物體：手臂放慢」）
  - **新手教學**：第一次啟動自動開始，畫面下方一步一步提示（放進圓圈 → 移到物體上方 → 往下套住 → 握拳 → 移到籃子 → 放開），
    每一步做到才進下一步，物體掉了會退回前面重來；手暫時移出畫面會停在那一步。`T` 跳過 / 重新看一次（`tutorial.py`）
  - 遊戲相機接近平視（仰角 15°，`MY_ORBIT_ELEV_DEG`）；夾爪中間的目標點小球不顯示
- **物理穩定**：夾爪關節限速 360°/s、零件穿透時最多 0.5 m/s 推開、手臂速度迭代改成 1（TGS 建議值）。
  原本夾爪偏離圓柱 4 cm 往下壓時，C 爪被夾在手臂和圓柱頂之間劇烈振盪（254 rad/s），整個模擬變成 NaN。
  萬一還是出現 NaN，程式會自動把手臂 / 夾爪 / 物體重設回初始狀態並印出提示，不用重開。

## YOLO26 可以用嗎？

可以，做成**可切換的第二個後端**（`--backend yolo`），預設還是 MediaPipe：

| | MediaPipe（預設） | YOLO26-pose |
|---|---|---|
| 手部 21 點 | 內建模型，第一次執行自動下載 | **官方沒有提供手部權重**，要用 `train_yolo_hand.py` 在 Ultralytics 的 hand-keypoints 資料集（2.6 萬張，21 點，跟 MediaPipe 同順序）上微調 `yolo26n-pose.pt` |
| 深度 z | 有（相對手腕） | 沒有，只有 2D + 每點信心值 |
| 手指彎曲 | 3D 骨節夾角，手指朝鏡頭彎也準 | 改用「長度比」（彎起來投影變短），手指正對鏡頭彎時比較不準 → 建議按 `K` 校正 |
| 左右手標籤 | 有 | 沒有（用畫面位置 + 追蹤分配） |
| 被擋住的手指 | 會猜一個位置 | 有每點信心值：低於門檻的那一爪維持原值，不會亂抖 |
| 硬體 | CPU 就夠 | GPU（RTX 3060 推論約幾 ms） |
| 授權 | Apache 2.0 | 模型 AGPL-3.0；hand-keypoints 資料集 CC BY-NC-SA 4.0（非商業） |

結論：這個任務最需要的是手指彎曲角度，MediaPipe 有 z，量得比較準，所以當預設；YOLO26 適合拿來比較，
或用在 MediaPipe 偵測不穩的場合（手離鏡頭遠、背景雜、多人入鏡）。
手掌大小推深度的方法兩個後端共用。

⚠️ Ultralytics 內建的 `hand-keypoints.yaml` 裡 `flip_idx` 是 `[0,1,2,4,3,10,11,12,13,14,5,…]`，
左右翻轉增強時會把拇指 MCP/IP、食指 / 無名指的標籤對調。手的影像左右翻轉後拇指還是拇指，
正確的是不對調（恆等），`train_yolo_hand.py` 會寫一份修正過的 yaml 再訓練。

## 系統架構

```
 手機 DroidCam ──Wi-Fi MJPEG / v4l2──▶ gesture_controller.py（conda 環境 mm_game）
                                        │ camera_source.py   背景執行緒抓最新一幀
                                        │ hand_tracker.py    MediaPipe / YOLO26 -> 21 點（同一種 Hand 格式）
                                        │ hand_geometry.py   手掌大小 -> 深度 -> 相機座標 (m)、手指彎曲特徵
                                        │ gesture_logic.py   左右手追蹤分配、離合、位置對應、夾爪對應、校正、濾波
                                        │ hud.py             畫面上的操控資訊
                                        ▼
       UDP 50566  {"clutch","clutch_id","hand":[右,上,前],"grip":{A,B,C:[根部,末節]},...}  30 Hz
                                        ▼
 Isaac Sim（mm_demo.usd）── mm_gripper_setup.py ── mm_gripper_isaac_control.py
                                        │ 桌子 / 物體 / 籃子 / 夾爪碰撞與摩擦（session layer，不改場景檔）
                                        │ 位置跟隨：同一次離合內對 hand 做差分 -> 世界座標 -> 平滑 + 速度上限
                                        │           -> 工作空間 / 可達範圍（撞牆停住）-> DLS IK（同 mm_class）
                                        │ 夾爪：(根部, 末節) -> 8 個關節目標（速度限制 + 接觸限壓）
                                        │ 環繞相機 /World/game、夾取放置遊戲
                                        ▲
       UDP 回傳遙測 {"tcp","target","grip_meas","game":{score, held, objects, goal, table}}  約 15 Hz
```

為什麼送「從握住起算的總位移」而不是增量：UDP 掉包不會累積誤差。Isaac 端在同一次離合（同一個
`clutch_id`）內自己做差分；新的 `clutch_id` 只記錄起點、不移動，所以放開離合、手移回中間再握，手臂不會跳。
手勢端偵測到右手位置一幀跳超過 15 cm（追錯手 / 誤偵測）也會自動換一個新的 `clutch_id`。

| 檔案 | 執行位置 | 說明 |
|---|---|---|
| `gesture_controller.py` | conda `mm_game` | 主程式：相機 → 手勢 → HUD → UDP |
| `hand_geometry.py` | 同上 | 純 numpy：深度、手指彎曲特徵、假手（測試用） |
| `gesture_logic.py` | 同上 | 純 numpy：手勢邏輯、校正（有單元測試） |
| `hand_tracker.py` | 同上 | MediaPipe / YOLO26 兩種後端 |
| `camera_source.py` | 同上 | DroidCam / webcam / 串流網址（同 mm_class） |
| `hud.py` | 同上 | 畫面上的操控資訊（遊玩 / 專業兩種模式、按鈕） |
| `tuning.py` | 同上 | 專業模式的參數面板：可調參數、存檔 |
| `tutorial.py` | 同上 | 新手教學：每一步的條件、做錯退回（有單元測試） |
| `mm_protocol.py` | 同上 | UDP 協定與埠號 |
| `train_yolo_hand.py` | 同上 | 訓練 YOLO26 手部 21 點模型 |
| `compare_backends.py` | 同上 | 用同一段錄影比較 MediaPipe / YOLO26 / 結合（離線） |
| `camera_check.py` | 同上 | 相機檢查：找出畫面卡頓是手機 / Wi-Fi / 讀取方式 / 電腦哪一段造成的 |
| `mm_gripper_setup.py` | Isaac Sim | 初始化：手臂 + 桌子 / 物體 / 夾爪物理（取代 mm_setup.py） |
| `mm_gripper_isaac_control.py` | Isaac Sim | 接指令 + IK + 夾爪 + 視角 + 遊戲 |
| `game_rules.py` | Isaac Sim（純 numpy） | 籃子判定、靠近減速、物體顏色；Isaac 端 import，不用開 Isaac 就能測 |
| `gift_server.py` | conda `mm_game` | 掃碼換禮物：手機網頁 + 照片上傳 + 排隊，叫 TRELLIS 生成，事件交給手勢端 |
| `trellis_worker.py` | TRELLIS venv | TRELLIS 子程序：去背 → 生成 → 抽稀 → GLB（權重閒置時放 CPU） |
| `gift_client.py` | conda `mm_game` | 輪詢伺服器、畫 QR code、把 gift 指令塞進 UDP 封包直到 Isaac 回 ack |
| `gift_swap.py` | Isaac Sim | 換外觀不換物理：原 prim 隱形 + 純顯示 Mesh 跟著剛體；復原 = 拿掉 session 子圖層 |
| `glb_mesh.py` / `gift_fit.py` | 兩邊都用（純 numpy） | GLB 讀寫；模型旋轉 / 縮放到剛好放進原本的外框 |
| `launch_mm_gripper.py` | Isaac `python.sh` | 開 `mm_demo.usd` → 上面兩個腳本 |
| `run_mm_gripper.sh` | 終端機 | 兩邊一起啟動 |

## 安裝

見[最外層 README 的「安裝」](../../README.md#安裝)（Isaac Sim、conda 環境 `mm_game`、相機）。

## YOLO26 後端（選用）：訓練步驟

YOLO26 沒有現成的手部模型。**已經訓練好的權重 `models/yolo26n-hand.pt` 有放進 git**，clone 下來就能用
`--backend yolo` / `--backend fusion`，不用自己訓練；下面的步驟是要重新訓練或改模型時才需要。
重新訓練後要分享給其他人，再 commit 新的 `models/yolo26n-hand.pt`（`models/` 裡其他檔案不進 git）。

**換成 YOLO26 不會多出深度**：它只輸出畫面上的
2D 座標，前後一樣是用手掌大小推算；反而少了 MediaPipe 的手指 z，手指朝鏡頭彎時彎曲度比較不準。

1. **準備**（只做一次）：
   ```bash
   conda activate mm_game
   cd python/mm_gripper
   nvidia-smi                    # 確認 GPU 空著：訓練時不要同時開 Isaac Sim，兩個會搶 GPU
   ```
2. **先跑一次小測試**（約 5 分鐘）：用 10% 資料跑 3 輪，確認下載、訓練、存檔整個流程都正常。
   第一次會自動下載 hand-keypoints 資料集（369 MB）到 `~/datasets/hand-keypoints`，以及起始權重
   `yolo26n-pose.pt` 到 `models/`。
   ```bash
   python train_yolo_hand.py --epochs 3 --fraction 0.1 --name test
   ```
   最後看到 `[訓練] 完成，權重複製到 .../models/yolo26n-hand.pt` 就是流程正常（這時 mAP 很低是正常的）。
3. **正式訓練**：RTX 3060 每輪約 5 分鐘（訓練約 4 分鐘 + 驗證約 40 秒）。建議放在 `tmux` 裡跑，關掉終端機也不會停：
   ```bash
   tmux new -s yolo                                  # 進入 tmux（離開但不中斷：Ctrl+B 再按 D；回來：tmux attach -t yolo）
   python train_yolo_hand.py                         # 100 輪，約 8 小時
   python train_yolo_hand.py --epochs 40             # 時間不夠可以先跑 40 輪（約 3.5 小時）
   ```
4. **中斷了怎麼辦**（關機、Ctrl+C、當機）：同樣的參數加 `--resume`，從最後存檔的那一輪接著跑：
   ```bash
   python train_yolo_hand.py --resume
   ```
   （已經跑完的訓練不能接續，腳本會直接告訴你；要多訓練幾輪就用 `--model runs/hand26/weights/best.pt --epochs N` 重新開始。）
5. **看訓練狀況**：`runs/hand26/results.png`（損失曲線、mAP 曲線）、`runs/hand26/results.csv`（每輪數字）。
   主要看 `metrics/mAP50-95(P)`（關鍵點準確度），越高越好；曲線平了就差不多了。
6. **訓練完成**：腳本會自動把最好的權重 `best.pt` 複製到 `models/yolo26n-hand.pt`，並印出驗證分數。
   之後想再看一次分數：`python train_yolo_hand.py --val-only`
7. **（選用）加速**：匯出 TensorRT，推論更快
   ```bash
   python train_yolo_hand.py --export-only engine
   ```
8. **使用**：
   ```bash
   python gesture_controller.py --backend yolo --source <手機 IP>
   MM_ARGS="--backend yolo" ./python/mm_gripper/run_mm_gripper.sh <手機 IP>     # 或一鍵啟動
   ```
   第一次用 YOLO 要**再按一次 `K` 校正**（YOLO 是 2D，特徵跟 MediaPipe 不同，校正值分開存）。
   畫面左上會顯示「YOLO26 x ms」，跟 MediaPipe 比較看看哪個比較穩。

其他參數：`--model yolo26s-pose.pt`（大一號，準一點、慢一點，`--batch 16`）、`--imgsz 640`、`--batch 32`。
資料集授權是 CC BY-NC-SA 4.0（非商業），用它訓練出來的權重也要遵守。

## 執行

```bash
./python/mm_gripper/run_mm_gripper.sh                              # MediaPipe；有 USB 網路攝影機就用它，沒有就用預設 DroidCam
./python/mm_gripper/run_mm_gripper.sh usb                          # 指定 USB 網路攝影機（Logitech C922 等）
./python/mm_gripper/run_mm_gripper.sh 192.168.1.23                 # 其他手機
MM_ARGS="--backend yolo" ./python/mm_gripper/run_mm_gripper.sh     # YOLO26
MM_ARGS="--backend fusion" ./python/mm_gripper/run_mm_gripper.sh   # YOLO26 + MediaPipe 結合
./python/mm_gripper/run_mm_gripper.sh mouse                        # 沒有相機：滑鼠模擬
ISAAC_ARGS="--game-view" ./python/mm_gripper/run_mm_gripper.sh     # Isaac Sim 只顯示遊玩畫面
```

**相機畫面的兩種模式**（左上角的「遊玩 / 專業」按鈕，或按 `P` 切換；啟動時沿用上次的，也可以用 `--mode play/pro` 指定）：

| | 遊玩模式 | 專業模式 |
|---|---|---|
| 畫面 | 手的骨架、預設位置圓圈、手臂狀態、分數、夾取提示 | 再加上夾爪讀數、手臂位移、俯視小地圖、fps / 連線 / 末端座標 |
| 參數面板 | 沒有 | 畫面右邊多一欄，用滑鼠按 `−` / `＋` 調整，馬上生效 |

專業模式可以調的參數：手臂控制方式（搖桿 / 位置）、搖桿最快速度、手要推多遠才是最快、前後緩衝（搖桿模式）、手臂靈敏度（左右上下 / 前後分開，位置模式）、手臂最快速度、夾取範圍、夾爪要套下去多深、握多緊才夾、夾爪曲線（越大，手指小彎越不動）、
預設位置圓圈大小、圓圈裡要停多久。調過的值和目前的模式存在 `calib/tuning.json`，下次啟動自動套用；
「全部恢復預設值」按鈕可以一次還原。**跟預設值不一樣的參數標題是黃色、右邊寫著預設值**：存檔裡的值會一直蓋掉程式的預設值，
程式改了預設值也不會生效，要看得出來是哪幾項。手臂最快速度 / 夾取相關的幾項是 Isaac Sim 端的參數，要連線後才能調（沒連線時是灰色）。
命令列的 `--gain` / `--gain-depth` 有指定時以命令列為準。

**Isaac Sim 只看遊玩畫面**：在 Isaac Sim 視窗按 **`F7`** 隱藏 / 顯示所有選單與面板（只剩 Viewport），**`F11`** 全螢幕
（選單 Window > UI Toggle Visibility / Fullscreen Mode）。想一啟動就這樣，加 `ISAAC_ARGS="--game-view"`
（分開啟動時是 `launch_mm_gripper.py --game-view`）。面板隱藏後，連線 / 分數 / 夾爪狀態看相機視窗的 HUD 就可以。

### 雙螢幕

啟動器也會自動尋找 `~/Documents/Codex/isaacsim` 與
`~/.local/share/mm-gesture-control/venv/bin/python`；`ISAAC_SIM_DIR`、`MM_PYTHON` 可覆寫路徑。

- 螢幕 1：Isaac Sim 即時夾爪場景，上方品牌與分數，下方任務目標、累計放入件數、物件與夾爪開合。
- 螢幕 2：前置鏡頭與手部骨架，右側目前操作、左右手偵測、掃碼換禮物（QR code 與復原按鈕）與可點擊快捷鍵，上方即時連線狀態及 FPS。

介面採用提供的「手勢控制夾爪遊戲UI.zip」中 **3a 雙螢幕版**：米白底、黑色格線、紅色重點，
以 1920×1080 設計比例呈現。實作為原生 Python UI（Isaac `omni.ui`／OpenCV + Pillow），不需要啟動網頁伺服器。
鏡頭與 3D 場景都保留比例，空間不足時留黑邊，避免裁切手勢或夾爪。
ZIP 內的截圖和範例讀數只作為設計參考，執行時使用即時資料；原有遊戲會重生物件，所以顯示累計件數而非固定「1 / 2」。
介面預覽（合成手勢與示範資料）：[遊玩模式](../../docs/ui/camera-dashboard-preview.png)、
[專業模式](../../docs/ui/camera-dashboard-pro-preview.png)。

```bash
./python/mm_gripper/run_mm_dual_screen.sh --list-monitors  # 列出編號、接頭名稱、位置
./python/mm_gripper/run_mm_dual_screen.sh --dry-run        # 只檢查配置，不啟動相機／模擬器
./python/mm_gripper/run_mm_dual_screen.sh usb              # 前置 USB 鏡頭（也是預設來源）
./python/mm_gripper/run_mm_dual_screen.sh mouse            # 沒有相機時測試
```

預設使用系統主螢幕放 Isaac Sim、另一個螢幕放鏡頭。螢幕必須設定成「延伸」，不能鏡像。
螢幕編號以 `--list-monitors` 的輸出為準，不一定等於系統設定顯示的編號。
可以用接頭名稱或從 1 開始的編號指定，例如：

```bash
MM_SIM_MONITOR=2 MM_CAMERA_MONITOR=1 ./python/mm_gripper/run_mm_dual_screen.sh usb
MM_SIM_MONITOR=DP-0 MM_CAMERA_MONITOR=HDMI-0 ./python/mm_gripper/run_mm_dual_screen.sh usb
```

自動偵測使用 Linux X11 的 `xrandr --listmonitors`，找不到兩個獨立螢幕時會提示並停止。
也可以手動填入兩個螢幕的「寬 x 高 + X + Y」；支援負座標與不同解析度：

```bash
MM_SIM_GEOMETRY=1920x1080+0+0 MM_CAMERA_GEOMETRY=1920x1080+1920+0 \
  ./python/mm_gripper/run_mm_dual_screen.sh usb
```

手動配置只省略螢幕偵測，仍需要桌面支援視窗定位。建議在 X11 工作階段執行；
原生 Wayland 的 OpenCV 後端不支援移動視窗與這些全螢幕控制。
鏡頭解析度仍由 `MM_ARGS="--width 1280 --height 720"` 控制，與螢幕尺寸分開。
鏡頭視窗按 **F** 切換全螢幕、**P** 將右欄切換為專業參數面板、**Q / Esc** 結束；
右欄的 H／R／O／空白／P／Q 按鈕也能用滑鼠操作。原有 K 校正、T 教學、G 夾爪鎖定、M 鏡像、V 錄影仍可使用。
Isaac Sim 視窗按 **F11** 切換全螢幕；要使用編輯介面可改用原本啟動方式。
快捷鍵需先點選對應視窗。相機尚未連線或畫面中斷時，狀態仍會更新，且不會把舊的追蹤結果顯示成即時偵測。
`MM_PYTHON`、`ISAAC_SIM_DIR`、`MM_ARGS`、`ISAAC_ARGS` 仍可使用；雙螢幕入口會固定套用螢幕位置、全螢幕、
兩個新版介面及鏡頭遊玩模式。原本的 `run_mm_gripper.sh` 仍照原方式開啟視窗。

分開試用新版介面，或回到舊版：

```bash
# 只看鏡頭新版 UI，不需要 Isaac Sim 或相機（滑鼠模擬）
python python/mm_gripper/gesture_controller.py --source mouse --ui dashboard --mode play
# Isaac Sim 端新版 UI
~/isaacsim6.0.1/python.sh python/mm_gripper/launch_mm_gripper.py --dashboard
# 舊版 HUD / 編輯介面
./python/mm_gripper/run_mm_gripper.sh usb
```

### 聖誕場景

夾爪版預設使用「聖誕禮物工坊」：松綠工作桌、奶油白收集籃、紅／金／綠三種可夾物件，
搭配禮物緞帶、背景聖誕樹、星星、暖色燈串與雪地。原有遊戲規則、物件尺寸、質量、摩擦與碰撞設定不變。
樹與背景禮物放在夾取區外；裝飾只有外觀，不加入碰撞。物件上的緞帶會跟著物件移動與轉動。
[場景預覽](../../docs/ui/christmas-scene-preview.png) 使用實際 USD 幾何離線渲染；Isaac 的燈光與夾爪姿勢可能略有不同。

直接使用原本啟動指令即可，也能切換主題：

```bash
./python/mm_gripper/run_mm_dual_screen.sh usb
MM_SCENE_THEME=classic ./python/mm_gripper/run_mm_dual_screen.sh usb  # 原始配色與場景
# 分開啟動時：
~/isaacsim6.0.1/python.sh python/mm_gripper/launch_mm_gripper.py --dashboard --scene-theme christmas
```

使用 Script Editor 時，可在執行 setup 前設定 `MM_SCENE_THEME = "classic"` 或 `"christmas"`。
主題使用可移除的 session 子圖層，重跑 setup 會先清理舊裝飾；不需要改寫 `mm_demo.usd` 或機器人資產。

場景圖層的離線檢查可在額外安裝 `usd-core` 後執行：
`python -m pytest tests/test_mm_christmas_scene.py -q`。
這會驗證主題重建／移除、物件動態位置與物理屬性保留；完整物理遊玩仍以 Isaac Sim 回歸測試為準。

### 掃碼換禮物（手機拍照 → TRELLIS 3D 模型 → 換掉桌上的禮物）

螢幕 2 右欄有一個 QR code。小朋友用手機掃描、打開網頁，選要換掉的禮物（紅色方塊 / 金色圓柱 / 綠色長條），
拍一張自己喜歡的東西（鋁箔包飲料、玩具…）上傳，電腦用 TRELLIS（單張照片生成 3D）做出模型，
放到桌上取代原本的那一個。**只換外觀，不換物理**：原本的碰撞體（方塊 / 圓柱）、尺寸、質量、摩擦完全不動，
生成的模型縮放到剛好放進原本的外框裡（長的東西會自動躺進長條），所以夾取的手感、難度跟原本一樣。
按 **`U`**（或右欄的「復原原本禮物」、Isaac 面板的「復原禮物」、手機頁面的「換回來」）就換回原本的禮物。

```
手機（掃 QR code）── 照片 ──▶ gift_server.py（mm_game 環境，HTTP 50580）
                               │ 排隊、EXIF 轉正、縮到 1024 px
                               ├─▶ trellis_worker.py（TRELLIS venv，子程序）：rembg 去背 → TRELLIS → 頂點顏色網格 → 抽稀 → GLB
                               │   失敗 / 沒有 TRELLIS / 顯存不夠 → 「照片盒子」（六面貼著照片的方塊）
                               └─ 事件 /api/events ──▶ gesture_controller.py（gift_client.py 每秒輪詢、畫 QR code）
                                                        │ UDP cmd 的 gift 欄位（每個封包重送直到 Isaac 回 gift_ack）
                                                        ▼
                                                 mm_gripper_isaac_control.py + gift_swap.py
                                                        │ 下載 GLB → 原本 prim 設 invisible → 新增純顯示 Mesh，每一步跟著剛體走
                                                        └─ 遙測 gifts / gift_ack ──▶ 手勢端回報伺服器 → 手機顯示「放到桌上了」
```

`run_mm_gripper.sh` / `run_mm_dual_screen.sh` 預設會一起啟動伺服器（`MM_GIFT=0` 關掉）。TRELLIS 的位置預設是
`~/Desktop/3d_point_cloud/research/model_comparison`（其中 `TRELLIS/`、`.venv/`、離線權重 `cache/`、`trellis_weights.json`），
可用 `MM_TRELLIS_BASE` / `MM_TRELLIS_PYTHON` 指定；找不到就自動用照片盒子（`MM_GIFT_BACKEND=photo` 可強制）。
手機要跟電腦在同一個 Wi-Fi；QR code 用的是電腦的區網 IP（`MM_GIFT_PUBLIC_HOST` 可覆寫）。

```bash
./python/mm_gripper/run_mm_dual_screen.sh usb                       # 預設就有掃碼換禮物
MM_GIFT_BACKEND=photo ./python/mm_gripper/run_mm_dual_screen.sh usb # 不用 GPU：照片盒子
MM_GIFT=0 ./python/mm_gripper/run_mm_dual_screen.sh usb             # 不啟動伺服器（U 鍵仍可復原）
# 分開啟動 / 測試
python python/mm_gripper/gift_server.py --backend photo            # 只開伺服器，終端機會印出手機要連的網址
python python/mm_gripper/gift_server.py --once photo.jpg box.glb   # 離線試照片盒子
<TRELLIS venv>/bin/python python/mm_gripper/trellis_worker.py --base ~/Desktop/3d_point_cloud/research/model_comparison \
    --once photo.jpg model.glb cutout.png                           # 離線試 TRELLIS（約 20～40 秒）
```

**顯示記憶體**：TRELLIS 單張照片生成峰值約 7～8 GB，跟 Isaac Sim 共用同一張 16 GB 顯卡。所以權重閒置時放在 CPU、
只在有照片要處理時搬上 GPU（第一張會多等幾秒），生成過程中不用的部分也先搬走。其他程式把顯存吃光時 TRELLIS 會失敗，
這時自動改用照片盒子，手機頁面會註明。想一直留在 GPU：`MM_TRELLIS_IDLE=gpu`。

上傳的照片和生成的模型存在 `python/data/gifts/jobs/<編號>/`（不進 git）；Isaac 端下載的貼圖暫存在 `~/.cache/mm_gripper/gifts/`。
`gift_server.py` 本身只用標準函式庫 + Pillow，Isaac 端的 GLB 讀取（`glb_mesh.py`）與尺寸對位（`gift_fit.py`）只用 numpy，
不需要在 Isaac Sim 裡裝任何套件。

### 連線與分開啟動

**啟動時出現「UDP 埠 50566 綁定失敗（Address already in use）」**：上一個 Isaac Sim 還開著（或還在關閉中）。
關掉舊的視窗、等它完全結束再啟動；找不到視窗就 `pkill -f launch_mm_gripper.py`。

分開啟動：
1. Isaac Sim：`~/isaacsim6.0.1/python.sh python/mm_gripper/launch_mm_gripper.py`（先 `conda deactivate`），
   或 Script Editor 開 `mm_demo.usd` → 貼上執行 `mm_gripper_setup.py` → 貼上執行 `mm_gripper_isaac_control.py`
2. 手勢端：`conda activate mm_game && cd python/mm_gripper && python gesture_controller.py --source <手機 IP>`

**第一次用請按 `K` 校正**（約 7 秒）：依畫面指示右手 ① 張開（五指撐開、掌心朝鏡頭）→ ② 握拳（大拇指包住、握緊），
每個姿勢先準備 1.5 秒再量 2 秒。
- 每一步會檢查手勢：量測期間要有 60% 以上的畫面判斷成「張開」/「握拳」，不然畫面上方出現紅字並重來那一步（最多 2 次）
- 結束後終端機逐項列出 6 個特徵（拇指 / 食指 / 中指 × 根部 / 末節）的張開值 → 握拳值，✓ 採用、✗ 維持原值與原因
- 一項都分不出來就**不存檔**（以前會存一份跟預設值一樣的檔案，看起來像校正成功）
- 結果存在 `calib/hand_calib.json`。MediaPipe 和結合共用一份（3D），YOLO 另外一份（2D），各自要校正一次

**滑鼠模式**：滑鼠位置 = 右手；滾輪或 `[` `]` = 手靠近 / 遠離；按住左鍵 = 右手握起來（夾爪閉合）；
按住右鍵 = 左手握拳（只有 `--two-hand` 雙手模式用得到）。不需要相機就能測 Isaac 端。

### 操作建議

1. 右手放到畫面**右邊中間的圓圈**、離鏡頭 40~70 cm、掌心朝鏡頭，手臂就開始跟著動（不用左手）
2. 手移到物體正上方 → 往下壓到底（工作空間最低點就是張開的指尖剛好在桌面上方）
3. 看夾爪正下方的圓圈：變**綠色**（畫面下方出現「可以夾了：握拳！」）就**握拳**
4. 抬起、移到籃子上方、往下放進去，**手張開**就放下；物體在籃子裡停下來 0.5 秒得分
5. 手指會亂動的話可以按 `G` 鎖住夾爪（放下前再按 `G` 解鎖）
6. 手臂要移很遠：搖桿模式下手一直推著就好；位置模式下右手移出畫面（手臂停住）→ 放回右邊中間的圓圈，重新起算

headless 實測（直接下指令、不經過相機；簡單模式的指令 = 握拳全夾 / 張開全放）：

| 情況 | 結果 |
|---|---|
| 一般流程（方塊，偏 2 cm） | 夾爪套下去 → 握拳夾住 → 抬起（物體在三指中間）→ 搬到籃子 → 張開放下 → 得分 |
| 懸在物體上方握拳（指尖比頂面高） | 不會夾，物體留在桌上；再往下套住就可以夾 |
| 夾爪中心偏離物體 0 cm / 3.6 cm / 5~8 cm / 10 cm（三種物體） | 3/3 / 3/3 / 3/6（滑得進三指中間才算，其餘放掉）/ 0/3 |
| 物理模擬 NaN | 0 次 |
| 畫面截圖：物體跟著夾爪抬起、放進籃子得分 | 有（物體的位置要寫在 root layer，畫面才會跟著物理動） |

### 按鍵

`空白` 暫停　`H` 回原位（視角也重設，右手要放回圓圈再開始）　`C` 重設視角　`R` 重新開始（分數歸零、物體放回）　`O` 張開夾爪　`G` 鎖住 / 解鎖夾爪　`U` 復原禮物（換回原本的方塊 / 圓柱 / 長條）
`P` 切換遊玩 / 專業模式　`-` / `=` 手臂倍率 ×0.8 / ×1.25（敏感度）　`K` 校正手　`V` 開始 / 停止錄影　`M` 切換鏡像　`Q` / `Esc` 離開
`T` 新手教學：教學中按 = 跳過；沒有在教學時按 = 重新看一次

### 常用參數

| 手勢端參數 | 說明 |
|---|---|
| `--backend mediapipe/yolo/fusion` | 手部關鍵點模型（fusion = 兩個結合）；預設 mediapipe，視窗標題會顯示實際用的後端 |
| `--grip-mode fingers/simple` | 夾爪：拇指、食指、中指分別控制三爪（預設）/ 握拳夾、張開放 |
| `--two-hand` | 雙手模式：左手握拳時右手才帶動手臂（預設單手：右手在畫面裡就跟） |
| `--gain 0.7` / `--gain-depth 0.7` | 手移 1 cm → 手臂移幾 cm（左右上下 / 前後分開調；執行中 `-` / `=` 一起調） |
| `--arm-mode rate/position` | 手臂控制：搖桿（預設）/ 位置對應 |
| `--mode play/pro` | 畫面模式：遊玩 / 專業（預設沿用上次的） |
| `--no-home-zone` | 手回到畫面後不用先放回預設位置（右邊中間 / 左邊中間），一進畫面就生效 |
| `--depth-invert` | 手往後拉 = 手臂往前 |
| `--hfov 70` | 相機水平視角（度），影響深度換算的整體倍率 |
| `--palm-cm 9` | 手腕到中指根部的長度 |
| `--reader opencv/mjpeg` | 網路串流讀取方式（`camera_check.py` 建議時改 mjpeg） |
| `--assign track/side/label` | 左右手分配：延續追蹤（預設）/ 畫面左右半邊 / 模型標籤 |
| `--yolo-weights` / `--yolo-conf` / `--yolo-imgsz` | YOLO 權重與推論設定 |

| Isaac 端參數（`mm_gripper_isaac_control.py` 開頭） | 說明 |
|---|---|
| `MY_MAX_SPEED` / `MY_FOLLOW_TAU` | 目標點最快速度 0.30 m/s / 追手的平滑時間常數 |
| `MY_WS_MIN` / `MY_WS_MAX` | 工作空間（最低點 = 桌面 + 5.5 cm） |
| `MY_DISTAL_CURL_DEG` | 末節最多往內勾幾度（35°） |
| `MY_GRIP_MAX_LEAD_DEG` | 接觸限壓：關節目標最多領先實際角度幾度（15°，決定夾持力上限） |
| `MY_GRASP_ASSIST` | 夾取輔助開關（預設開） |
| `MY_ASSIST_CLOSE` / `MY_ASSIST_RELEASE` | 手握到多少夾住 / 低於多少放下（0.35 / 0.20 = 張開到 80%）。看的是食指 + 中指實際彎曲度（協定的 `grasp`），不受夾爪曲線影響 |
| `MY_ASSIST_RADIUS` | 物體中心離夾爪軸多遠內才會被夾住（9 cm；專業模式的「夾取範圍」） |
| `MY_ASSIST_MIN_OVERLAP` | 指尖至少要比物體頂面低多少才能夾（2 cm；專業模式的「夾爪要套下去多深」，0 = 碰到頂面就算） |
| `MY_ASSIST_HELD_TOL` / `MY_ASSIST_SETTLE_SEC` | 夾住後物體離三指中間超過 4.5 cm 就放掉 / 給它 0.8 秒滑進來 |
| `MY_SHOW_DROP_RING` / `MY_SHOW_TARGET_MARKER` | 落點圓圈（開）/ 目標點小球（關） |
| `MY_GRIP_DAMPING_RATIO` | 夾爪阻尼 = stiffness × 這個比例（0.05） |
| `MY_SPREAD_FIXED` | A_1/B_1 固定角度（±30° = 三指對稱；±90° = A/B 平行對 C） |
| `MY_GOAL_SETTLE_SEC` | 物體在籃子裡靜止多久算得分 |

桌子、物體、籃子的位置與尺寸在 `mm_gripper_setup.py` 開頭（`MY_TABLE` / `MY_OBJECTS` / `MY_GOAL`）。
長條的長軸跟 C 爪的方向垂直（`MY_OBJECTS` 的 `yaw`）：夾爪姿態固定朝下（操作中不會轉手腕），這樣擺時三指都夾在窄邊兩側。

## 相機解析度 640×480（減少卡頓）

DroidCam 走 Wi-Fi 時，解析度是在**手機 App** 裡設定（Settings → Video / Resolution 選 640x480），
電腦這邊不用改任何參數：程式照收到的畫面大小處理，視窗也會照 4:3 比例調整。
640×480 的資料量約是 1280×720 的三分之一：Wi-Fi 比較跟得上、解碼也比較快，手部辨識的準確度影響很小
（MediaPipe 內部本來就把手縮到 224×224 再算）。

跟 Isaac Sim 同時跑會卡時：`run_mm_gripper.sh` 已經用 `nice` 把 Isaac Sim 優先權調低（`ISAAC_NICE`，預設 5），
CPU 不夠時手勢 / 相機端先拿到；分開啟動的話 Isaac 那邊改成 `nice -n 5 ~/isaacsim6.0.1/python.sh ...`。

## 相機檢查（畫面卡頓、「x 秒沒有新畫面，放開離合」）

```bash
python camera_check.py                        # 預設 DroidCam；其他手機加 --source <IP>
```

約 1 分鐘，不用比手勢，依序量三段（同時在背景 ping 手機）：

| 階段 | 量什麼 | 卡的話代表 |
|---|---|---|
| 1. 原始串流 | 直接讀 HTTP、自己數 JPEG，不經過 OpenCV = 手機實際送出的速度 | 手機端或 Wi-Fi（看 ping 有沒有掉包分辨） |
| 2. OpenCV + MediaPipe | 現在手勢程式的讀法，跟實際使用一樣 | 第 1 段順、這段卡 = OpenCV 讀法的問題 |
| 3. MJPEG + MediaPipe | 新的讀法 `--reader mjpeg`（自己讀 HTTP、只解碼最新一張） | 第 2 段卡、這段順 = 改用 `--reader mjpeg` |

最後印出判斷與建議（例如換 5 GHz Wi-Fi、手機接電源關省電、DroidCam 降到 640x480、改 USB、改 `--reader mjpeg`）。
「卡 > 0.6 s」是感覺得到的卡頓；「卡 > 1.5 s」手勢程式會判定相機斷線、放開離合（原本是 0.6 秒，
Wi-Fi 時好時壞時太容易放開，已改成 1.5 秒；卡住期間手臂本來就會停在原地）。
手勢程式結束時也會印出這次使用期間的卡頓統計，畫面恢復時跳出「相機剛剛卡了 x 秒」。

錄影檔的 `.csv` 也多記了相機幀編號 `cam_fid`：跳號 = 電腦來不及處理；沒跳號但時間隔很久 = 相機沒送來。

## 錄影與比較三種方法

用你自己的相機、光線、背景，比較哪個方法最好：

1. 照平常方式啟動手勢端（哪個後端都可以，錄的是原始相機畫面），按 **`V`** 開始錄影，畫面上方出現紅點和時間
2. 錄 1~2 分鐘，盡量包含：右手張開 / 握拳 / 個別彎拇指、食指、中指；前後左右上下移動；
   手放近（約 30 cm）和放遠（約 1 m）；左手握拳 / 張開 / 比食指；也可以故意快速揮手
3. 再按 **`V`** 停止，終端機會印出檔案路徑（`recordings/rec_日期_時間.avi` + `.csv` 時間戳記）
4. 比較：
   ```bash
   python compare_backends.py recordings/rec_20261012_153000.avi
   ```
   三種方法各跑一次完整的手勢處理（約影片長度的 1~2 倍時間），輸出：
   - 表格：右手偵測率、**別人看得到它卻漏掉**的比例、斷掉超過 0.3 秒（手臂會停）的次數、
     手的位置抖動（左右 / 上下 / 前後 mm）、夾爪讀數抖動（%）、每幀耗時
   - 手在近 / 中 / 遠時各自的偵測率
   - `_compare.png` 時間軸圖（偵測、前後、左右、食指 / 拇指讀數）、`_compare.json`

**結合（`--backend fusion`）怎麼做**：YOLO 在 GPU、MediaPipe 在 CPU 同時跑，再分工合併：
- 手的位置 / 大小（手臂）：兩個都找到就左右上下取平均（YOLO 信心低的點只用 MediaPipe），z 用 MediaPipe 的
- 手指彎曲（夾爪）：只用 MediaPipe 的 3D 關鍵點。平均後的 2D 配 MediaPipe 的 z 會讓 3D 手形不一致，
  手指角度會亂跳（錄影測試裡拇指讀數在 55% 和 100% 之間跳），所以不混
- 只有 YOLO 找到：手臂照常跟（借最近一次 MediaPipe 的 z），夾爪維持上一幀
- 資料集 600 張測試：結合的關鍵點誤差 4.6% 手掌長（MediaPipe 5.3%、YOLO 5.7%），找不到手 0.2%（MediaPipe 2.8%）

## 測試

```bash
python -m pytest tests/test_mm_gripper_logic.py -q    # 幾何 / 手勢 / 校正 / 協定（只需要 numpy + pytest）
python -m pytest tests/test_mm_gripper_rules.py -q    # Isaac 端遊戲規則 / 新手教學 / 參數面板（不用開 Isaac）
python -m pytest tests/test_mm_gift_*.py -q           # 掃碼換禮物：GLB 讀寫、尺寸對位、伺服器、佇列 / ack、換模型狀態機
./tests/isaac/run_isaac_regression.sh                 # Isaac Sim headless 整個流程（約 5 分鐘，不用相機）
```

`run_isaac_regression.sh` 直接送 UDP 指令給 headless 的 Isaac Sim，檢查：三種物體夾起來放進籃子得分、夾著停在籃子上方不算分、
對準時綠框 / 夾住時琥珀色框 / 放開沒有框、靠近物體會減速 / 離開時全速、沒有 NaN、
掃碼換禮物（換上 GLB 後原 prim 隱形、顯示用 Mesh 跟著剛體、質量 / 碰撞 / 縮放不變、照樣夾得起來、復原後恢復）。
改了夾爪、物理、夾取輔助、籃子或物體之後跑一次；最後一行 `[RESULT] PASS` 才算通過，完整紀錄在 `tests/isaac/isaac_regression.log`。

## 常見問題

- **手臂太敏感 / 太遲鈍**：按 `-` / `=` 調倍率；要改預設值用 `--gain` / `--gain-depth`。
- **手放進畫面了手臂卻不動**：要先把右手放到右邊中間的圓圈（見上面的「預設位置」）。
- **前後方向抖**：手掌大小推的深度會受手掌轉動影響；掌心盡量朝鏡頭、光線充足。
  搖桿模式在專業模式把「前後緩衝」調大；位置模式把 `--gain-depth` 調小，或加大 `gesture_logic.py` 的 `deadband_depth_m`。
- **C 爪（大拇指）還是抖**：加大 `gesture_logic.py` 的 `grip_deadband_thumb`（預設 0.05）或調小 `grip_min_cutoff_thumb`（預設 0.8，越小越穩、越慢）。
- **夾爪一直有一點點彎 / 握拳彎不到底**：按 `K` 校正（每個人手的角度不一樣）。
- **左右手搞錯**：右手跨到畫面左半邊時，預設的 `track` 模式會繼續當右手；如果兩手交叉後搞混了，
  兩手都移出畫面再放回各自的圓圈（左手在左、右手在右）。
- **旁邊有別人的手入鏡**：不影響正在控制的手（見上面「畫面上超過兩隻手」）。別人的手剛好停在圓圈裡才會被當成操作的手。
- **YOLO 後端說找不到權重**：先跑 `train_yolo_hand.py`；`yolo26n-pose.pt` 是人體 17 點模型，不能直接用。
- 其他（DroidCam、中文字型、Script Editor、視角方向）同 [mm_class 的常見問題](../mm_class/README.md#常見問題)。
