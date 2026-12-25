# 螺絲孔中心定位

直接執行，處理 `image/` 全部影像：

```powershell
& 'C:\ProgramData\anaconda3\python.exe' screw_hole_detector.py
```

本機已將 OpenCV 安裝在專案的 `.vendor/`，程式會自動載入，不改動 Anaconda 的套件。換環境時使用 Python 3.10 以上並安裝：

```powershell
python -m pip install -r requirements.txt
python screw_hole_detector.py image --output results
python screw_hole_detector.py image/mid.bmp --output results_single
```

輸出：

- `results/overview.jpg`：全部偵測結果總覽。
- `results/*_detected.png`：原解析度標註。紅色十字是中心，綠色橢圓是擬合的定位邊界（黑色工件：**顆粒銀環外緣**；白色工件：**金色圓環內緣**）。
- `results/centers.csv`：每孔一列，含 `x, y`、橢圓尺寸、圓周有效比例及擬合殘差；`calibration` 和 `robot.tool_offset_mm` 都有填時，另有手臂要移動的差值 `x_mm, y_mm` 及實際送給 PLC 的整數 `x_plc, y_plc`（超出 INT 範圍時留空）。
- `results/detections.json`：每張影像的成功／失敗狀態、處理時間、使用的設定及孔位。

演算法以**原圖像素**計算，左上角為 `(0, 0)`，x 向右、y 向下；每張依 `plc.pose1_side`（預設 `left`，由左到右）編號 1、2，即送給 PLC 的 `Pose[0]`、`Pose[1]`。`configs/config.json` 填入每像素 mm 和 `robot.tool_offset_mm` 後才會輸出 mm 及 PLC 值。每張回傳找到的開孔，最多 `max_holes` 個；另一孔已鎖螺絲時只回傳一孔，屬正常結果。一個開孔都找不到時，該張回報 `failed`，CLI 結束碼為 1，不補造中心。

```powershell
python screw_hole_detector.py image --config configs/config.json   # 預設即此檔，可指定其他設定檔比較
```

## 在其他程式中呼叫

```python
from screw_hole_detector import DetectionError, detect_holes, read_image
from vision_config import load_config

config = load_config()  # configs/config.json
image = read_image("image/mid.bmp")
try:
    holes = detect_holes(image, config.detector)  # 也可直接傳入相機的 BGR uint8 ndarray
    poses_mm = [config.arm_move_mm(h.x, h.y) for h in holes]  # 手臂要移動的差值
    print(poses_mm)  # PoseProvider.locate() 回傳這個；回寫 PLC 時才換成 position_unit_mm 的整數
except DetectionError as error:
    print(f"定位失敗：{error}")
```

## 設定檔 `configs/config.json`

缺少的鍵使用預設值；拼錯或不認得的鍵會直接報錯，不會被默默忽略。用記事本存檔（含 BOM）也能讀。

### `plc`：回寫單位

| 鍵 | 預設 | 說明 |
|---|---|---|
| `pose1_side` | `"left"` | 兩孔時哪一孔放 `Pose[0]`：`left` 影像左邊、`right` 右邊、`top` 上面、`bottom` 下面，另一孔放 `Pose[1]`。只找到一孔時一律放 `Pose[0]`。方向以**影像**為準（x 小＝左、y 小＝上），相機裝反時改這裡即可。 |
| `position_unit_mm` | `0.001` | `Pose.X／Y` 的單位，**目前設 `0.01`**。送出值 = mm ÷ 單位，四捨五入成整數；0.01 時：1.249 mm → `125`、73.831 mm → `7383`、-0.025 mm → `-3`。以十進位計算，避免浮點誤差（0.285 mm 為 `29`，不是 28）。 |
| `wait_for_running` | `true` | `true`：PLC 的 `Equipment_status` 是 1（運行）才處理觸發。`false`：不看設備狀態，`CCDTrigger=1` 就拍照並回寫結果，**只供測試**，啟動時日誌會印 `TEST SETTING` 警告。2026-12-25 起測試中，**目前設 `false`，正式生產前要改回 `true`**。 |

PLC 的 `Pose.X／Y` 是 INT（-32768～32767），以 0.01 mm 為單位時可表示 **±327.67 mm**。超出時該次回報 `ErrorCode=9`，不送出截斷值。

2026-12-24 由 0.001 改為 0.01 mm：`Pose.Y` 約 +70～+78 mm（`tool_offset_mm` 的 Z 約 +78 mm），0.001 mm 時只能到 ±32.767 mm，每次都會超出。

**PLC／手臂端要把收到的整數當成 0.01 mm（除以 100 得到 mm）。只改一邊時，手臂移動量會差 10 倍。** 若之後需要 0.001 mm 的解析度，PLC 的 `Pose.X／Y` 要改成 DINT，`opcua_io.py` 的編碼也要跟著改。

### `calibration`：像素 → mm

```
X_mm = (x_px - origin_x_px) × mm_per_pixel_x
Y_mm = (y_px - origin_y_px) × mm_per_pixel_y
```

| 鍵 | 預設 | 說明 |
|---|---|---|
| `mm_per_pixel_x`／`mm_per_pixel_y` | `null` | 每像素對應幾 mm，兩個都要填。拍一把尺或已知尺寸的治具：實際長度 mm ÷ 影像中的像素長度。`null` 表示尚未標定，此時換算會報錯，不會把像素當 mm 送出。 |
| `origin_x_px`／`origin_y_px` | `0` | 座標原點在影像中的像素位置，例如以影像中心為原點填 `1296`、`972`。 |

這是相機座標，軸向沿用影像（x 向右、y 向下），再依 `robot.image_x_axis`／`image_y_axis` 和 `tool_offset_mm` 換成手臂要移動的差值才送 PLC（見[送給 PLC 的 X、Y](#送給-plc-的-xy)）。相機歪幾度或鏡頭畸變目前不補償；軸向與比例可用 `calibration_capture.py` 量出（見[手眼校正](#手眼校正拍照同時讀手臂座標)）。

### `detector`：演算法參數

預設值是以 `image/` 的範例影像調出來的。改完先跑 `validate_detector.py`（會讀同一份設定）確認範例仍全部通過。比例參數以影像短邊為基準；`ring_*` 比例以金圈半徑為基準。

| 鍵 | 預設 | 作用 | 何時調整 |
|---|---|---|---|
| `max_holes` | `2` | 每張最多回傳幾個開孔（1 或 2，PLC 只有兩個 Pose）；找到較少屬正常，一個都沒有才算失敗 | 視野內只有一個孔 |
| `min_radius_fraction`／`max_radius_fraction` | `0.085`／`0.20` | 金圈半徑候選範圍，用來排除其他小孔 | **換鏡頭、改工作距離（倍率變了）時優先調整** |
| `working_width` | `1100` | 粗搜尋時縮圖的寬度（px），只影響找候選，精修一律用原圖 | 速度不夠時調小；孔太小找不到時調大 |
| `gold_b_threshold` | `130` | Lab b 通道（128 為中性，越大越黃）達此值才算進入金色 | **光源、色溫或曝光改變時優先調整**。金色偏淡就調低，例如 128～129 |
| `gold_min_contrast` | `5` | 金色邊界內外 b 值最少要差多少 | 金色邊界對比很弱時調低 |
| `gold_min_axis_ratio` | `0.8` | 金圈短軸／長軸下限 | 相機斜拍、圓變扁時調低 |
| `ring_search_min`／`ring_search_max` | `0.45`／`0.88` | 黑色工件：在金圈半徑的這個比例範圍內找顆粒銀環 | 銀環與金圈的尺寸比例不同的工件；`ring_search_max` 須落在銀環外側平滑的黑環上 |
| `ring_min_contrast_ratio`／`ring_min_contrast` | `2.0`／`4.0` | 銀環紋理至少是黑環的幾倍、至少相差多少，才判定為**黑色工件** | 黑色工件被誤判成白色時調低；白色工件被誤判成黑色時調高 |
| `ring_edge_threshold` | `0.3` | 由黑環往銀環紋理值爬升到幾成時視為銀環外緣 | 外緣稀疏顆粒太多、邊界不穩時調高至 0.4～0.5（中心變化 < 0.5 px，主要改變半徑） |
| `ring_min_axis_ratio` | `0.9` | 銀環短軸／長軸下限 | 斜拍時調低 |
| `ring_max_center_offset` | `0.15` | 銀環中心與金圈中心最大偏移（金圈半徑的比例） | 鍍銅偏心特別大時調高 |
| `min_coverage` | `0.60` | 有效圓周比例下限（兩種工件共用） | 孔緣常被遮擋、反光時調低；要更嚴格時調高 |
| `max_residual_px` | `5.0` | 擬合殘差上限（px） | 邊緣粗糙但中心穩定時調高 |

其他常數（極座標取樣角度數、平滑核、迭代次數、離群點剔除門檻等）與演算法結構相關，維持在程式內。

### `camera`：Basler 相機（`vision_runner.py`）

`null` 表示不改相機目前的設定（沿用 pylon Viewer 調好或開機預設值）。

| 鍵 | 預設 | 說明 |
|---|---|---|
| `serial_number` | `null` | 指定相機序號（文字，例如 `"40123456"`，用 `--list-cameras` 查）。`null` 用找到的唯一一台；有多台時用第一台並在日誌警告。 |
| `user_set` | `null` | 先載入相機內存的設定。`"Default"` 是原廠設定，同型號的每台相機都一樣，之後再套用下面幾項；`"UserSet1"` 是自己在 pylon Viewer 存的那組。目前用 `"Default"`。 |
| `pixel_format` | `null` | 例如 `"BayerRG8"`。不論格式，程式都轉成 BGR 給演算法。 |
| `exposure_us` | `null` | 曝光時間（µs），設定時會關閉自動曝光。ace 2 用 `ExposureTime`、ace classic 用 `ExposureTimeAbs`，程式自動選。 |
| `gain_db` | `null` | 增益（dB），設定時會關閉自動增益。**acA2500-14gc 只有 `GainRaw`（非 dB）時會報錯**，請維持 `null`，改在 pylon Viewer 調整後存到 user set。 |
| `white_balance_rgb` | `null` | 白平衡 `[R, G, B]`，即 pylon Viewer 的 `BalanceRatio`（acA2500-14gc 是 `BalanceRatioAbs`），設定時會關閉自動白平衡。 |
| `grab_timeout_ms` | `3000` | 觸發後等待影像的上限，須大於曝光時間加傳輸時間。 |

相機以軟體觸發拍照（`TriggerMode=On`、`TriggerSource=Software`），每次觸發只拍一張，不會拿到觸發前的舊影像。關閉相機時會改回 `TriggerMode=Off`，pylon Viewer 才能直接串流；程式被強制關閉（例如直接關主控台視窗）時來不及改，Viewer 按串流沒有影像，就在 Viewer 把 `TriggerMode`（`TriggerSelector` 選 `FrameStart`）改成 `Off`，不必重開相機。

**曝光、白平衡以 `config.json` 為準**：程式每次開相機都先載入原廠設定（`user_set` = `"Default"`），再套用 `exposure_us`、`white_balance_rgb`，所以換另一台同型號相機、相機斷電、或在 Viewer 動過參數，拍出來都用同一組。要改參數時：

1. 在 pylon Viewer 調好，把 `ExposureAuto`、`GainAuto`、`BalanceWhiteAuto` 設為 `Off`。
2. 在 Viewer 抄下曝光，以及 `BalanceRatioSelector` 分別選 Red、Green、Blue 時的 `BalanceRatio`，填進 `config.json`。只在 Viewer 改、沒填進來的，程式開相機時會蓋掉。
3. 還改了其他參數（Gamma、封包大小等）時，改用 `UserSetSave` 存進 `UserSet1`，並把 `user_set` 填 `"UserSet1"`；這樣每台相機都要各存一次。

燈光或鏡頭不同時，曝光和白平衡要重調；`calibration` 的比例跟鏡頭和工作距離有關，換相機後也要重新確認。白平衡數值不能跨型號使用。

### `images`：存原圖（`vision_runner.py`）

| 鍵 | 預設 | 說明 |
|---|---|---|
| `save` | `"failed"` | `none` 不存；`failed` 只存沒有可用結果的（找不到孔、座標超出範圍）；`all` 每張都存 |
| `directory` | `"captures"` | 存放資料夾，相對路徑以專案資料夾為準。依日期分資料夾，檔名 `時分秒_毫秒_ok.png`／`_ng.png` |
| `keep_days` | `14` | 只保留最近幾天的日期資料夾，較舊的自動刪除 |

存檔在背景執行，不會拖慢回給 PLC 的時間。存下的原圖可以直接用 `python screw_hole_detector.py captures/2026-12-11` 重跑演算法、調參數。

## PLC OPC UA 通訊

連線資訊與點位表在 `configs/opcua_nodes.json`（`opc.tcp://172.16.12.1:4840`，以帳號密碼登入），對應 PLC 的 `Vision::VisionIO.var`／`VisionIO.typ`：

| 方向 | 點位 | 型別 | 說明 |
|---|---|---|---|
| PLC → 電腦 | `Equipment_status` | INT | PLC 設備狀態，見下表 |
| PLC ⇄ 電腦 | `CCDTrigger` | INT | 拍照觸發：PLC 寫 1，電腦拍完照寫回 0 |
| 電腦 → PLC | `CCD_Equipment_status` | INT | 視覺設備狀態，見下表 |
| 電腦 → PLC | `CCD_Heartbeat` | INT | 心跳，每秒 0／1 切換 |
| 電腦 ⇄ PLC | `VisionResult.Valid` | BOOL | 處理完畢：電腦寫 1，PLC 讀完清 0 |
| 電腦 → PLC | `VisionResult.ErrorCode`／`PoseCount` | INT | 視覺結果 |
| 電腦 → PLC | `VisionResult.Pose[0..1].X`／`.Y` | INT | 手臂從拍照位置到孔要移動的差值，X = 手臂 Y 方向、Y = 手臂 Z 方向（見[送給 PLC 的 X、Y](#送給-plc-的-xy)），單位 **0.01 mm**（`plc.position_unit_mm`），四捨五入成整數：73.831 mm → 7383 |

兩個狀態點位共用代碼：**0 停止、1 運行、2 復歸、3 異常**。視覺端回報自身狀態：程式連線並初始化時寫 2，就緒後寫 1，正常結束寫 0，相機等硬體異常寫 3；之後一次成功的拍照會恢復為 1。

`connection.timeout_seconds` 是每次讀寫等待 PLC 回應的上限；`connection.watchdog_interval_seconds`（預設同 `timeout_seconds`）是 asyncua 每隔多久探測一次 PLC，探測回應也給同樣的時間。asyncua 預設只給 1 秒，PLC 偶爾回應稍慢就會被判定斷線，因此不要調回 1 秒。

讀寫偶爾卡住 0.5～1 秒（日誌每分鐘好幾筆超過 500 ms）時，先檢查視覺電腦的網卡電源管理：2026-12-14 查出原因是內建網卡的 PCIe ASPM（電源選項中的「連結狀態電源管理」設成最大省電），不是 PLC 或 asyncua；關掉後 10 分鐘約 12,000 次讀寫、最慢 17 ms，不需要另外建立 OPC UA 訂閱。這個設定跟著電源計畫走，換電源計畫或 Windows 更新後可能被改回來。

日誌會記錄每次讀寫超過 500 ms 的點位與耗時、斷線原因、每段連線持續多久，並每 10 分鐘彙總一次讀寫延遲，用來判斷 PLC 是否變慢。

```powershell
python opcua_io.py --list                     # 列出點位，不連線
python opcua_io.py --read-all                 # 讀取全部點位
python opcua_io.py --read ccd_trigger
python opcua_io.py --write ccd_trigger 1      # 手動觸發一次拍照
```

### 觸發流程（`vision_cycle.py`）

1. 程式啟動、第一次連上 PLC 時，將全部 `VisionResult` 點位清為 0（`Valid=False`）；斷線重連不會再清。`CCDTrigger` 不清，程式停機期間 PLC 已發出的觸發，就緒後照常處理。
   之後每 50 ms 讀取 `CCDTrigger`。
2. `CCDTrigger=1` 且 PLC 為 1（運行）時觸發；PLC 不是運行時先不處理，`CCDTrigger` 保持 1，等 PLC 進入運行再拍。`plc.wait_for_running` 設 `false` 時不看設備狀態，直接觸發（測試用）。
3. 拍照，拍完立刻寫 `CCDTrigger=0`（拍照失敗也會清 0）。
4. 計算螺絲孔中心，換算成手臂要移動的差值（mm，見下節），再除以 `position_unit_mm` 四捨五入成整數（0.01 mm 為單位時 12.3456 mm → 1235），依 `plc.pose1_side`（預設左邊的孔先）放入 `Pose[0]`、`Pose[1]`：
   - 一孔：`PoseCount=1`，座標寫入 `Pose[0]`，`Pose[1]` 清為 0。
   - 兩孔：`PoseCount=2`，依序寫入 `Pose[0]`、`Pose[1]`。
5. 回寫順序：`Valid=False` → 座標 → `PoseCount` → `ErrorCode` → **最後寫 `Valid=True`**，PLC 以此判斷處理完畢，讀完將 `Valid` 清 0。
6. 連線中斷時每秒重連；寫到一半中斷的結果會在重連後重寫。

`Valid` 只代表「處理完畢」，找不到孔也會寫 1；是否成功看 `ErrorCode`（0 才有座標）：

| `ErrorCode` | 意義 | `PoseCount` |
|---|---|---|
| 0 | 正常 | 1 或 2 |
| 1 | 找不到螺絲孔 | 0 |
| 2 | 相機等硬體異常（同時 `CCD_Equipment_status=3`） | 0 |
| 9 | 其他未預期錯誤（設定錯誤、座標超出 INT 範圍等） | 0 |

### 送給 PLC 的 X、Y

送的是手臂從**拍照位置**到要鎖的位置要移動多少，不是絕對座標：

```
Pose.X = 手臂 Y 移動量 = −相機 x + tool_offset_mm 的 Y      （image_x_axis = "-Y"）
Pose.Y = 手臂 Z 移動量 = −相機 y + tool_offset_mm 的 Z      （image_y_axis = "-Z"）
```

- 正負號是手臂座標系（`robot.coordinate`，目前是 Base）的方向：`Pose.X` 為正，手臂往 +Y 走；`Pose.Y` 為正，往 +Z 走。`Pose.X／Y` 對應到手臂 Y／Z 由手臂端處理。
- 例：2026-12-24 的校正照片，孔在 (752.0, 964.0) px，相機座標 (3.309, 4.242) mm，`tool_offset_mm` = `[50.231, 4.558, 78.073]` → X = −3.309 + 4.558 = **+1.249 mm**，Y = −4.242 + 78.073 = **+73.831 mm**，PLC 收到 `(125, 7383)`。
- 手臂 X（拍攝方向，`tool_offset_mm` 的第一個值）**不會送出**，下壓深度由手臂程式決定。
- 手臂要以拍照當下的位置當起點加上差值，座標系要和 `robot` 設定相同。視覺程式觸發時不讀手臂座標。
- **拍照時的工具角度要和校正時相同。** `tool_offset_mm` 會跟著工具轉：2026-12-24 早上和下午的工具繞手臂 X 差約 4 度，量到的 Y 差值就從 0.4 變成 4.6 mm。拍照姿態改過就要重新校正。

### 正式流程（`vision_runner.py`）

Basler 相機拍照 → `screw_hole_detector` 找孔 → 換算成手臂要移動的差值 → 回寫 PLC，觸發與回寫流程同上。正式相機為 a2A3536-9gcPRO，測試用 acA2500-14gc，兩台的設定名稱差異由程式處理。

需要 `pypylon`（`python -m pip install pypylon`，已內含 pylon 執行檔，不必另裝 pylon）。用 pylon Viewer 調整相機時，要先關掉 Viewer 本程式才開得到相機。

```powershell
python vision_runner.py --list-cameras        # 列出相機型號、序號、IP
python vision_runner.py --snap                # 拍一張並找孔，不連 PLC；原圖與標註圖存到 results_snap/
python vision_runner.py --snap --target       # 改找印刷靶紙的圓心與藍色墨水印子（見「印刷靶紙與墨水打點」）
python vision_runner.py                       # 正式執行，Ctrl+C 結束
```

- 啟動時讀一次 `configs/config.json`，改設定後要重新啟動。設定錯誤，或 `calibration`、`robot.tool_offset_mm` 未填時直接結束（由 `start_vision.bat` 每 10 秒重試，日誌會寫原因）。
- 找不到相機、相機被占用：`CCD_Equipment_status=3`，每秒重試，找到後轉為 1。
- 影像沒收完整（網路掉封包，日誌 `0xE1000014`）：立刻重拍，最多共拍 3 次，日誌記 `picture 1 of 3 incomplete` 警告；3 次都失敗才回 `ErrorCode=2`。重拍時 `CCDTrigger` 還沒清 0。警告常出現時，檢查相機網路線、接頭和交換器。
- 拍照中相機斷線：該次回 `ErrorCode=2`、狀態 3，下一次觸發自動重新連線；成功拍到後狀態恢復為 1。
- 找不到孔：`ErrorCode=1`，原圖依 `images.save` 存檔供事後分析。
- **換相機（解析度或倍率不同）時，要重新標定 `calibration`，並確認 `detector.min_radius_fraction`／`max_radius_fraction` 仍涵蓋孔徑**（比例以影像短邊為基準）。先用 `--snap` 確認找得到孔。

### 流程測試（不接相機、不跑演算法）

`flow_test_runner.py` 走完整的 PLC 觸發與回寫流程，但每次觸發都回傳 `configs/test_config.json` 裡的固定點位：

```json
{
  "opcua_config": "opcua_nodes.json",
  "pose_count": 2,
  "poses": [{"x": 1000, "y": 500}, {"x": 2000, "y": 500}],
  "error_code": 1,
  "process_delay_ms": 200
}
```

- `poses`：直接填 PLC 收到的整數，**1 = 0.01 mm**（`position_unit_mm`），範圍 -32768～32767，不接受小數。上例 PLC 收到 `(1000, 500)`、`(2000, 500)`，即 (10 mm, 5 mm)、(20 mm, 5 mm)。
- `pose_count`：1 或 2 取前幾個點位回傳；0 模擬找不到孔，回寫 `PoseCount=0` 及 `error_code`（`Valid` 仍寫 1）。
- `process_delay_ms`：模擬處理時間。
- 每次觸發都會重新讀檔，執行中直接改檔即可切換情境，不用重啟。

```powershell
python flow_test_runner.py                    # Ctrl+C 結束，結束時寫 CCD_Equipment_status=0
```

### 開機自動執行

- `start_vision.bat`：執行 `ENTRY` 指定的程式，程式結束或當掉時，10 秒後自動重啟。2026-12-25 起是正式流程 `ENTRY=vision_runner.py`；要跑流程測試時改為 `ENTRY=flow_test_runner.py`。改完要關掉主控台視窗再重新執行 `start_vision.bat`（或重新登入）才生效。
- `scripts/install_autostart.bat`：在「啟動」資料夾建立捷徑（登入後自動執行 `start_vision.bat`），並關閉 AC 電源下的睡眠與休眠。不需系統管理員權限。
- `scripts/uninstall_autostart.bat`：移除啟動捷徑。
- 日誌寫在 `logs/vision.log`，每天午夜換檔，保留 30 天。
- 要停止程式，直接關閉主控台視窗。
- 部署到新電腦的完整步驟（網卡省電、睡眠、Windows 更新、網路、驗收）見 [DEPLOY.md](DEPLOY.md)，寫給新電腦上的 AI agent 照做。

## 手眼校正：拍照同時讀手臂座標

相機裝在手臂上。校正時讓手臂帶著相機對同一個孔走幾個位置，每拍一張就記下手臂當下的座標和孔的像素位置，再擬合出「像素 → 手臂座標」的關係：每像素幾 µm、影像軸指向手臂哪個方向、有沒有鏡像、手臂重複精度。預設用真的產品孔（`--snap` 用的同一套演算法）；加 `--target` 改追印刷靶紙的圓心（見[印刷靶紙與墨水打點](#印刷靶紙與墨水打點--target)）。

### `robot`：ABB 手臂連線（Robot Web Services）

| 鍵 | 預設 | 說明 |
|---|---|---|
| `rws_url` | `null` | 控制器網址。IRC5（RobotWare 6）用 `http://<IP>`，OmniCore（RobotWare 7）用 `https://<IP>`，程式依開頭自動選 RWS 1.0／2.0。`null` 不連手臂，座標改為手動輸入。 |
| `username`／`password` | `"Default User"`／`"robotics"` | 控制器登入帳密（ABB 出廠預設）。 |
| `mechunit` | `"ROB_1"` | 機械單元。 |
| `tool`／`wobj`／`coordinate` | `"tool0"`／`"wobj0"`／`"Base"` | 讀哪個工具在哪個座標系的位置。**要和手臂程式套用視覺偏移時用的座標系相同**，量出來的軸向才是那個座標系的軸向。拍照姿態角度固定時，工具用 `tool0` 即可（法蘭和工具尖端的平移量相同）。`coordinate` 可為 `Base`、`World`、`Tool`、`Wobj`。 |
| `verify_tls` | `false` | OmniCore 用自簽憑證，預設不驗證；已安裝信任憑證時可改 `true`。 |
| `image_x_axis`／`image_y_axis` | `"+X"`／`"+Y"` | 影像往右（x 變大）、往下（y 變大）各是手臂哪個方向，填 `+X`、`-X`、`+Y`、`-Y`、`+Z`、`-Z` 其中之一。手臂往這個方向走，畫面也往這個方向看過去，所以孔在影像裡會往反方向移；剩下的那一軸是相機的拍攝方向。正式流程和 `calibration_gui.py` 都用它把相機座標換成手臂移動量。目前的相機沿手臂 X 往下拍，填 `"-Y"`／`"-Z"`：Y 變大時孔往影像右邊移，Z 變大時孔往影像下面移。 |
| `tool_offset_mm` | `null` | 手臂 X、Y、Z（mm）：拍照位置時，從相機座標原點到要鎖螺絲的位置差多少。要鎖的座標 = 拍照時手臂座標 + 相機換算 + 這個值，工具角度沿用拍照時。數值照 `touch.txt` 最後的「建議 robot.tool_offset_mm」填。正式流程把後兩軸的差值加進送 PLC 的 X、Y。拍照時的工具角度改變就要重新量。`null` 不計算要鎖的座標，`vision_runner.py` 也不會啟動。 |

只用 Python 內建模組，不需另外安裝套件。先確認連得到：

```powershell
python robot_pose.py              # 印出 X Y Z (mm) 與 EZ EY EX (度)；教導器選相同工具、座標系時應一致
```

連不到時：確認電腦與控制器同網段；IRC5 接服務埠（192.168.125.1）可直接使用，接其他網路埠需要控制器有 PC Interface 選項；OmniCore 確認控制器防火牆允許 Robot Web Services。

`rws_url` 有填時，`python vision_runner.py --snap` 也會在拍照後印出當下的手臂座標。

### 擷取樣本

```powershell
python calibration_capture.py             # Enter 拍一筆，q 結束
python calibration_capture.py --target    # 同上，但追靶紙上的圓環／圓點中心
```

每按一次 Enter：讀手臂座標 → 拍照 → 再讀一次手臂座標 → 找孔。前後兩次座標不同（相差超過 0.002 mm 或 0.002 度）表示拍照時手臂還在動，這筆不存，畫面會提示重拍。讀不到手臂時改為手動輸入 `X Y`（或 `X Y Z EZ EY EX`）。

也可以用視窗操作（先關掉 pylon Viewer）：

```powershell
python calibration_gui.py            # 拍螺絲孔，再把起子移到孔上，比對手臂和相機
python calibration_gui.py --target   # 改追靶紙的圓心和墨水印子 B − A
```

或直接點兩下 `start_calibration.bat`（螺絲孔）。結束時關校正視窗，不要關黑色的主控台視窗。

左邊是即時畫面（黃十字是畫面中心），按 Enter 或「拍照」後，右邊顯示標註圖、每個孔的像素座標和相機座標（mm）。`robot.rws_url` 有填時顯示手臂目前座標，並跟著每筆存檔；沒填時可以手動輸入。右上角是相機目前的曝光、增益、白平衡，數值變了就是相機設定跑掉了。找不到孔的照片不存。

#### 比對手臂和相機

拍完後用教導器把起子移到孔上（畫面有兩個孔時，先選「孔 1」或「孔 2」），按空白鍵或「手臂已移到孔上，記錄」。程式讀兩次手臂座標，間隔 0.2 秒；兩次不同表示手臂還在動，這筆不記錄。讀到後和拍照時比：

| 項目 | 意思 |
|---|---|
| 手臂移動 | 現在 − 拍照時的手臂座標，沿 `image_x_axis`／`image_y_axis` 那兩軸（目前是 Y、Z）。拍攝方向那一軸（目前是 X）列在括號裡，不比對。 |
| 相機換算 | 孔的相機座標（影像軸向）依 `image_x_axis`／`image_y_axis` 換成手臂方向。 |
| 差（手臂 − 相機） | 軸向和 `mm_per_pixel` 都對時，每一筆都一樣，就是相機座標原點到起子的偏移量。 |

表格下方顯示各筆差的平均和最大 − 最小。最大 − 最小很小，表示軸向和比例都對；很大，而且跟孔在畫面的位置有關時，表示軸向填反了、`mm_per_pixel` 不對，或相機轉了一個角度。工具角度（EZ／EY／EX）和拍照時不同會警告，因為轉動也會讓起子移位。

每次記錄存一列到同一個資料夾的 `touch.csv`：孔的像素與相機座標、拍照時與記錄時的手臂座標、`move_x/y/z`（三軸移動量）、`expect_*`（相機換算）、`diff_*`（差；拍攝方向那一軸留空）。同時重寫 `touch.txt`，內容相同，排成用記事本看得清楚的表格：

```
　　　　　          X          Y          Z         EZ         EY         EX
拍照時手臂    290.850    142.114    774.777    -94.955    -86.008    -83.695
移到孔上　    341.012    139.003    848.593    -94.890    -86.015    -83.756
手臂移動　    +50.162     -3.111    +73.816
相機換算　                -3.362     -4.200
差值　　　                +0.251    +78.017
```

最後是全部記錄的差值平均、最大減最小，以及「建議 robot.tool_offset_mm」。舊的資料夾只有 `touch.csv` 時，可補產生 `touch.txt`：

```powershell
python calibration_gui.py --report results_calibration\20261224_115817
```

輸出在 `results_calibration/<日期_時間>/`：每筆的原圖 `001.png`…（視窗拍螺絲孔時另存標註圖 `001_holes.png`），以及 `samples.csv`（手臂 `X Y Z EZ EY EX`、找到幾個孔、`hole1`／`hole2` 的像素座標，孔的編號同 `pose1_side`）。`--target` 時 `hole1` 是靶的圓心，另存標註圖 `001_target.png`；畫面裡有藍色墨水印子時，`mark_x_px`／`mark_y_px`／`turn_match` 記下印子的交叉點，畫面上也印出 B − A。

拍法：

- Z 和工具角度維持正式拍照時的值，只動 X、Y。
- X、Y 都要動：3×3 網格，或沿 X 一條線加沿 Y 一條線，範圍讓孔跑過大半個畫面。
- 同一個位置來回多拍幾次（例如中心點拍 3～5 次，每次先移開再回來），可看出重複精度。
- 要一直追同一個孔。畫面有兩個孔時，其中一個跑出畫面，剩下的那個會變成 `hole1`；找到的孔數改變時程式會警告。

#### 算出要鎖的座標，手動移過去驗證

`robot.tool_offset_mm` 有填時，每次拍照後每個孔多一行「要鎖的座標 X Y Z」：

```
要鎖的座標 = 拍照時手臂座標 + 相機換算 + tool_offset_mm   （工具角度沿用拍照時）
```

1. 手臂停在拍照位置，按 Enter 拍照。
2. 用教導器（選 `tool0`、Base 座標系，同 `robot` 設定）照「要鎖的座標」手動移過去。手臂座標下面的藍字即時顯示「還差 X Y Z」，三軸都在 0.01 mm 內會顯示「已到位」；兩個孔時，「起子移到」選哪個孔就顯示哪個孔。
3. 到位後看起子有沒有對準孔。沒對準就微調到對準，再按空白鍵記錄：多出「預測要鎖」和「實際 − 預測」，就是預測差多少。
4. 幾筆之後，把 `touch.txt` 最後的「建議 robot.tool_offset_mm」填回設定，再拍幾次驗證「實際 − 預測」是否變小。

### 擬合與判讀

```powershell
python calibration_capture.py --fit results_calibration\20261218_101500\samples.csv
python calibration_capture.py --fit ...\samples.csv --hole 2    # 改用第 2 個孔
```

| 輸出 | 意思 |
|---|---|
| `X = a*u + b*v + c`／`Y = d*u + e*v + f` | 孔在像素 (u, v) 時，手臂要在哪裡才會看到它在那個位置（mm）。相機跟著手臂動，所以係數的正負號和孔在畫面裡移動的方向相反。 |
| `image x (right): 4.4021 um/px, points to robot +X (… +0.38 deg off)` | 影像 x 方向每像素幾 µm，以及影像往右等於手臂哪個方向、偏了幾度。 |
| `image y (down)` | 同上，影像往下的方向。 |
| `one axis is mirrored` | 影像 x→y 的旋轉方向和手臂 X→Y 相反（一軸反向）。相機朝下拍、手臂 Z 朝上時通常如此，屬正常。 |
| `angle between image x and y` | 應接近 90 度；差很多表示資料有問題。 |
| `mm_per_pixel_x/y` | 可填回 `calibration` 的比例。 |
| `robot reading - position from the picture` | 每筆手臂讀值與由影像推回的位置差多少 µm，包含手臂定位誤差、孔中心量測誤差。某一筆特別大時，看那張圖是否抓錯孔。 |
| `same robot reading, taken again` | 手臂讀值相同（0.005 mm 內）的幾筆，實際落點彼此差多少 µm，即相機看到的重複精度（含停止後的殘振）。 |

Z 或工具角度在樣本間有變化時會印 `WARNING`。

`--fit` 目前假設影像平面是手臂 X／Y（相機沿 Z 拍）。相機沿手臂 X 拍時（`image_x_axis`／`image_y_axis` 是 Y、Z），擬合結果不適用，先用上面的視窗比對。

回寫 PLC 的差值套用比例、`image_x_axis`／`image_y_axis` 的方向和 `tool_offset_mm`，**不會依這裡量到的角度（例如偏 0.38 度）旋轉**。角度要補償時，需另外在程式加入旋轉。

### 印刷靶紙與墨水打點（`--target`）

`target_detector.py` 在靶紙上找兩樣東西：

- **A：黑色圓環（或實心圓點）的中心。** 取外框完整在畫面內、最靠近畫面中心的圓，用外緣擬合橢圓。墨水壓到圓環不會把中心拉偏。擬合前先濾掉黑色裡的白點，並把打光不均拉平。
- **B：藍色墨水印子的交叉點。** 起子頭（鑽頭狀尖端）沾藍色墨水，在靶中央的空白處壓一次，繞起子軸轉 90 度再壓一次。兩次的印子合起來，繞那根軸轉 90 度後會和自己重疊；程式找「轉 90 度後和自己最吻合」的點當 B。印子是閃電形、S 形都可以，不必是直線。

```powershell
python vision_runner.py --snap --target          # 拍一張：A、B、B − A，標註圖存到 results_snap/
python target_detector.py <圖檔或資料夾>         # 分析存好的圖：標註圖與 target_results.csv 存到 results_target/
python calibration_capture.py --target           # 校正樣本追靶的圓心；有墨水時也記 B
python vision_runner.py --target                 # PLC 正式流程，但 Pose1 回傳到靶圓心的差值（只用於校正驗證）
```

輸出（用靶紙 PDF 做的模擬圖，不是實拍）：

```
ring centre A px=(1249.99, 994.42)  outer 750.1 px, inner 470.3 px
ink crossing B px=(1281.36, 971.44)  turn match 1.00
B - A = (+31.36, -22.98) px = (+138.0, -101.1) um, 171.1 um  (image x right, y down)
```

- B − A 是起子實際落點和靶心差多少。µm 用 `calibration.mm_per_pixel_x/y` 換算，方向是**影像**的 x（右）、y（下）；對應到手臂哪個方向，看 `--fit` 印出的軸向。
- A、B 在同一張紙上，壓完拍一張就量得到，和手臂回到拍照點準不準無關。
- 標註圖左上角是 A（紅）、B（紫）附近的放大圖。
- `turn match`（0～1）：印子轉 90 度後和自己吻合的程度。低於 `ink_min_turn_match` 會印 WARNING：可能只壓了一次，或兩次的中心不在同一點（尖端不在旋轉軸上，或紙在兩次之間動了）。
- B 是**轉動軸**的位置：轉起子主軸，B 是主軸中心；用手臂第 6 軸繞 TCP 轉，B 是 TCP。尖端偏離轉動軸時兩次印子會錯開，`turn match` 下降。
- 墨水壓在黑色上看不見。印子碰到圓環時會警告，B 可能偏；打點要落在中央空白處（A 區空白直徑 2 mm，B 區 1 mm）。
- 要彩色相機，白平衡要調好；分辨墨水靠的是顏色。找不到藍色時，改把圓環內比紙暗的部分當成印子（墨水很淡、白平衡跑掉時）。

`configs/config.json` 的 `target`：

| 鍵 | 預設 | 說明 |
|---|---|---|
| `min_diameter_fraction`／`max_diameter_fraction` | `0.03`／`0.9` | 圓環外徑的範圍，影像短邊的比例。 |
| `speckle_fraction` | `0.011` | 濾掉黑色裡的白點（碳粉空隙、紙纖維），影像短邊的比例；`0` 不濾。 |
| `background_fraction` | `0.4` | 用多大的範圍估計紙的亮度來拉平打光，影像短邊的比例，要比實心圓點大；`0` 不拉平。 |
| `ink_min_blue` | `12` | 墨水要比紙和黑色印刷藍多少（Lab b）。紙上的藍色纖維被當成墨水時調高，淡的印子找不到時調低。 |
| `ink_min_dark` | `15` | 找不到藍色時，圓環內比紙暗多少才算印子（紙 = 200）。 |
| `ink_min_area_px` | `50` | 比這小的藍點不算。 |
| `ink_min_turn_match` | `0.6` | `turn match` 低於此值時警告。 |

合成影像和靶紙 PDF 的模擬圖中心誤差 < 0.1 px。2026-12-23 用 acA2500-14gc 實拍：圓環在打光不均、白平衡偏掉時都找得到，內外圈圓心差約 1～4 px；實際準度還沒用其他方法驗證。

## 演算法與適用範圍

定位目標依工件而定，由影像內容自動判斷，不看檔名：

- **黑色工件**：**顆粒銀環的外緣**，即黑色外環與內側顆粒狀銀色環的交界（標註範例 `image/right_black_3_mark.bmp`）。外層鍍銅不一定是正圓，其中心與螺絲孔可偏差 10～20 px，因此只用來圈定搜尋範圍。輸出 `method=granular_ring_outer_edge`。
- **白色工件**：沒有顆粒銀環，定位**金色圓環的內側邊界**，即暗色孔口與金色孔緣的交界。輸出 `method=gold_inner_edge`。

框線與中心都由指定邊界重新擬合，不直接放大原框線。

括號內是 `configs/config.json` 中對應的 `detector` 參數。

1. 縮圖（`working_width`）在 Lab b 色彩通道以金色區域輪廓搜尋候選，半徑限制在 `min／max_radius_fraction`。不使用檔名或固定孔位座標，剔除只包住反光碎片的狹長輪廓。已移除霍夫圓候選：它每張要 0.4～2.4 s（黑色工件表面紋理多、邊緣點多），在範例影像及擾動測試中從未補到輪廓漏掉的孔，白色工件上還會抓到外圈鍍銅的半徑。整張處理約 0.1 s。
2. 回到原圖，以極座標對圓周取樣，沿角度平滑並循環銜接 0°／360°。
3. 沿徑向找第一次進入金色材質（b ≥ `gold_b_threshold`）的位置，再在附近找正向色彩梯度；排除更外側刮痕或亮點。用拋物線插值精修徑向邊緣。
4. 迭代剔除缺口及離群點、擬合橢圓並重取樣，以有效圓周比例（`min_coverage`）、內外色彩差（`gold_min_contrast`）、形狀（`gold_min_axis_ratio`）及殘差（`max_residual_px`）篩選，依分數最多選出 `max_holes` 個孔（`gold_inner_edge`）。
5. 在金圈內 `ring_search_min`～`ring_search_max`（0.45～0.88）倍半徑範圍計算局部紋理強度（灰階高頻能量）。顆粒銀環的紋理明顯高於外側平滑的黑環時（中位數至少 `ring_min_contrast_ratio` 倍且相差 ≥ `ring_min_contrast`），判定為黑色工件：
   每條射線**由外往內**找第一個高於門檻（黑環值往銀環值 `ring_edge_threshold`＝30%）的位置，避開顆粒間的暗縫；迭代剔除離群點、擬合橢圓，並以銀環本身重新置中再取樣兩次。輸出 `granular_ring_outer_edge`。
   有銀環但擬合品質不足時（有效圓周 < `min_coverage`、殘差 > `max_residual_px`、長短軸比 < `ring_min_axis_ratio`、偏離金圈中心 > `ring_max_center_offset` 等）直接回報失敗，不退回鍍銅邊界；這種孔確定是開著的，不能當成已鎖螺絲而略過。
6. 同一工件的兩孔種類相同，黑色工件的每個開孔都有顆粒銀環。若有孔判定有銀環，另一個只有金色邊界、沒有銀環的孔視為螺絲頭擋住的孔，不回傳。

目前假設開孔完整可見，拍攝倍率及外觀與範例接近。

**已鎖螺絲的孔尚未用實拍照片驗證。** 以塗掉一孔的模擬影像測試：整個金環被蓋住時正確只回傳開孔；白色工件若螺絲頭外圍仍看得到金環，被蓋住的孔會被當成開孔回傳（黑色工件由第 6 步排除）。另外，漏偵測的開孔和已鎖螺絲在結果上無法區分，都只是少回傳一孔。取得一孔已鎖螺絲的實拍照片後需再驗證。

候選半徑預設為影像短邊的 8.5%～20%，涵蓋黑色工件較大的金圈內緣；這個範圍用來排除其他小孔。倍率改變時調整 `config.json` 的 `min_radius_fraction`／`max_radius_fraction`。

`score` 是候選排序分數，**不是正確率或信心機率**。`fit_residual_px` 是金屬環輪廓到橢圓的 RMS 殘差，**不是中心定位誤差**；反光顆粒會使輪廓殘差較大，但擬合中心仍可能穩定。`angle_deg` 遵循 OpenCV 橢圓短軸方向，尺寸以原圖像素表示。

## 驗證 5 px 目標

```powershell
& 'C:\ProgramData\anaconda3\python.exe' -m unittest discover -v -s tests -t .
& 'C:\ProgramData\anaconda3\python.exe' validate_detector.py
```

- `validate_detector.py` 使用 `configs/config.json` 的 `detector` 參數（`--config` 可指定其他檔），單元測試使用程式內建預設值。
- 提供的 9 張影像都定位到兩孔，共 18 個中心。
- 每張測試亮度 ×0.8／×1.2、平移 `(37, -29)` px、旋轉 7°、縮放 0.75、像素雜訊 σ=3，共 54 組。縮放案例會換算回原圖像素；最新通過狀態及中心漂移見 `results/validation.json`。
- 兩組空白影像測試皆正確拒絕，完整報告在 `results/validation.json`。
- 單元測試另外檢查合成橢圓的已知中心與直徑、只有一個開孔、黑色工件一孔被螺絲頭擋住、空白、錯誤輸入及提供的全部影像。合成黑色工件的外層鍍銅故意偏心 `(28, -22)` px，確認程式依顆粒銀環外緣定位。紋理濾波會使顆粒邊界略為外擴，`diameter_*` 可能大幾個 px；外擴各方向一致，不影響中心。

**擾動測試驗證穩定性，不能證明真實影像的絕對定位誤差小於 5 px。** 要驗收絕對誤差，需人工確認的 18 個中心。標註 JSON 格式如下（數值僅示意，請填自己的基準）：

```json
{
  "mid.bmp": [[700.0, 970.0], [1890.0, 975.0]]
}
```

每個檔名都提供兩個中心，再執行：

```powershell
python validate_detector.py --labels labels.json --tolerance 5
```

報告會另外列出 `absolute_accuracy`；缺少任何一張的標註會回報未通過。
