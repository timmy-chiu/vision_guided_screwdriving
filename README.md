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
- `results/centers.csv`：每孔一列，含 `x, y`、橢圓尺寸、圓周有效比例及擬合殘差。
- `results/detections.json`：每張影像的成功／失敗狀態、處理時間、參數及孔位。

座標單位是**原圖像素**，左上角為 `(0, 0)`，x 向右、y 向下；每張由左到右編號 1、2。沒有相機標定，因此不輸出 mm 或機械手臂座標。找不齊兩孔時，該張回報 `failed`，CLI 結束碼為 1，不補造中心。

## 在其他程式中呼叫

```python
from screw_hole_detector import DetectionError, detect_holes, read_image

image = read_image("image/mid.bmp")
try:
    holes = detect_holes(image)  # 也可直接傳入相機的 BGR uint8 ndarray
    centers = [(hole.x, hole.y) for hole in holes]
    print(centers)
except DetectionError as error:
    print(f"定位失敗：{error}")
```

## PLC OPC UA 通訊

連線資訊與點位表在 `configs/opcua_nodes.json`（`opc.tcp://192.168.10.1:4840`，匿名登入），對應 PLC 的 `Vision::VisionIO.var`／`VisionIO.typ`：

| 方向 | 點位 | 型別 | 說明 |
|---|---|---|---|
| PLC → 電腦 | `Equipment_status` | INT | PLC 設備狀態，見下表 |
| PLC ⇄ 電腦 | `CCDTrigger` | INT | 拍照觸發：PLC 寫 1，電腦拍完照寫回 0 |
| 電腦 → PLC | `CCD_Equipment_status` | INT | 視覺設備狀態，見下表 |
| 電腦 → PLC | `CCD_Heartbeat` | INT | 心跳，每秒 0／1 切換 |
| 電腦 ⇄ PLC | `VisionResult.Valid` | BOOL | 處理完畢：電腦寫 1，PLC 讀完清 0 |
| 電腦 → PLC | `VisionResult.ErrorCode`／`PoseCount` | INT | 視覺結果 |
| 電腦 → PLC | `VisionResult.Pose[0..1].X`／`.Y` | INT | 孔位，單位 mm，四捨五入 |

兩個狀態點位共用代碼：**0 停止、1 運行、2 復歸、3 異常**。視覺端回報自身狀態：程式連線並初始化時寫 2，就緒後寫 1，正常結束寫 0，相機等硬體異常寫 3；之後一次成功的拍照會恢復為 1。

```powershell
python opcua_io.py --list                     # 列出點位，不連線
python opcua_io.py --read-all                 # 讀取全部點位
python opcua_io.py --read ccd_trigger
python opcua_io.py --write ccd_trigger 1      # 手動觸發一次拍照
```

### 觸發流程（`vision_cycle.py`）

1. 程式啟動、第一次連上 PLC 時，將全部 `VisionResult` 點位清為 0（`Valid=False`）；斷線重連不會再清。`CCDTrigger` 不清，程式停機期間 PLC 已發出的觸發，就緒後照常處理。
   之後每 50 ms 讀取 `CCDTrigger`。
2. `CCDTrigger=1` 且 PLC 為 1（運行）時觸發；PLC 不是運行時先不處理，`CCDTrigger` 保持 1，等 PLC 進入運行再拍。
3. 拍照，拍完立刻寫 `CCDTrigger=0`（拍照失敗也會清 0）。
4. 計算螺絲孔中心並換算成真實世界座標（mm），依左到右放入 `Pose[0]`、`Pose[1]`：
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

### 流程測試（不接相機、不跑演算法）

`flow_test_runner.py` 走完整的 PLC 觸發與回寫流程，但每次觸發都回傳 `configs/test_config.json` 裡的固定點位：

```json
{
  "opcua_config": "opcua_nodes.json",
  "pose_count": 2,
  "poses": [{"x": 100.0, "y": 50.0}, {"x": 200.0, "y": 50.0}],
  "error_code": 1,
  "process_delay_ms": 200
}
```

- `pose_count`：1 或 2 取前幾個點位回傳；0 模擬找不到孔，回寫 `PoseCount=0` 及 `error_code`（`Valid` 仍寫 1）。
- `process_delay_ms`：模擬處理時間。
- 每次觸發都會重新讀檔，執行中直接改檔即可切換情境，不用重啟。

```powershell
python flow_test_runner.py                    # Ctrl+C 結束，結束時寫 CCD_Equipment_status=0
```

## 演算法與適用範圍

定位目標依工件而定，由影像內容自動判斷，不看檔名：

- **黑色工件**：**顆粒銀環的外緣**，即黑色外環與內側顆粒狀銀色環的交界（標註範例 `image/right_black_3_mark.bmp`）。外層鍍銅不一定是正圓，其中心與螺絲孔可偏差 10～20 px，因此只用來圈定搜尋範圍。輸出 `method=granular_ring_outer_edge`。
- **白色工件**：沒有顆粒銀環，定位**金色圓環的內側邊界**，即暗色孔口與金色孔緣的交界。輸出 `method=gold_inner_edge`。

框線與中心都由指定邊界重新擬合，不直接放大原框線。

1. 縮圖在 Lab b 色彩通道搜尋圓形與金色區域輪廓。不使用檔名或固定孔位座標，剔除只包住反光碎片的狹長輪廓。
2. 回到原圖，以極座標對圓周取樣，沿角度平滑並循環銜接 0°／360°。
3. 沿徑向找第一次進入金色材質的位置，再在附近找正向色彩梯度；排除更外側刮痕或亮點。用拋物線插值精修徑向邊緣。
4. 迭代剔除缺口及離群點、擬合橢圓並重取樣，以有效圓周比例、內外色彩差、形狀及殘差篩選，選出兩孔（`gold_inner_edge`）。
5. 在金圈內 0.45～0.88 倍半徑範圍計算局部紋理強度（灰階高頻能量）。顆粒銀環的紋理明顯高於外側平滑的黑環時（中位數至少 2 倍且相差 ≥ 4），判定為黑色工件：
   每條射線**由外往內**找第一個高於門檻（黑環值往銀環值 30%）的位置，避開顆粒間的暗縫；迭代剔除離群點、擬合橢圓，並以銀環本身重新置中再取樣兩次。輸出 `granular_ring_outer_edge`。
   有銀環但擬合品質不足時（有效圓周 < 60%、殘差 > 5 px、長短軸比 < 0.9 等）直接回報失敗，不退回鍍銅邊界。

目前假設每張恰有兩個完整可見的主鎖孔，拍攝倍率及外觀與範例接近。候選半徑預設為影像短邊的 8.5%～20%，涵蓋黑色工件較大的金圈內緣；這個範圍用來排除其他小孔。尺寸改變可調整：

```powershell
python screw_hole_detector.py image --min-radius-fraction 0.07 --max-radius-fraction 0.22
```

`score` 是候選排序分數，**不是正確率或信心機率**。`fit_residual_px` 是金屬環輪廓到橢圓的 RMS 殘差，**不是中心定位誤差**；反光顆粒會使輪廓殘差較大，但擬合中心仍可能穩定。`angle_deg` 遵循 OpenCV 橢圓短軸方向，尺寸以原圖像素表示。

## 驗證 5 px 目標

```powershell
& 'C:\ProgramData\anaconda3\python.exe' -m unittest discover -v -s tests -t .
& 'C:\ProgramData\anaconda3\python.exe' validate_detector.py
```

- 提供的 9 張影像都定位到兩孔，共 18 個中心。
- 每張測試亮度 ×0.8／×1.2、平移 `(37, -29)` px、旋轉 7°、縮放 0.75、像素雜訊 σ=3，共 54 組。縮放案例會換算回原圖像素；最新通過狀態及中心漂移見 `results/validation.json`。
- 兩組空白影像測試皆正確拒絕，完整報告在 `results/validation.json`。
- 單元測試另外檢查合成橢圓的已知中心與直徑、缺少一孔、空白、錯誤輸入及提供的全部影像。合成黑色工件的外層鍍銅故意偏心 `(28, -22)` px，確認程式依顆粒銀環外緣定位。紋理濾波會使顆粒邊界略為外擴，`diameter_*` 可能大幾個 px；外擴各方向一致，不影響中心。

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
