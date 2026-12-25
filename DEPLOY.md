# 視覺鎖螺絲程式：新電腦部署步驟

更新：2026-12-17

這份給要部署的新電腦上的 AI agent：照順序做完，PLC 讀寫連續 10 分鐘 0 次超過 500 ms 才算完成。原機（ASUS NUC15CRHU5，172.16.12.12）在 2026-12-16 連 PLC 約 2 小時，每 10 分鐘約 12,030 次讀寫，平均 2.0 ms，最大 33 ms，0 次超過 500 ms。

指令都在 PowerShell 執行，第 5 步 clone 之後在專案根目錄執行。PLC 位址是 `opc.tcp://172.16.12.1:4840`；「flow_test_runner PLC 延遲比對測試報告」裡的 192.168.10.x 是 2026-12-14 之前的測試網段，不要照那份設定。

## 開始前先問使用者

下面四件事程式和這份文件都無法替你決定，先問清楚再動手：

1. 這台電腦在 PLC 網段要用哪個 IP。網段是 172.16.12.0/24，不可和其他設備重複：172.16.12.1 是 PLC，172.16.12.12 是原機。
2. 這台要連哪一台 PLC。預設是 `opc.tcp://172.16.12.1:4840`，機台的 PLC 位址不同時，要拿到正確位址。
3. 什麼時候可以做第 8 步的驗收。驗收時同一台 PLC 不可有其他電腦連著（原機登入後會自動執行視覺程式，連 172.16.12.1），PLC 也不可在生產，因為測試程式每次觸發都回傳固定點位。
4. 相機接好了沒有、是哪一型。正式相機是 Basler a2A3536-9gcPRO，測試用 acA2500-14gc。

## 部署步驟

### 1. 關閉網卡省電（PCIe ASPM）、睡眠與休眠，一定要做

原機的內建網卡 Intel I226-V 在 ASPM（電源選項的「連結狀態電源管理」）設成「最大省電」時，PLC 讀寫每分鐘會卡住 8～10 次、每次 0.5～2 秒；關掉後 0 次。其他型號也照做，只會多一點耗電。

```powershell
powercfg /setacvalueindex SCHEME_CURRENT SUB_PCIEXPRESS ASPM 0
powercfg /setdcvalueindex SCHEME_CURRENT SUB_PCIEXPRESS ASPM 0
powercfg /setactive SCHEME_CURRENT
powercfg /qh SCHEME_CURRENT SUB_PCIEXPRESS ASPM
```

最後一行要顯示 AC、DC 的「目前的電源設定索引」都是 `0x00000000`。原機用一般權限就能執行，被拒絕再請使用者開系統管理員 PowerShell。這個值跟著電源計畫走：之後不要切換電源計畫，Windows 大更新後要再查一次。

再關閉睡眠與休眠，包括隱藏的「無人看管系統睡眠逾時」（`UNATTENDSLEEP`）：電腦被自動喚醒後沒人操作時，Windows 預設 2 分鐘就睡回去，只把睡眠設成「永不」擋不住。`powercfg -h off` 刪掉休眠檔，也一併關閉「快速啟動」，異常斷電後重開是完整開機，不會卡在半休眠狀態。這一行要系統管理員 PowerShell，沒有權限就請使用者開：

```powershell
powercfg -change -standby-timeout-ac 0
powercfg -change -hibernate-timeout-ac 0
powercfg -h off
powercfg -setacvalueindex SCHEME_CURRENT SUB_SLEEP 7bc4a2f9-d8fc-4469-b07b-33eb785aaca0 0
powercfg -setactive SCHEME_CURRENT
powercfg /qh SCHEME_CURRENT SUB_SLEEP STANDBYIDLE
powercfg /qh SCHEME_CURRENT SUB_SLEEP HIBERNATEIDLE
powercfg /qh SCHEME_CURRENT SUB_SLEEP 7bc4a2f9-d8fc-4469-b07b-33eb785aaca0
powercfg /a
```

三個 `/qh` 的「目前的 AC 電源設定索引」都要是 `0x00000000`（0 代表永不）；`powercfg /a` 要把「休眠」列在「此系統缺乏」之下，原因是尚未啟用休眠。只設插電（AC），因為原機沒有電池；新電腦有電池時，把 DC 的值照實回報給使用者。螢幕照常關閉沒關係，不影響程式。原機 2026-12-17 查過，這四項都已符合。

### 2. 關閉 Windows 自動更新

生產中不能被更新或自動重新開機打斷，也不能讓更新換掉驗證過的網卡驅動。分兩部分，都要在系統管理員 PowerShell 執行，沒有權限就請使用者開。先寫入更新原則：

```powershell
$wu = 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate'
if (-not (Test-Path "$wu\AU")) { New-Item -Path "$wu\AU" -Force | Out-Null }
Set-ItemProperty -Path "$wu\AU" -Name NoAutoUpdate -Type DWord -Value 1
Set-ItemProperty -Path "$wu\AU" -Name NoAutoRebootWithLoggedOnUsers -Type DWord -Value 1
Set-ItemProperty -Path $wu -Name ExcludeWUDriversInQualityUpdate -Type DWord -Value 1
Set-ItemProperty -Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\DriverSearching' -Name SearchOrderConfig -Type DWord -Value 0
```

四個值依序是：不自動下載安裝更新、有人登入時不自動重新開機、品質更新不附帶驅動程式、裝置不從 Windows Update 抓驅動程式。Home 版沒有群組原則，這是同一組原則的登錄檔寫法。原機是 Home 版，寫入並重新開機後，Windows Update 仍回報「自動下載並安裝」，這組原則可能沒被採用，所以一定要做下一部分。

再把每個存著的 Wi-Fi 設定檔設成計量付費連線，並關閉「透過計量付費連線下載更新」。Windows 在計量付費連線上不會自動下載大多數更新，這是 Home 版也有的功能，設定後立即生效：

```powershell
netsh wlan show profiles
netsh wlan set profileparameter name="<設定檔名稱>" cost=Fixed
$u = 'HKLM:\SOFTWARE\Microsoft\WindowsUpdate\UX\Settings'
if (-not (Test-Path $u)) { New-Item -Path $u -Force | Out-Null }
Set-ItemProperty -Path $u -Name AllowAutoWindowsUpdateDownloadOverMeteredNetwork -Type DWord -Value 0
```

第二行對第一行列出的每個設定檔各做一次，再用 `netsh wlan show profile name="<設定檔名稱>"` 確認 Cost 是 `Fixed`。設定頁上，該 Wi-Fi「內容」裡的「計量付費連線」要是開啟，「Windows Update → 進階選項」的「透過計量付費連線下載更新」要是關閉。以後新連的 Wi-Fi 由下一段的預設值處理。有線網口如果也能上網（`Get-NetIPConfiguration` 有預設閘道），請使用者在「設定 → 網路和網際網路 → 乙太網路」打開「計量付費連線」；只接 PLC、沒有閘道的不用。少數重大更新仍可能下載。

再把 Wi-Fi 的預設費用改成計量付費，以後新連的 Wi-Fi 也會自動是計量付費，不用重新開機。這個值在登錄機碼 `DefaultMediaCost`，屬於系統（TrustedInstaller），系統管理員也只能讀，所以腳本先暫時取得擁有權，改完再把擁有者和權限原樣還原：

```powershell
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @"
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
public static class TokenPriv {
    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    struct TP { public int Count; public long Luid; public int Attr; }
    [DllImport("advapi32.dll", SetLastError = true)]
    static extern bool OpenProcessToken(IntPtr h, uint access, out IntPtr token);
    [DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    static extern bool LookupPrivilegeValue(string system, string name, out long luid);
    [DllImport("advapi32.dll", SetLastError = true)]
    static extern bool AdjustTokenPrivileges(IntPtr token, bool disableAll, ref TP state, int len, IntPtr prev, IntPtr retLen);
    [DllImport("kernel32.dll")]
    static extern IntPtr GetCurrentProcess();
    public static void Enable(string name) {
        IntPtr token;
        if (!OpenProcessToken(GetCurrentProcess(), 0x28, out token)) throw new Win32Exception();
        long luid;
        if (!LookupPrivilegeValue(null, name, out luid)) throw new Win32Exception();
        TP tp = new TP { Count = 1, Luid = luid, Attr = 2 };
        if (!AdjustTokenPrivileges(token, false, ref tp, 0, IntPtr.Zero, IntPtr.Zero)) throw new Win32Exception();
        int err = Marshal.GetLastWin32Error();
        if (err != 0) throw new Win32Exception(err);
    }
}
"@
[TokenPriv]::Enable('SeTakeOwnershipPrivilege')
[TokenPriv]::Enable('SeRestorePrivilege')
$sub = 'SOFTWARE\Microsoft\Windows NT\CurrentVersion\NetworkList\DefaultMediaCost'
$hklm = [Microsoft.Win32.Registry]::LocalMachine
$tree = [Microsoft.Win32.RegistryKeyPermissionCheck]::ReadWriteSubTree
$R = [System.Security.AccessControl.RegistryRights]
$sec = [System.Security.AccessControl.AccessControlSections]'Owner, Group, Access'
$admins = New-Object System.Security.Principal.SecurityIdentifier('S-1-5-32-544')
$k = $hklm.OpenSubKey($sub, $tree, $R::ReadPermissions)
$original = $k.GetAccessControl($sec).GetSecurityDescriptorSddlForm($sec); $k.Close()
$k = $hklm.OpenSubKey($sub, $tree, $R::TakeOwnership)
$sd = New-Object System.Security.AccessControl.RegistrySecurity; $sd.SetOwner($admins); $k.SetAccessControl($sd); $k.Close()
$k = $hklm.OpenSubKey($sub, $tree, [System.Security.AccessControl.RegistryRights]'ReadPermissions, ChangePermissions')
$sd = $k.GetAccessControl($sec)
$sd.AddAccessRule((New-Object System.Security.AccessControl.RegistryAccessRule($admins, 'FullControl', 'Allow')))
$k.SetAccessControl($sd); $k.Close()
$k = $hklm.OpenSubKey($sub, $true); $k.SetValue('WiFi', 2, [Microsoft.Win32.RegistryValueKind]::DWord); $k.Close()
$k = $hklm.OpenSubKey($sub, $tree, [System.Security.AccessControl.RegistryRights]'ReadPermissions, ChangePermissions, TakeOwnership')
$sd = New-Object System.Security.AccessControl.RegistrySecurity; $sd.SetSecurityDescriptorSddlForm($original, $sec); $k.SetAccessControl($sd); $k.Close()
$k = $hklm.OpenSubKey($sub, $tree, $R::ReadPermissions)
$restored = $k.GetAccessControl($sec).GetSecurityDescriptorSddlForm($sec); $k.Close()
"WiFi=$((Get-ItemProperty "HKLM:\$sub").WiFi) restoredACL=$($restored -eq $original)"
```

最後一行要是 `WiFi=2 restoredACL=True`；中途出錯就停下來，把錯誤回報給使用者。之後新連的 Wi-Fi，`netsh wlan show profile` 會顯示成本來源「預設值」、成本「固定」。原機 2026-12-17 用沒連線的設定檔改成 `cost=Default` 驗證過，測完再設回 `cost=Fixed`。還原時把 WiFi 改回 1，同樣要先取得擁有權。

原則要重新開機才生效；這台若已有更新在等重新開機，先問使用者什麼時候可以重開。大更新後要再查這些設定。「設定 → Windows Update」仍可手動檢查更新，安全性更新改由使用者在停線時安排。還原時刪掉前三個原則值，`SearchOrderConfig` 改回 1，Wi-Fi 設定檔改成 `cost=Unrestricted`。

### 3. 網路

有線網口接 PLC 網段，IPv4 手動設成使用者給的 IP、遮罩 24（255.255.255.0）。改 IP 需要系統管理員權限，沒有權限就請使用者在「網路連線」裡手動設定。Wi-Fi 不可也在 172.16.12.x。網卡進階設定不用改。確認：

```powershell
Find-NetRoute -RemoteIPAddress 172.16.12.1 | Select-Object -First 1 | Format-List InterfaceAlias, IPAddress
Test-Connection 172.16.12.1 -Count 20 | Measure-Object ResponseTime -Minimum -Average -Maximum
```

路由要走有線網卡，20 次都要有回應。PLC 位址不是 172.16.12.1 時，兩行都換成實際位址。

### 4. 安裝 Git 與 Python 3.12

原機用 python.org 的 Python 3.12.10，安裝時勾選加入 PATH。可用 `winget install Git.Git` 與 `winget install Python.Python.3.12`，裝完開新的 PowerShell，`python --version` 要是 3.12.x。

### 5. 取得程式並安裝套件

```powershell
git clone https://github.com/timmy-chiu/vision_guided_screwdriving.git
cd vision_guided_screwdriving
python -m pip install asyncua==2.2.0 numpy==2.5.5 opencv-python-headless==5.1.0.95 pypylon==26.10 cryptography==51.0.1
python -m unittest discover -s tests -t .
```

版本號與原機相同；`requirements.txt` 只限範圍，會裝到較新的版本。單元測試要全部 OK（2026-12-25 是 158 個）；範例影像 image/*.bmp 沒放在 GitHub，所以會有 1 個 skipped，屬正常。GitHub 專案是公開的，clone 不需要登入。套件裝在系統 Python 即可；要用虛擬環境的話，一定要建在專案裡、名稱 `.venv`，`start_vision.bat` 會自動用它。`pypylon` 已內含 pylon 執行檔，不必另裝 pylon。

### 6. PLC 設定與連線

PLC 位址在 `configs/opcua_nodes.json` 的 `connection.endpoint`，不是 172.16.12.1 時改這裡；帳號密碼也在同一個檔案。這是本機修改，之後 `git pull` 若因此衝突，保留本機的 endpoint。不要把 `timeout_seconds` 改回 1 秒，也不要另外加 OPC UA 訂閱：延遲的原因是第 1 步的網卡省電，不是缺訂閱。確認連線（只讀，不會觸發拍照）：

```powershell
python opcua_io.py --read-all
```

### 7. 相機與標定

先關掉 pylon Viewer，否則程式開不到相機。

```powershell
python vision_runner.py --list-cameras
python vision_runner.py --snap
```

第一行要列出相機的型號、序號、IP；第二行拍一張並找孔，原圖和標註圖存在 `results_snap/`，請使用者看標註圖確認孔位正確。相機型號、鏡頭、工作距離與原機不同時，要請使用者重新標定 `configs/config.json` 的 `calibration`；手臂、相機或起子的安裝，或拍照時的工具角度與原機不同時，`robot.tool_offset_mm` 也要重新校正。並確認 `detector.min_radius_fraction`／`max_radius_fraction` 仍涵蓋孔徑（細節見 README）。曝光和白平衡由 `configs/config.json` 的 `camera` 決定（acA2500-14gc 的值），同型號相機不必另外設定；型號或燈光不同時，要請使用者重調並填回（步驟見 README 的 `camera`）。相機還沒接就跳過這步，在回報裡寫明。

### 8. 驗收

先照「開始前先問使用者」第 3 點確認時段，再確認本機沒有其他視覺程式在跑：`Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Format-Table ProcessId, CommandLine`。然後跑 `python -u flow_test_runner.py` 超過 11 分鐘，`logs/vision.log` 會印出 `OPC UA latency:`，要是 `slow(>=500 ms) 0`，平均約 2 ms。結束時按 Ctrl+C，程式會把 `CCD_Equipment_status` 寫成 0；直接結束行程則不會。

### 9. 開機自動執行

執行 `cmd /c "scripts\install_autostart.bat < nul"`（批次檔最後有 `pause`，`< nul` 讓它不會停住）。它不需系統管理員權限，會在目前使用者的「啟動」資料夾建立捷徑，並關閉插電時的睡眠與休眠，下次登入生效。`start_vision.bat` 目前是正式流程 `ENTRY=vision_runner.py`，登入後就會依 PLC 觸發拍照，並把手臂要移動的差值送給 PLC。這台的相機和標定還沒確認前，先把它改成流程測試 `ENTRY=flow_test_runner.py` 再安裝；確認後，經使用者同意再改回來。

## 回報給使用者

做完後回報下面各項，沒做的步驟寫出原因：

1. 這台的硬體型號、連 PLC 的網卡型號與 IP、`git log --oneline -1` 的版本。
2. 第 1 步 ASPM 那段最後一行的 AC、DC 索引值，睡眠那段三個 `/qh` 的 AC 索引值，以及 `powercfg /a` 是否顯示尚未啟用休眠。
3. 第 2 步四個原則值是否寫入、每個 Wi-Fi 設定檔的 Cost、DefaultMediaCost 的 WiFi 值、是否已重新開機。
4. 第 3 步 ping 的最小、平均、最大值（ms）與回應數。
5. `python --version`、五個套件的版本、單元測試結果。
6. 第 6 步 `--read-all` 是否成功。
7. 第 7 步列出的相機與 `--snap` 結果，或尚未接相機。
8. 第 8 步的 `OPC UA latency:` 整行，以及有沒有 `slow read/write` 或斷線紀錄。
9. 開機自動執行是否已安裝，`ENTRY` 目前是哪一個。

## 原機的參考環境

2026-12-17 在原機查得的值，新電腦不必完全相同，但差異大的項目要在回報裡寫出來。

| 項目 | 原機 |
|---|---|
| 程式版本 | `d7ecfde`（main） |
| 硬體 | ASUS NUC15CRHU5，Intel Core Ultra 5 225H |
| OS | Windows 11 Home 26H2（10.0.26300） |
| 連 PLC 的網卡 | 內建 Intel Ethernet Controller I226-V，驅動 2.1.5.7，1 Gbps，沒有預設閘道 |
| IP | 172.16.12.12/24，手動設定 |
| 其他網卡 | Wi-Fi（Intel BE201）在 192.168.0.x，是唯一能上網的連線 |
| 電源 | 平衡計畫，PCIe ASPM 的 AC、DC 都是 0（關閉）；插電時睡眠、休眠、無人看管睡眠逾時都是 0（永不），休眠沒有啟用；沒有電池 |
| Windows Update | 2026-12-17 寫入第 2 步的四個原則值並重新開機，Windows Update 仍回報自動下載並安裝；兩個 Wi-Fi 設定檔已設成計量付費（Cost: Fixed），Wi-Fi 預設費用也改成計量付費（DefaultMediaCost WiFi=2），不透過計量付費連線下載更新 |
| Python | 3.12.10（python.org 安裝版），沒有用虛擬環境 |
| 套件 | asyncua 2.2.0、anyio 4.16.0、numpy 2.5.5、opencv-python-headless 5.1.0.95、pypylon 26.10、cryptography 51.0.1 |
| PLC | `opc.tcp://172.16.12.1:4840`，timeout 4.0 s，輪詢 50 ms |
| 相機 | 目前沒有接 |

## 出問題時先查

| 現象 | 先查 |
|---|---|
| 日誌每分鐘好幾筆 `slow read/write`（≥500 ms） | 重跑第 1 步 ASPM 那段的最後一行，確認仍是 `0x00000000`。仍然慢就改用 USB 網卡連 PLC（ASIX USB to Gigabit Ethernet 已驗證 0 次慢），並回報使用者。 |
| 連不上 PLC | 第 3 步的路由與 ping、`connection.endpoint` 的位址、同網段有沒有 IP 重複。 |
| 找不到相機或相機被占用 | pylon Viewer 是否還開著、相機電源與網路線，用 `--list-cameras` 重查。 |
| 程式一啟動就結束 | 看 `logs/vision.log` 最後幾行：常見是設定檔拼錯鍵或 `calibration` 沒填，`start_vision.bat` 會每 10 秒重試。 |

這些都排除後仍有問題，不要自行改 PLC 點位、timeout 或加訂閱，把日誌片段回報給使用者。
