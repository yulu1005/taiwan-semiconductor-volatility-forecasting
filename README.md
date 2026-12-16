# 第五組：台灣半導體相關股票的波動率預測與動態資產配置

**目前版本：V7**（依小組《研究計畫書 V7》執行；2026-11-24 mlqt_group5 ）。

> 期末報告只用 V7 的流程（`run_v7.sh`／`run_v7.ps1`）。`src/` 裡其他早期版本（v1–v4）的程式與 `_backup_before_v7_2026-11-23/` 只保留作為紀錄，不屬於期末流程。

本專案依研究計畫書 V7，以台灣半導體相關股票為研究對象。Model 1 預測個股未來五個交易日的年化波動率。Model 2 結合個股波動率、股票間相關性與波動率目標，計算股票權重與現金比例，再比較 A–D 四組策略的扣成本回測結果。

2022–2024 年用於逐年擴張式驗證與選模。2025–2026 年資料曾被早期版本使用，V7 將這段結果列為事後評估。V7 唯一乾淨的樣本外檢驗，是事前登記、只跑一次的新 holdout（2026-11-04 至 2026-12-02，見第一節）。

> **要重建資料與總表**：安裝與執行步驟在第六～八節；在專案根目錄執行 `bash run_v7.sh`（Windows 雙擊 `run_v7.bat`）即可重建全部資料、研究總表與報告第 7 節的總表（由 `src/22_report_headline_table.py` 產生，見第一節）。

---

## 零、只想看結果

不用執行任何程式，直接打開這些檔案：

| 想看什麼 | 打開哪個檔案 | 怎麼開 |
|---|---|---|
| **期末報告第 7 節的總表**（驗證期｜新 holdout｜基準） | `outputs/v7/tables/final_report/report_headline_table_en.md`（中文版 `report_headline_table_zh.md`） | 文字編輯器或 GitHub 網頁 |
| 新 holdout 的結果與判定 | `holdout_v7/results/summary.md` | 文字編輯器或 GitHub 網頁 |
| 報告用的英文圖（圖 6、12–16） | `outputs/v7/figures/en/` | 預覽程式（Mac）或相片（Windows） |
| **四頁式研究儀表板**（資產配置總覽、波動率預測、策略配置與績效、研究驗證與診斷） | `outputs/v7/dashboard/research_dashboard_preview.html` | 在 Finder（Mac）或檔案總管（Windows）雙擊，用瀏覽器開啟 |
| 單頁儀表板（原版歷史報表） | `outputs/v7/dashboard/dashboard.html` | 同上 |
| 回測總表 | `outputs/v7/tables/model2/backtest_A_to_D.csv` | Excel 或 Numbers |
| 每週每檔的預測波動率 | `outputs/v7/tables/volatility_predictions_weekly.csv` | Excel 或 Numbers |
| 結果圖 | `outputs/v7/figures/v7_fig1 ～ fig11.png` | 預覽程式（Mac）或相片（Windows） |

> 儀表板需要 JavaScript：請用 Chrome、Safari 或 Edge 開啟。Finder 的「快速查看」（空白鍵預覽）和 GitHub 網頁只會顯示空白或原始碼。

---

## 一、期末報告：holdout 的定位與總表

教授要求把 holdout 分成三部分說明。請依下表描述，不要混用名稱：

| 部分 | 期間 | 模型 | 性質 |
|---|---|---|---|
| **第 1 部分：原本的 holdout** | 2025-01-01～2026-11-01 | v1（期中報告的 LGBM＋含黃金配置） | 規格凍結後於 2026-11-12 只跑一次（`outputs/HOLDOUT_USED.txt`、`outputs/tables/*holdout*`）。**只解釋，不重跑** |
| **第 2 部分：新的 holdout** | 2026-11-04～2026-12-02 | V7（12/4 凍結的模型與規則） | V7 設計時沒看過的資料。事前登記在 `holdout_v7/preregistration.md`，2026-12-10 用 `src/20_v7_holdout.py` 只跑一次 |
| **第 3 部分：原本＋新的 holdout** | 2025-01-01～2026-12-02 | V7 | 同一次執行的連續回測；2025-01～2026-10 這段 V7 設計時已看過，所以只能當事後評估 |

**V7 holdout 只能跑一次。** `src/20_v7_holdout.py` 跑完會寫出 `holdout_v7/HOLDOUT_V7_USED.txt`，之後再執行會直接拒絕；它也不在 `run_v7.sh`／`run_v7.ps1` 裡。`--dry-run` 只用 2026-10-30 以前的資料，檢查凍結模型和 07 的預測完全一致。結果在 `holdout_v7/results/`：

| 檔案 | 內容 |
|---|---|
| `summary.md` | 三部分的總結與判定（B − A 的 Newey–West 區間包含 0 → 結論「無法判定」） |
| `portfolio_metrics.csv` | 第 2、3 部分 A、B、15 檔等權重、0050 的 Sharpe（含 95% 區間）、報酬、波動、回撤、曝險、換手率、成本前 Sharpe |
| `b_minus_a.csv` | 主要檢定：B − A 每日報酬差的 Newey–West 區間（扣成本與成本前） |
| `model1_accuracy.csv` | Lasso 與 HV20 的 QLIKE、IC（第 2 部分只有 11/06、11/13、11/20 三週的標籤完整） |
| `nav_2025_to_end.csv` | 2025-01 到 2026-12-02 的每日淨值 |

**報告第 7 節的總表**（驗證期｜新 holdout｜基準）由 `src/22_report_headline_table.py` 產生，已包含在 `run_v7.sh`／`run_v7.ps1` 裡。它只讀取 18 的驗證期結果與上表 `holdout_v7/results/` 的檔案，不重跑 holdout；新 holdout 的最大回撤由 `nav_2025_to_end.csv` 以完整精度重算，避免四捨五入兩次。輸出是 `outputs/v7/tables/final_report/report_headline_table_en.md`（英文報告用）、`report_headline_table_zh.md`（中文版）與 `report_headline_table.csv`（數值）。要單獨重建時，在專案根目錄執行（Windows 改用 `.venv-win` 的 Python，寫法同第八節方法 B）：

```bash
.venv/bin/python src/22_report_headline_table.py
```

`src/18_final_report_stats.py` 只讀取既有結果，不改任何凍結檔案、不寫研究帳本、不重跑 holdout。產出在 `outputs/v7/tables/final_report/`：

| 檔案 | 內容 |
|---|---|
| `headline_table.md`／`.csv` | 指南第 3 節的總表：訊號（IC 與 Newey–West 95% 區間）、組合（Sharpe 與 95% 區間、最大回撤、換手率）、成本（成本前／扣成本 Sharpe、損益兩平成本）、風險疊加、Deflated Sharpe；分成驗證期、holdout（v1）、事後評估（V7）三段，各段附基準（報告第 7 節的總表由上方的 22 產生） |
| `ic_newey_west.csv`、`weekly_ic.csv` | 主模型與 HV20、EWMA、GARCH、HAR 的每週 IC 與信賴區間 |
| `portfolio_metrics.csv`、`nav_curves_with_benchmarks.csv` | A、B、15 檔等權重、0050 的風險調整指標與淨值；與 07 的 Sharpe 不一致時程式會停止 |
| `cost_sweep.csv`、`break_even.csv` | 成本 0～6 倍的 Sharpe 與損益兩平來回成本 |
| `risk_overlay.csv` | 有／沒有波動目標（股票全額投入）的比較 |
| `deflated_sharpe_ledger.csv` | 用 `run_log.csv` 實際試驗次數（全部設定、策略試驗、原本 6 次三種口徑）重算 |
| `feature_attribution_lasso.csv` | 部署模型（12/4 凍結的 Lasso）的標準化係數 |

圖：`v7_fig12` 扣成本淨值（標出 holdout 期間）、`v7_fig13` 滾動 IC 與滾動 Sharpe、`v7_fig14` 成本前與扣成本 Sharpe 及損益兩平成本、`v7_fig15` 部署模型的特徵貢獻。報告裡用的是 `src/21_report_figures_en.py` 畫的英文版（`outputs/v7/figures/en/`），圖 12 另外標出新 holdout 的起點，並多一張圖 16（新 holdout 那個月的淨值）。

> 重跑提醒：`05_model1_v7.py` 裡的 LightGBM 候選模型每次重跑的 QLIKE、IC 會差到 0.015 左右（多執行緒造成），但它們沒被選上，部署的 Lasso 與報告裡的所有數字都不受影響。2026-12-10 用 12/09 的資料完整重跑，報告數字全部相同。

> `setup.yaml` 的 `setup_version` 仍寫 `v3`，實際版本是 V7（見 `features.active` 與研究帳本）。`setup.yaml` 的雜湊值記錄在 2026-12-04 的凍結檔（第二節）裡，改了會和凍結紀錄對不上，所以刻意不改，在報告中說明。

---

## 二、模型與規則的凍結

**凍結時間：2026-12-04 13:40（台北時間）。** 用 `src/17_paper_v7.py freeze` 產生 `paper_v7/freeze.json`（副本在 `outputs/v7/paper/freeze.json`），內容是 Lasso 係數（訓練到 2024-12-31）、前處理參數、Model 2 規則，以及 `setup.yaml` 與 16 支流程程式的 SHA-256 雜湊值。它取代 11/24 的凍結（`freeze_2026-11-24_superseded.json`）：11/24 之後移除了黃金、修正了 Windows 編碼，程式碼的雜湊值已對不上，凍結當時的 `model2_execution.py` 也找不回來。兩次凍結的模型係數只差 10⁻⁸ 以內，規則完全相同（20 日窗口、目標波動 20.94%、α = 0、Lasso α_frac 0.1）。新 holdout（第一節）用的就是這份凍結的模型與規則。

---

## 三、特徵篩選與 Model 2 試驗紀錄

- `src/16_feature_selection_v7.py` 只使用 2016 年 11 月至 2020 年底的每週資料，要求標籤也在 2020 年底前結束。它將原本 17 項與組員 30 項合併，依既有的 Spearman > 0.999 規則去重，對個股 IC 的 HAC p 值做 BH 校正，再檢查 2017–2020 每年的 IC 方向，以控制 HV20 後的偏 IC 分層，並剔除高度相關項目。第一層包含 HV20 錨點和通過增量檢定者，第二層依增量 t 值的絕對值補選 8 項。市場層級特徵採每週時間序列 HAC 迴歸。兩種 GARCH 口徑的逐項明細、去重對照、入選名單與摘要位於 `outputs/v7/tables/feature_selection/`。
- `src/07_model2_v7.py` 將驗證期 2 個窗口、4 個 α 的設定與分數寫入當次 `run_log.csv` 和 `outputs/v7/tables/model2/model2_trials.csv`。Deflated Sharpe 依該次六筆試驗計算；期末報告改用研究帳本的實際試驗次數重算（`src/18_final_report_stats.py`，見第一節）。策略 B 共用凍結的目標波動率和成本假設，在 2025–2026 比較 20／60 日收縮窗口，結果為 `window_posthoc.csv`。該期間僅作事後評估。
- 選模規則「三年平均 QLIKE 差距 1% 內選較簡單者」原本沒有定義不同模型家族之間誰較簡單。v3 第一次執行時 Lasso 與 ElasticNet 同分，於是補寫為「先比超參數個數，再比懲罰強度」，這個補充只用到驗證期資訊；V7 沿用同一規則（`src/05_model1_v7.py` 的 `pick`），Lasso 因此入選。
- 研究帳本 `run_log.csv` 在 2026-11-17 修正過一次欄位錯位（早期寫入時欄位沒有對齊）；修正前的原檔是 `run_log_before_fix.csv`，修正程式是 `src/tools_fix_run_log.py`。

---

## 四、結果放在哪裡

```
outputs/v7/
├── dashboard/research_dashboard_preview.html   四頁式研究儀表板（雙擊開啟）
├── dashboard/dashboard.html          單頁儀表板
├── figures/                          結果圖 v7_fig1 ～ fig15（12～15 是期末報告指南要求的圖）
├── figures/en/                       期末報告用的英文圖（圖 6、12–16）
└── tables/
    ├── model1_*.csv                  Model 1：選模、各年 QLIKE、事後評估、預測區間
    ├── selected_configs.csv          選出的主模型
    ├── volatility_predictions_weekly.csv  每週每檔的預測波動率
    ├── feature_selection/            18 項特徵的篩選明細與摘要
    ├── model2/                       Model 2：窗口比較、目標波動率、α、回測、淨值、每週配置、交易、敏感度、DSR、試驗紀錄（model2_trials.csv）、事後窗口比較（window_posthoc.csv）
    ├── pit/                          PIT 驗證
    ├── correlation/                  相關性檢查
    ├── final_report/                 研究總表 headline_table.md／.csv、報告第 7 節總表 report_headline_table_*.md 與各項統計（見第一節）
    └── fixed_split/                  固定切分比對
```

V7 沒有寫明、本版自行決定的處理（例如缺資料、停牌、利率），列在 `src/07_model2_v7.py` 開頭。

---

## 五、其他資料夾

| 資料夾或檔案 | 內容 |
|---|---|
| `setup.yaml` | 所有設定：股票、期間、特徵清單（`features.active: v7`）、成本 |
| `data/raw/` | FinMind 原始資料；`manifest.json` 記錄下載日期 |
| `data/processed/` | 處理後的資料與特徵 |
| `研究計畫書_V7.pdf` | 小組 V7 說明書 |
| `reproduce_v7.py` | 在獨立資料夾乾淨重跑（第八節方法 C） |
| `src/17_paper_v7.py` | 用 `freeze` 指令產生 2026-12-04 的模型與規則凍結檔（見第二節） |
| `src/research_equal_weight.py` | 研究儀表板的「固定 15 檔等權重」比較基準 |
| `reproductions/` | 重跑的工作資料夾（不上傳 GitHub） |
| `paper_v7/freeze.json` | 2026-12-04 凍結的模型係數、前處理參數、Model 2 規則與程式雜湊（見第二節） |
| `run_log.csv` | 研究帳本：每次執行的 git 版本、資料快照、特徵組、評估區間與指標；Deflated Sharpe 的試驗次數由它計算 |
| `outputs/HOLDOUT_USED.txt`、`outputs/tables/*holdout*.csv` | 期中版本（v1）在 2026-11-12 唯一一次 holdout 的紀錄與結果，只供期末報告總表讀取（見第一節）；產生它們的 v1 程式不在本資料夾 |
| `holdout_v7/` | V7 的 holdout：`preregistration.md`（事前登記，2026-12-10 已推上 GitHub）、`results/`（第 2、3 部分的結果）、`HOLDOUT_V7_USED.txt`（已跑過的紀錄，見第一節） |
| `src/20_v7_holdout.py` | V7 holdout 程式，**只能跑一次**，不在 `run_v7.sh` 裡（見第一節） |
| `run_v7.sh` | Mac／Linux 一鍵執行 |
| `run_v7.ps1`、`run_v7.bat` | Windows 一鍵執行（`.bat` 可直接雙擊） |
| `.venv`／`.venv-win` | Mac／Windows 各自的虛擬環境，不要互相複製使用 |

---

## 六、取得專案與在哪裡執行

**取得專案**：把整個 `mlqt_group5` 資料夾複製到自己的電腦，例如壓縮成 zip 傳給組員。
要包含 `data/raw/`（原始資料），對方才不必重新下載。`.venv` 是 Mac 專用的，Windows 用不到，可以不附。

所有指令都在「指令視窗」裡、**專案資料夾（專案根目錄）**中執行。不要先切到 `src` 再執行，程式會找不到 `setup.yaml`。

### Mac

1. 打開「終端機」：按 `⌘ + 空白鍵`，輸入「終端機」或「Terminal」，按 Enter。
2. 進入專案資料夾（每次打開終端機都要做一次）：

```bash
cd ~/Desktop/mlqt_group5      # 進入桌面上的專案資料夾（放在別處就改成那個位置）
pwd                           # 確認位置：應顯示 /Users/<你的帳號>/Desktop/mlqt_group5
ls                            # 應看得到 README.md、run_v7.sh、src、data、outputs
```

### Windows

1. 打開「PowerShell」：按 `Windows 鍵`，輸入「PowerShell」，按 Enter。
   （也可以在檔案總管打開 `mlqt_group5` 資料夾，在網址列輸入 `powershell` 後按 Enter，會直接開在這個資料夾。）
2. 進入專案資料夾：

```powershell
cd $HOME\Desktop\mlqt_group5  # 進入桌面上的專案資料夾（放在別處就改成那個位置）
pwd                           # 確認位置：應顯示 C:\Users\<你的帳號>\Desktop\mlqt_group5
dir                           # 應看得到 README.md、run_v7.ps1、run_v7.bat、src、data、outputs
```

> 如果桌面有同步到 OneDrive，路徑可能是 `$HOME\OneDrive\桌面\mlqt_group5`。

---

## 七、第一次使用：安裝 Python 與套件（只要做一次）

需要 **Python 3.12 或 3.13**（兩個版本都測試過）。

### Mac

專案裡已經有虛擬環境 `.venv`，但還缺 `arch` 和 `PyPortfolioOpt` 兩個套件：

```bash
.venv/bin/python --version                              # 確認：應顯示 Python 3.13.x
.venv/bin/python -m pip install -r requirements.txt     # 安裝／補齊所有套件（約 1–3 分鐘）
```

**為什麼不用 `pip install` 或 `source .venv/bin/activate`？**
這個 `.venv` 原本建在「下載」資料夾，後來搬到桌面，裡面的 `pip` 和 `activate` 還記著舊路徑：

- 直接打 `pip install` 會出現 `bad interpreter`。
- `source .venv/bin/activate` 會把舊的「下載」路徑加進搜尋路徑，之後打 `python` 會找不到（`command not found`），或用到沒有安裝套件的系統 Python（`ModuleNotFoundError`）。

所以 Mac 一律寫 `.venv/bin/python`，就不會受舊路徑影響。

想重建乾淨的虛擬環境（選用）：

```bash
python3 -m venv --clear .venv                           # 清空並在目前位置重建 .venv
.venv/bin/python -m pip install -r requirements.txt     # 重新安裝套件
```

### Windows

1. **安裝 Python**：到 <https://www.python.org/downloads/> 下載 Python 3.13 的 Windows installer。
   安裝畫面第一頁**一定要勾選「Add python.exe to PATH」**，再按 Install Now。
2. **確認安裝成功**（關掉再重開 PowerShell）：

```powershell
py -3.13 --version            # 應顯示 Python 3.13.x（py 是 Python 官方安裝程式附的啟動器）
```

3. **建立 Windows 專用的虛擬環境並安裝套件**。名稱用 `.venv-win`，避免和 Mac 的 `.venv` 混在一起：

```powershell
py -3.13 -m venv .venv-win                                   # 在專案資料夾建立虛擬環境
.venv-win\Scripts\python -m pip install --upgrade pip        # 更新 pip
.venv-win\Scripts\python -m pip install -r requirements.txt  # 安裝所有套件（約 2–5 分鐘）
```

4. **設定 UTF-8**（每次開新的 PowerShell 都要；用 `run_v7.ps1`／`run_v7.bat` 執行時會自動設定）：

```powershell
$env:PYTHONUTF8 = "1"         # 讓 Python 用 UTF-8 讀寫中文，避免 UnicodeEncodeError
```

---

## 八、執行程式

### 方法 A：一次全部執行（建議）

**Mac**

```bash
bash run_v7.sh              # 全部執行，約 10–15 分鐘
bash run_v7.sh --skip-pit   # 跳過最慢的 PIT 驗證，約 5 分鐘
bash run_v7.sh --download   # 先重新下載原始資料再全部執行（需要網路）
```

**Windows**（擇一）

```powershell
.\run_v7.bat                # 最簡單：也可以在檔案總管直接雙擊 run_v7.bat
.\run_v7.bat -SkipPit       # 跳過最慢的 PIT 驗證
powershell -ExecutionPolicy Bypass -File .\run_v7.ps1            # 直接執行 PowerShell 版
powershell -ExecutionPolicy Bypass -File .\run_v7.ps1 -SkipPit   # 跳過 PIT
powershell -ExecutionPolicy Bypass -File .\run_v7.ps1 -Download  # 先重新下載原始資料（需要網路）
```

> `-ExecutionPolicy Bypass` 是因為 Windows 預設不讓 PowerShell 執行沒有簽章的腳本；這個寫法只對這一次執行有效，不會改到系統設定。
> 兩個腳本都會自動使用 `.venv-win`；沒有的話就用系統的 `python`。

共同說明：

- 畫面會依序顯示 `=== 時間 執行 程式名`。
- 最後出現「全部完成」就是成功。
- 任何一步出錯會立刻停下，最後幾行就是錯誤訊息。
- 原始資料已經放在 `data/raw/`，平常**不需要**重新下載。

### 方法 C：在獨立資料夾乾淨重跑（不覆蓋現有結果）

`reproduce_v7.py` 會把 `src/`、`setup.yaml` 和 `data/raw/` 複製到 `reproductions/<時間戳>/`，自己建虛擬環境、安裝套件，再依序執行全部步驟。現有的 `outputs/` 不會被改到，適合用來確認「別人拿到專案也能重現同樣結果」。

```bash
.venv/bin/python reproduce_v7.py --use-current-python   # Mac：沿用目前已裝好套件的 Python
python3 reproduce_v7.py                                  # Mac：讓它自己建新的虛擬環境（較慢）
```

```powershell
.venv-win\Scripts\python reproduce_v7.py --use-current-python   # Windows
py -3.13 reproduce_v7.py                                          # Windows：自己建新的虛擬環境
```

加上 `--prepare-only` 只複製輸入檔、不執行。完成後畫面會印出這次產生的儀表板與 PIT 結果位置；各步驟的日誌在該資料夾的 `*.log`。

### 方法 B：一支一支執行

想只重跑某一步時用這種方式。順序不能顛倒，因為後面的程式會用到前面的結果。

**Mac** 的寫法如下。**Windows** 把每行開頭的 `.venv/bin/python` 換成 `.venv-win\Scripts\python`、把 `src/` 換成 `src\`，例如 `.venv-win\Scripts\python src\02_build_dataset.py`（記得先設定 `$env:PYTHONUTF8 = "1"`）。

```bash
.venv/bin/python src/02_build_dataset.py        # 1. 清理資料、還原權值
.venv/bin/python src/03_features_labels.py      # 2. 標籤（未來 5 日開盤到開盤波動）與第一批特徵
.venv/bin/python src/03b_features_v2.py         # 3. 第二批特徵
.venv/bin/python src/features_30.py             # 4. 其餘特徵
.venv/bin/python src/universe.py                # 5. 每週可交易名單與決策日
.venv/bin/python src/03d_garch_oo.py            # 6. 第 18 項特徵：開盤到開盤 GARCH
.venv/bin/python src/16_feature_selection_v7.py # 6b. 重現 18 項特徵的篩選
.venv/bin/python src/05_model1_v7.py            # 7. Model 1：選模、預測區間
.venv/bin/python src/07_model2_v7.py            # 8. Model 2：選設定、A–D 回測
.venv/bin/python src/11_figures_v7.py           # 9. 結果圖
.venv/bin/python src/12_correlation_checks.py   # 10. 相關性檢查
.venv/bin/python src/13_fixed_split_check.py    # 11. 與小組固定切分版比對
.venv/bin/python src/18_final_report_stats.py   # 11b. 期末報告總表、信賴區間、成本敏感度、DSR、圖 12–15
.venv/bin/python src/21_report_figures_en.py    # 11c. 期末報告用的英文圖（圖 6、12–16）
.venv/bin/python src/22_report_headline_table.py # 11d. 期末報告第 7 節的總表（驗證期｜新 holdout｜基準）
.venv/bin/python src/10_pit_check.py            # 12. 特徵 PIT 驗證（最慢）
.venv/bin/python src/14_export_predictions.py   # 13. 每週預測波動率整理成 CSV
.venv/bin/python src/15_build_dashboard.py      # 14. 單頁儀表板
.venv/bin/python src/19_build_research_dashboard.py  # 15. 四頁式研究儀表板（需要先有第 14 步的 dashboard.html）
```

| 步驟 | 程式 | 做什麼 | 約需時間 | 主要輸出 |
|---|---|---|---|---|
| 0 | `01_download.py`、`01b_listing.py` | 從 FinMind 下載行情、除權息、減資、上市日（2015-06 起） | 數十分鐘 | `data/raw/` |
| 1 | `02_build_dataset.py` | 清理、自行還原權值 | 數秒 | `data/processed/panel.parquet` |
| 2–4 | `03_features_labels.py`、`03b_features_v2.py`、`features_30.py` | 標籤與 18 項特徵 | 約 20 秒 | `data/processed/samples.parquet`、`features_*.parquet` |
| 5 | `universe.py` | 可交易名單（250 日均額 ≥ 3.5 億、有效日 ≥ 200）與每週決策日 | 數秒 | `data/processed/universe_v3.parquet` |
| 6 | `03d_garch_oo.py`（報酬計算在 `garch_open_returns.py`） | 開盤到開盤 GARCH(1,1)，每 63 日重估 | 約 15 秒 | `data/processed/features_garch_oo.parquet` |
| 6b | `16_feature_selection_v7.py` | 只用 2016-11～2020 重現 18 項特徵的篩選（去重、BH 校正、IC 方向、增量檢定） | 約 1 分鐘 | `outputs/v7/tables/feature_selection/` |
| 7 | `05_model1_v7.py` | 117 個候選模型、三年 QLIKE 選模、2025–26 事後評估、90% 預測區間 | 約 2.5 分鐘 | `outputs/v7/tables/model1_*.csv` |
| 8 | `07_model2_v7.py`（數學在 `model2_v7.py`，成交在 `model2_execution.py`，利率在 `model2_historical_rate.py`） | 窗口 → 目標波動率 → α，A–D 回測、Deflated Sharpe、敏感度、試驗紀錄 | 約 1 分鐘 | `outputs/v7/tables/model2/` |
| 9 | `11_figures_v7.py` | 9 張結果圖 | 數秒 | `outputs/v7/figures/` |
| 10 | `12_correlation_checks.py` | 特徵相關、相關矩陣數值檢查、權重穩定性 | 約 20 秒 | `outputs/v7/tables/correlation/` |
| 11 | `13_fixed_split_check.py` | 用小組固定切分（訓練到 2021、驗證 2022–23、測試 2024–26）重跑比對 | 約 10 秒 | `outputs/v7/tables/fixed_split/` |
| 11b | `18_final_report_stats.py` | 期末報告指南要求的總表：IC 與 Sharpe 的 95% 信賴區間、成本前／扣成本 Sharpe 與損益兩平成本、有無風險疊加、15 檔等權重基準、用研究帳本試驗次數重算的 Deflated Sharpe，以及圖 12–15（見第一節） | 約 30 秒 | `outputs/v7/tables/final_report/`、`outputs/v7/figures/v7_fig12～15` |
| 11c | `21_report_figures_en.py` | 期末報告用的英文圖：圖 6、12–15，以及新 holdout 那個月的圖 16。只讀已存的結果（含 `holdout_v7/results/`），不重算任何數字 | 數秒 | `outputs/v7/figures/en/` |
| 11d | `22_report_headline_table.py` | 期末報告第 7 節的總表：驗證期的 B、A 與新 holdout 的 B、A、15 檔等權重、0050 並排。只讀已存的結果（`outputs/v7/tables/final_report/` 與 `holdout_v7/results/`），不重跑 holdout | 數秒 | `outputs/v7/tables/final_report/report_headline_table_en.md`／`_zh.md`／`.csv` |
| 12 | `10_pit_check.py` | 刪掉截止日之後的資料重跑，確認特徵沒有偷看未來 | 約 3–5 分鐘 | `outputs/v7/tables/pit/` |
| 13 | `14_export_predictions.py` | 每週每檔預測、90% 區間、HV20、GARCH、EWMA、實際值 | 數秒 | `outputs/v7/tables/volatility_predictions_weekly.csv` |
| 14 | `15_build_dashboard.py`（版面在 `dashboard_template.html`） | 單頁儀表板 | 數秒 | `outputs/v7/dashboard/dashboard.html` |
| 15 | `19_build_research_dashboard.py`（版面在 `research_dashboard_preview_template.html`，配置資料在 `research_allocation_data.py`） | 四頁式研究儀表板 | 約 30 秒 | `outputs/v7/dashboard/research_dashboard_preview.html` |

時間是在一般筆電上的估計，Windows 和 Mac 差不多。**只改了某一步時，要從那一步往後全部重跑。** 例如改了 Model 2 的程式，就從第 8 步跑到第 15 步（第 12 步 PIT 可省略）。

---

## 九、常見錯誤

### Mac 與共通

| 看到的訊息 | 原因 | 解決方式 |
|---|---|---|
| `bad interpreter: /Users/.../Downloads/...` | `.venv` 搬過位置，`pip` 記著舊路徑 | 改用 `.venv/bin/python -m pip ...`（見第七節） |
| `ModuleNotFoundError: No module named 'arch'`（或 `pypfopt`） | 套件沒裝，或用到系統 Python | 執行 `.venv/bin/python -m pip install -r requirements.txt`，並用 `.venv/bin/python` 執行 |
| `FileNotFoundError: ... setup.yaml` | 不在專案根目錄 | 先 `cd ~/Desktop/mlqt_group5` |
| `FileNotFoundError: ... panel.parquet`（或其他 parquet） | 前面的步驟還沒跑 | 依第八節順序從前面補跑，或直接 `bash run_v7.sh` |
| `CERTIFICATE_VERIFY_FAILED`（下載或安裝時） | Mac 的 Python 找不到 SSL 憑證 | `.venv/bin/python -m pip install --upgrade certifi`，再執行 `export SSL_CERT_FILE=$(.venv/bin/python -m certifi)`，然後重試 |
| `command not found: python` | Mac 預設只有 `python3` | 用 `.venv/bin/python`，或把 `python` 改成 `python3` |
| 圖上的中文變成方框 | 找不到中文字型 | 不影響數字；Mac 會自動使用「蘋方-繁」，Windows 會使用「微軟正黑體」 |

### Windows

| 看到的訊息 | 原因 | 解決方式 |
|---|---|---|
| 輸入 `python` 卻打開 Microsoft Store | Windows 內建的假捷徑 | 改用 `py -3.13`；或到「設定 → 應用程式 → 進階應用程式設定 → 應用程式執行別名」關掉 python.exe 的兩個開關 |
| `'py' 不是內部或外部命令` | Python 沒裝好，或安裝時沒勾「Add python.exe to PATH」 | 重新執行 Python 安裝程式，選 Modify 或重新安裝並勾選 |
| `因為這個系統上已停用指令碼執行` | PowerShell 預設不執行腳本 | 用 `powershell -ExecutionPolicy Bypass -File .\run_v7.ps1`，或雙擊 `run_v7.bat` |
| `UnicodeEncodeError` 或中文變亂碼 | Windows 預設不是 UTF-8 | 先執行 `$env:PYTHONUTF8 = "1"` 再跑；用 `run_v7.ps1`／`run_v7.bat` 時會自動設定 |
| `ModuleNotFoundError` | 用到沒有安裝套件的 Python | 用 `.venv-win\Scripts\python` 執行，或重新做第七節的安裝 |
| 安裝套件時 `Microsoft Visual C++ 14.0 is required` | 少數套件需要編譯 | 確認用的是 64 位元的 Python 3.13（通常可直接下載現成套件，不需編譯）；仍不行再安裝「Microsoft C++ Build Tools」 |
| 路徑中有空白或中文出錯 | 少數工具不支援 | 把專案放在較短的英文路徑，例如 `C:\mlqt_group5` |
