# -*- coding: utf-8 -*-
"""
22_report_headline_table.py：產生期末報告第 7 節的總表（驗證期｜新 holdout｜基準）

這支程式只「讀取已經存好的結果」，不重跑任何模型，也不重跑 holdout：
  - 驗證期（2022–2024）的數字：outputs/v7/tables/final_report/ 裡由 18_final_report_stats.py 產生的檔案
  - 新 holdout（2026-11-04 至 2026-12-02）的數字：holdout_v7/results/ 裡由 20_v7_holdout.py（只跑過一次）存下的檔案
輸出：
  - outputs/v7/tables/final_report/report_headline_table.csv   （數值，方便檢查）
  - outputs/v7/tables/final_report/report_headline_table_en.md （英文版，與英文報告的表一致）
  - outputs/v7/tables/final_report/report_headline_table_zh.md （中文版，與中文報告的表一致）
執行方式（在專案根目錄）：python src/22_report_headline_table.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]                     # 專案根目錄
FR = ROOT / "outputs" / "v7" / "tables" / "final_report"        # 18 的輸出資料夾
HO = ROOT / "holdout_v7" / "results"                            # 新 holdout 的結果資料夾
VAL, P2 = "驗證期 2022–2024", "第 2 部分（新 holdout）"           # 兩個期間在 CSV 裡的名稱
H_START, H_END = pd.Timestamp("2026-11-04"), pd.Timestamp("2026-12-02")  # 新 holdout 期間（事前登記）

def read(path):                                                 # 讀 CSV（檔案有 BOM，用 utf-8-sig）
    if not path.exists():
        raise SystemExit(f"找不到 {path.relative_to(ROOT)}：請先跑 run_v7.sh（驗證期結果），holdout 結果則應已在 repo 中")
    return pd.read_csv(path, encoding="utf-8-sig")

def row(df, **keys):                                            # 依欄位值取出唯一的一列
    m = np.ones(len(df), bool)
    for k, v in keys.items():
        m &= df[k].astype(str).eq(v).values
    assert m.sum() == 1, f"應該剛好一列：{keys}"
    return df[m].iloc[0]

# ---------- 1. 讀取已存的結果 ----------
pm_v = read(FR / "portfolio_metrics.csv")          # 驗證期 Sharpe、信賴區間、回撤、換手率
ic_v = read(FR / "ic_newey_west.csv")              # 驗證期 IC 與 Newey–West 區間
be_v = read(FR / "break_even.csv")                 # 驗證期成本前 Sharpe 與損益兩平成本
ro_v = read(FR / "risk_overlay.csv")               # 驗證期有無風險疊加
dsr = read(FR / "deflated_sharpe_ledger.csv")      # 用研究帳本試驗次數算的 Deflated Sharpe
pm_h = read(HO / "portfolio_metrics.csv")          # 新 holdout 的組合指標
ic_h = read(HO / "model1_accuracy.csv")            # 新 holdout 的 IC
nav = read(HO / "nav_2025_to_end.csv")             # 2025 起的每日淨值（用來以完整精度重算回撤）
nav["date"] = pd.to_datetime(nav["date"]); nav = nav.set_index("date")

def holdout_mdd(col):                              # 新 holdout 最大回撤：從期初前一天的淨值起算（與 20 相同算法）
    s = nav[col].dropna(); idx = s.index[(s.index >= H_START) & (s.index <= H_END)]
    path = s.iloc[s.index.get_loc(idx[0]) - 1: s.index.get_loc(idx[-1]) + 1]
    return float((path / path.cummax() - 1).min())

# ---------- 2. 整理成總表的數值 ----------
cols = {"val_B": ("驗證期", "B"), "val_A": ("驗證期", "A"), "ho_B": ("holdout", "B"), "ho_A": ("holdout", "A"),
        "ho_EW": ("holdout", "等權重15"), "ho_0050": ("holdout", "0050")}
V = {}
for c, (per, s) in cols.items():
    if per == "驗證期":
        p = row(pm_v, 期間=VAL, 策略=s); b = row(be_v, 期間=VAL, 策略=s); r = row(ro_v, 期間=VAL, 策略=s)
        ic = row(ic_v, 期間=VAL, 模型="Lasso（主模型）" if s == "B" else "HV20")
        V[c] = dict(ic=ic.IC, ic_lo=ic["下界"], ic_hi=ic["上界"], sharpe=p.Sharpe, sh_lo=p["Sharpe 下界"], sh_hi=p["Sharpe 上界"],
                    mdd=p["最大回撤"], turnover=p["年化換手率"], gross=b["成本前 Sharpe"], net=p.Sharpe,
                    overlay_off_sharpe=r["無疊加 Sharpe"], overlay_off_mdd=r["無疊加 最大回撤"], exposure=p["平均股票曝險"],
                    dsr=row(dsr, 期間=VAL, 策略="B", 試驗次數="688")["Deflated Sharpe 機率"] if s == "B" else np.nan)
    else:
        p = row(pm_h, 部分=P2, 策略=s)
        d = dict(sharpe=p.Sharpe, sh_lo=p["Sharpe 下界"], sh_hi=p["Sharpe 上界"], mdd=holdout_mdd(s), turnover=p["年化換手率"],
                 gross=p["成本前 Sharpe"], net=p.Sharpe, exposure=p["平均股票曝險"], ic=np.nan, ic_lo=np.nan, ic_hi=np.nan,
                 overlay_off_sharpe=np.nan, overlay_off_mdd=np.nan, dsr=np.nan)
        if s in ("B", "A"):
            ic = row(ic_h, 部分=P2, 模型="Lasso（B）" if s == "B" else "HV20（A）")
            d.update(ic=ic.IC, ic_lo=ic["IC 下界"], ic_hi=ic["IC 上界"])
        V[c] = d
pd.DataFrame(V).to_csv(FR / "report_headline_table.csv", encoding="utf-8-sig")   # 數值版

# ---------- 3. 格式化成報告的表 ----------
M = "−"                                                         # 報告用的負號
def f2(x): return "—" if pd.isna(x) else f"{x:.2f}".replace("-", M)
def pct(x): return "—" if pd.isna(x) else f"{x * 100:.1f}%".replace("-", M)
def ci(x, lo, hi): return "—" if pd.isna(x) else f"{f2(x)} [{f2(lo)}, {f2(hi)}]"
def turn(x): return "0" if x == 0 else f"{x:.1f}×"

def table(lang):
    zh = lang == "zh"
    head = (["指標", "驗證期：B（ML）", "驗證期：A（非 ML）", "Holdout：B（ML）", "Holdout：A（非 ML）", "Holdout 基準：15 檔等權重", "Holdout 基準：0050"] if zh else
            ["Metric", "Validation: B (ML)", "Validation: A (non-ML)", "Holdout: B (ML)", "Holdout: A (non-ML)", "Holdout benchmark: 15-stock equal weight", "Holdout benchmark: 0050"])
    none = "無（扣成本前已為負）" if zh else "None (negative before costs)"
    def be(c):                                                  # 損益兩平成本：成本前 Sharpe ≤ 0 時沒有兩平點
        if c == "ho_0050": return "—"
        assert V[c]["gross"] <= 0, "成本前 Sharpe 為正時請改讀 break_even.csv 的數值"
        return none
    def overlay(c):
        if c.startswith("val"): return f"{f2(V[c]['overlay_off_sharpe'])} / {pct(V[c]['overlay_off_mdd'])}"
        if c in ("ho_B", "ho_A"):
            e = f"{V[c]['exposure'] * 100:.0f}%"
            return f"未計算（不在事前登記內）；有疊加時曝險 {e}" if zh else f"Not computed (not pre-registered); exposure with overlay {e}"
        return "—"
    def dsr_cell(c):
        if c == "val_B": return f2(V[c]["dsr"])
        if c == "ho_B": return "期間太短，無法計算" if zh else "Too short to compute"
        return "—"
    order = list(cols)
    rows = [
        ("訊號：IC [Newey–West 95% 信賴區間]" if zh else "Signal: IC [Newey–West 95% CI]", [ci(V[c]["ic"], V[c]["ic_lo"], V[c]["ic_hi"]) for c in order]),
        ("投資組合：Sharpe [95% 信賴區間]" if zh else "Portfolio: Sharpe [95% CI]", [ci(V[c]["sharpe"], V[c]["sh_lo"], V[c]["sh_hi"]) for c in order]),
        ("投資組合：最大回撤" if zh else "Portfolio: max drawdown", [pct(V[c]["mdd"]) for c in order]),
        ("投資組合：年週轉率" if zh else "Portfolio: annual turnover", [turn(V[c]["turnover"]) for c in order]),
        ("成本：扣成本前 Sharpe" if zh else "Costs: Sharpe before costs", [f2(V[c]["gross"]) for c in order]),
        ("成本：扣成本後 Sharpe" if zh else "Costs: net Sharpe", [f2(V[c]["net"]) for c in order]),
        ("成本：損益兩平來回成本" if zh else "Costs: break-even round-trip cost", [be(c) for c in order]),
        ("風險疊加：不用波動度目標時的 Sharpe／最大回撤" if zh else "Risk overlay: without the volatility target, Sharpe / max drawdown", [overlay(c) for c in order]),
        ("搜尋校正：平減 Sharpe 機率（688 次試驗）" if zh else "Search-adjusted: deflated Sharpe probability (688 trials)", [dsr_cell(c) for c in order]),
    ]
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * len(head)) + " |"]
    out += ["| " + " | ".join([name] + cells) + " |" for name, cells in rows]
    return "\n".join(out) + "\n"

for lang in ("en", "zh"):
    (FR / f"report_headline_table_{lang}.md").write_text(table(lang), encoding="utf-8")
print(table("en"))
print("已寫出：report_headline_table.csv、report_headline_table_en.md、report_headline_table_zh.md（outputs/v7/tables/final_report/）")
