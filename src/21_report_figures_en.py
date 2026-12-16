# 21_report_figures_en.py — 期末報告用的英文版圖（outputs/v7/figures/en/）
#   只讀取已存檔的結果，不重算任何回測、也不重跑 holdout：
#     outputs/v7/tables/final_report/  （18_final_report_stats.py 的輸出：驗證期淨值、每週 IC、成本敏感度）
#     holdout_v7/results/nav_2025_to_end.csv （20_v7_holdout.py 唯一一次執行存下的 2025-01～2026-12-02 連續淨值）
#     paper_v7/freeze.json （部署模型的 Lasso 係數）
#   holdout 結果還不存在時，圖 12、6、13 只畫到 2026-10-30，並跳過圖 16。
import json                                                  # 載入：讀凍結模型
import numpy as np, pandas as pd                             # 載入：數值、表格
import matplotlib; matplotlib.use("Agg")                     # 不開視窗，直接存檔
import matplotlib.pyplot as plt, matplotlib.dates as mdates  # 載入：畫圖、日期刻度
from common import ROOT, VTAB, VFIG                          # 載入：路徑
from model2_historical_rate import deposit_rate              # 載入：臺銀定存利率（算超額報酬）

FR = VTAB / "final_report"; HR = ROOT / "holdout_v7" / "results"; OUT = VFIG / "en"; OUT.mkdir(parents=True, exist_ok=True)
BLUE, GREY, ORANGE, LIGHT, GOLD = "#2a6fdb", "#555555", "#d9822b", "#9a9a9a", "#8a6d1e"  # 顏色與中文版一致
STY = {"B": (BLUE, "-", 2.0, "B: Model 1 + equal risk (ML)"), "A": (GREY, "-", 1.4, "A: HV20 + equal risk (non-ML)"),
       "等權重15": (ORANGE, "--", 1.3, "15-stock equal weight (passive)"), "0050": (LIGHT, ":", 1.4, "0050 buy-and-hold")}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "figure.dpi": 150, "axes.titlesize": 11, "axes.titleweight": "bold"})
POST0, NEW0, NEW1 = pd.Timestamp("2025-01-02"), pd.Timestamp("2026-11-04"), pd.Timestamp("2026-12-02")  # 原本 holdout 起點、新 holdout 起訖
def save(fig, name): fig.tight_layout(); fig.savefig(OUT / name, bbox_inches="tight"); plt.close(fig); print("saved", name)
def months(ax):                                              # 定義：日期刻度（每半年）
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7))); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
def shade(ax, end):                                          # 定義：標出原本 holdout（V7 事後評估）與新 holdout
    ax.axvspan(POST0, min(end, NEW0), color="#f3f0e6", zorder=0)
    if end >= NEW0: ax.axvspan(NEW0, end, color="#f6d8c8", zorder=0); ax.axvline(NEW0, color="#c0392b", lw=1.2)
    ax.axvline(POST0, color=GOLD, lw=1.2)

# ---------- 淨值：驗證期（18 的輸出）＋ 2025-01 起的連續淨值（holdout 唯一一次執行；沒有時用 18 的事後評估淨值） ----------
nv = pd.read_csv(FR / "nav_curves_with_benchmarks.csv", index_col=0, parse_dates=True)
VAL = {s: nv[f"驗證期 2022–2024|{s}"].dropna() for s in STY}
HAS_HOLDOUT = (HR / "nav_2025_to_end.csv").exists()
if HAS_HOLDOUT:
    hn = pd.read_csv(HR / "nav_2025_to_end.csv", index_col=0, parse_dates=True)
    LATE = {s: hn[s].dropna()[lambda x: x.index >= POST0] for s in STY}
else:
    LATE = {s: nv[f"事後評估 2025–2026（V7）|{s}"].dropna() for s in STY}
END = max(v.index.max() for v in LATE.values())
CHAIN = {s: pd.concat([VAL[s] / VAL[s].iloc[0], LATE[s] / LATE[s].iloc[0] * (VAL[s].iloc[-1] / VAL[s].iloc[0])]) for s in STY}  # 2022 年初＝1

def excess(nav):                                             # 定義：每日超額報酬
    r = nav.pct_change().dropna(); d = nav.index.to_series().diff().dt.days.reindex(r.index)
    return r - pd.Series([deposit_rate(t) for t in r.index], index=r.index) * d / 365

# 圖 12：扣成本淨值，標出 holdout 起點
fig, ax = plt.subplots(figsize=(10, 4.8))
for s, (c, ls, lw, lab) in STY.items(): ax.plot(CHAIN[s], color=c, ls=ls, lw=lw, label=lab)
shade(ax, END); top = ax.get_ylim()[1]
ax.text(pd.Timestamp("2022-02-01"), top * 0.98, "Validation 2022–2024", fontsize=8, va="top", color=GREY)
ax.text(POST0, top * 0.98, "  Original holdout (2025-01 to 2026-10):\n  run once for the midterm model;\n  post-hoc for V7", fontsize=8, va="top", color=GOLD)
if END >= NEW0: ax.annotate("New V7 holdout\n2026-11-04 to 12-02", xy=(NEW0, 0.75), xytext=(pd.Timestamp("2025-11-01"), 0.62), fontsize=8, color="#c0392b",
                            arrowprops=dict(arrowstyle="->", color="#c0392b"))
ax.set_ylabel("Net asset value (start of 2022 = 1)"); ax.legend(loc="upper left", bbox_to_anchor=(0, 0.84), fontsize=8, frameon=False); months(ax)
ax.set_title("Figure 12. Net-of-cost equity curves with holdout periods marked", loc="left"); save(fig, "v7_fig12_equity_en.png")

# 圖 6：回撤
fig, ax = plt.subplots(figsize=(10, 3.6))
for s in ("B", "A", "等權重15"):
    c, ls, lw, lab = STY[s]
    for seg in (VAL[s], LATE[s]): ax.plot(seg / seg.cummax() - 1, color=c, ls=ls, lw=lw, label=lab if seg is VAL[s] else None)
shade(ax, END); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); months(ax)
ax.set_ylabel("Drawdown from running peak"); ax.legend(fontsize=8, frameon=False, loc="lower left")
ax.set_title("Figure 6. Drawdowns (validation and 2025 onward run separately, each from NT$300 million)", loc="left"); save(fig, "v7_fig6_drawdown_en.png")

# 圖 13：滾動 IC 與滾動 Sharpe
wi = pd.read_csv(FR / "weekly_ic.csv", parse_dates=["date"]); wi = wi[wi.fold != "cal2021"] if "fold" in wi else wi
rules = json.loads((VTAB / "model2" / "frozen_rules.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(2, 1, figsize=(10, 6.4))
for cfg, c, lab in ((rules["primary_model"], BLUE, "Lasso (Model 1)"), ("hv", GREY, "HV20")):
    g = wi[(wi.config == cfg) & wi.fold.isin(["fold1", "fold2", "fold3", "posthoc2025"])].set_index("date").ic.sort_index()
    axes[0].plot(g.rolling(26, min_periods=13).mean(), color=c, lw=1.8 if c == BLUE else 1.3, label=lab)
axes[0].set_ylabel("26-week rolling mean IC"); axes[0].legend(fontsize=8, frameon=False, loc="lower right")
axes[0].set_title("Figure 13a. Rolling IC: rank correlation of forecast and realised volatility (to 2026-10)", loc="left")
for s in ("B", "A"):
    c, ls, lw, lab = STY[s]; ex = pd.concat([excess(VAL[s]), excess(LATE[s])])
    axes[1].plot(ex.rolling(126, min_periods=100).mean() / ex.rolling(126, min_periods=100).std() * np.sqrt(252), color=c, lw=lw, label=lab)
axes[1].axhline(0, color="#999999", lw=0.8); axes[1].set_ylabel("126-day rolling Sharpe"); axes[1].legend(fontsize=8, frameon=False, loc="upper left")
axes[1].set_title("Figure 13b. Rolling net Sharpe ratio", loc="left")
for ax in axes: shade(ax, END); months(ax)
save(fig, "v7_fig13_rolling_en.png")

# 圖 14：成本前與扣成本 Sharpe、損益兩平成本
CS = pd.read_csv(FR / "cost_sweep.csv"); BE = pd.read_csv(FR / "break_even.csv"); RT = 68.5
PN = {"驗證期 2022–2024": "Validation 2022–2024", "事後評估 2025–2026（V7）": "Post-hoc 2025-01 to 2026-10"}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (per, title) in zip(axes, PN.items()):
    for s in ("B", "A", "等權重15"):
        c, ls, lw, lab = STY[s]; g = CS[(CS.期間 == per) & (CS.策略 == s)]
        ax.plot(g["來回成本 bps"], g.Sharpe, color=c, ls=ls, lw=lw, marker="o", ms=3, label=lab)
    ax.axvline(RT, color=GOLD, lw=1, ls="--"); ax.axhline(0, color="#999999", lw=0.8)
    note = "\n".join(f"  {('B' if s == 'B' else 'A' if s == 'A' else 'Equal weight')}: " + ("none (negative before costs)" if np.isnan(r["損益兩平來回成本 bps"]) else f"{r['損益兩平來回成本 bps']:,.0f} bps")
                     for s, r in BE[BE.期間 == per].set_index("策略").iterrows())
    ax.text(0.98, 0.04 if "Post" in title else 0.96, "Break-even round-trip cost\n" + note, transform=ax.transAxes, ha="right",
            va="bottom" if "Post" in title else "top", fontsize=7.5, bbox=dict(boxstyle="round", fc="white", ec="#dddddd"))
    ax.text(RT, ax.get_ylim()[1], f" assumed\n {RT} bps", fontsize=7.5, va="top", color=GOLD)
    ax.set_title(title, loc="left"); ax.set_xlabel("Round-trip trading cost (bps; 0 = before costs)"); ax.set_ylabel("Annualised Sharpe")
axes[0].legend(fontsize=7.5, frameon=False, loc="lower left"); fig.suptitle("Figure 14. Gross vs net Sharpe ratio and break-even cost", x=0.01, ha="left", fontweight="bold", fontsize=11)
save(fig, "v7_fig14_gross_net_en.png")

# 圖 15：部署模型的特徵貢獻
fzp = ROOT / "paper_v7" / "freeze.json"                     # 沒有前瞻日誌時改用 outputs 裡的副本
fz = json.loads((fzp if fzp.exists() else ROOT / "outputs" / "v7" / "paper" / "freeze.json").read_text(encoding="utf-8"))
coef = pd.Series(fz["fit"]["coefficients"], index=fz["features"]).sort_values()
fig, ax = plt.subplots(figsize=(8, 5.4))
ax.barh(coef.index, coef.values, color=[BLUE if v > 0 else (GREY if v < 0 else "#cccccc") for v in coef.values])
for i, v in enumerate(coef.values):
    if v == 0: ax.text(0, i, "  set to 0 by Lasso", va="center", fontsize=7, color="#888888")
ax.axvline(0, color="#999999", lw=0.8); ax.set_xlabel("Standardised coefficient (change in forecast annual volatility per 1 s.d.)")
ax.set_title(f"Figure 15. Feature attribution of the deployed Lasso\n(trained to 2024-12-31; {(coef != 0).sum()} of {len(coef)} features non-zero)", loc="left")
save(fig, "v7_fig15_attribution_en.png")

# 圖 16：新 holdout 期間的淨值（11/03 收盤＝100）
if HAS_HOLDOUT and END >= NEW0:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for s, (c, ls, lw, lab) in STY.items():
        v = LATE[s]; i0 = v.index.get_indexer([v.index[v.index >= NEW0][0]])[0] - 1  # 11/04 的前一個交易日
        seg = v.iloc[i0:][lambda x: x.index <= NEW1]; ax.plot(seg / seg.iloc[0] * 100, color=c, ls=ls, lw=lw, marker="o", ms=2.5, label=lab)
    ax.axhline(100, color="#999999", lw=0.8); ax.set_ylabel("Net asset value (2026-11-03 close = 100)")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.legend(fontsize=8, frameon=False, loc="lower left"); ax.set_title("Figure 16. New V7 holdout, 2026-11-04 to 2026-12-02 (net of costs, run once)", loc="left")
    save(fig, "v7_fig16_new_holdout_en.png")
