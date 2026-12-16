# 18_final_report_stats.py — 期末報告指南（ML4T Final Report Guide）要求、但 07 沒有產出的統計量與總表
#   只讀取既有結果（Model 1 預測、凍結規則、研究帳本、v1 holdout 結果），不改任何凍結檔案、不寫研究帳本、不重跑 holdout。
#   產出（outputs/v7/tables/final_report/）：
#     ic_newey_west.csv        每週橫斷面 IC 的平均與 Newey–West 95% 信賴區間（主模型與四個非 ML 基準）
#     portfolio_metrics.csv    A、B、15 檔等權重、0050 的 Sharpe（含 95% 信賴區間）、回撤、換手率
#     cost_sweep.csv           成本倍數 0～6 倍的 Sharpe（0 倍＝成本前）
#     break_even.csv           Sharpe 剛好降到 0 的成本（來回 bps）
#     risk_overlay.csv         有／沒有波動目標（風險疊加）的比較
#     deflated_sharpe_ledger.csv  用研究帳本實際試驗次數重算的 Deflated Sharpe
#     headline_table.csv／.md  指南第 3 節的總表：驗證期、holdout（v1）、事後評估（V7）、前瞻、基準
#   三段期間的定位（報告第 7 節照這個寫）：
#     holdout＝2025-01～2026-10，v1 凍結後於 2026-11-12 只跑一次（outputs/tables/*holdout*，本程式只讀取）
#     事後評估＝同一段期間的 V7；V7 是看過 holdout 後才設計，所以只能當參考，不能稱為 holdout
#     前瞻測試＝2026-12-04 凍結、2026-12-08 起每日登記的紙上交易（paper_v7/），V7 真正的樣本外檢驗
import json                                                  # 載入：讀凍結規則
import numpy as np, pandas as pd                             # 載入：數值、表格
from scipy.optimize import brentq                            # 載入：找損益兩平成本（解 Sharpe＝0）
from scipy.stats import norm, skew, kurtosis                 # 載入：Deflated Sharpe 需要的分配函數
from common import CFG, PROC, ROOT, VTAB, nw_mean_ci         # 載入：設定、路徑、Newey–West 區間
from models import load                                      # 載入：合格樣本（與 07 相同）
from model2_v7 import window_correlation, allocate           # 載入：V7 的相關矩陣與配置（凍結檔案，只呼叫不修改）
from model2_execution import execute_plan                    # 載入：V7 的成交引擎
from model2_historical_rate import deposit_rate              # 載入：臺銀定存利率（現金與無風險利率）

OUT = VTAB / "final_report"; OUT.mkdir(parents=True, exist_ok=True)  # 輸出資料夾
M2 = VTAB / "model2"                                         # 07 的結果資料夾
RULES = json.load(open(M2 / "frozen_rules.json", encoding="utf-8"))  # 07 凍結的規則（窗口、目標波動、α）
L, TARGET, ALPHA = RULES["window"], RULES["sigma_target"], RULES["alpha"]  # 20 日、20.94%、0
CAPITAL = 3e8                                                # 3 億元（與 07 相同）
COST = dict(comm=0.001425, tax=0.003, slip=0.0005)           # 手續費、證交稅、滑價（與 07 相同）
RT_BPS = (2 * (COST["comm"] + COST["slip"]) + COST["tax"]) * 1e4  # 一次買進加賣出的來回成本 ≈ 68.5 bps
VAL = ("2022-01-01", "2024-12-31"); POST = ("2025-01-01", "2026-10-30")  # 驗證期、事後評估期（與 07 相同）
PERIODS = {"驗證期 2022–2024": VAL, "事後評估 2025–2026（V7）": POST}
STOCKS = CFG["universe"]["stocks"]                           # 15 檔候選股票

# ---------- 0. 資料：與 07 相同的日曆、開收盤價、Model 1 預測 ----------
df = load()                                                  # 合格樣本
panel = pd.read_parquet(PROC / "panel.parquet")              # 日資料
cal = pd.DatetimeIndex(sorted(panel[(panel.sid == "0050") & panel.valid].date.unique()))  # 交易日曆
O = panel[panel.valid].pivot(index="date", columns="sid", values="aopen").reindex(cal)  # 還原開盤價
Cl = panel[panel.valid].pivot(index="date", columns="sid", values="aclose").reindex(cal)  # 還原收盤價
RO = np.log(O / O.shift(1))                                  # 開盤到開盤日報酬
ML = pd.read_parquet(PROC / "model2_sigma_ml_v7.parquet")    # 07 存下的 Model 1 預測（逐年重訓）
dec = df[df.is_decision_wk.fillna(False).astype(bool)].merge(ML, on=["date", "sid"], how="left")  # 每週決策日的列
DECS = sorted(dec.date.unique())                             # 所有決策日
ADV = panel.assign(amt=panel.amount.where(panel.valid)).sort_values(["sid", "date"]).groupby("sid").amt.transform(lambda x: x.rolling(20, min_periods=15).mean())  # 20 日平均成交金額
ADV = pd.Series(ADV.values, index=pd.MultiIndex.from_frame(panel.loc[ADV.index, ["date", "sid"]])).to_dict()

def universe(t):                                             # 定義：決策日 t 的可交易名單（與 07 規則 a 相同）
    x = dec[(dec.date == t) & dec.tradable.fillna(False).astype(bool) & dec.rv20.notna() & dec.garch_oo5.notna()]
    return x[x.ml.notna()].sort_values("sid") if t.year >= 2021 else x.sort_values("sid")  # 2021 起需有 Model 1 預測

def plan_for(src, period, target=TARGET):                    # 定義：一個期間每週的目標權重
    years = set(range(pd.Timestamp(period[0]).year - 1, pd.Timestamp(period[1]).year + 1))  # 含前一年 12 月的決策（與 07 相同）
    out = []
    for t in DECS:
        if t.year not in years: continue
        x = universe(t)
        if len(x) == 0: continue
        sids = list(x.sid)
        if src == "ew":                                      # 15 檔等權重：每檔固定 1/15，不可交易的部分留現金
            w = np.full(len(sids), 1 / len(STOCKS)); q = np.full(len(sids), 1 / len(sids))
            out.append(dict(date=t, sids=sids, w=w, a=w.sum(), sigma_p=np.nan, method="equal weight", exception=False, rc=q, b=q, lam=0, est_fail=False))
            continue
        sig = (x.ml if src == "ml" else x.rv20).values.astype(float)  # B 用 Model 1，A 用 HV20
        i = cal.get_loc(t); R, lam, nobs, ev, fail = window_correlation(RO.iloc[max(0, i - L + 1): i + 1][sids], L)  # 20 日相關矩陣
        out.append(dict(date=t, sids=sids, lam=lam, est_fail=fail, **allocate(sig, R, ALPHA, target)))  # V7 配置
    return out

def backtest(plan, period, k=1.0):                           # 定義：回測；k＝成本倍數（0＝成本前）
    return execute_plan(plan, cal, O, Cl, ADV, *period, capital=CAPITAL, deposit_rate=deposit_rate,
                        slip=COST["slip"] * k, comm=COST["comm"] * k, tax=COST["tax"] * k)

def excess(nav):                                             # 定義：每日超額報酬（扣臺銀定存利率）
    r = nav.pct_change().dropna(); d = nav.index.to_series().diff().dt.days.reindex(r.index)
    return r - pd.Series([deposit_rate(x) for x in r.index], index=r.index) * d / 365

def sharpe_ci(ex):                                           # 定義：年化 Sharpe 與 95% 信賴區間（Lo 2002，與 v1 holdout 相同算法）
    sd = ex.mean() / ex.std(); n = len(ex); se = np.sqrt((1 + sd ** 2 / 2) / n)
    return sd * np.sqrt(252), (sd - 1.96 * se) * np.sqrt(252), (sd + 1.96 * se) * np.sqrt(252)

def metrics(N, Wk):                                          # 定義：組合指標（都用策略報酬計算）
    ex = excess(N.nav); sr, lo, hi = sharpe_ci(ex); yrs = len(ex) / 252
    return {"Sharpe": sr, "Sharpe 下界": lo, "Sharpe 上界": hi, "年化報酬": (N.nav.iloc[-1] / N.nav.iloc[0]) ** (1 / yrs) - 1,
            "年化波動": N.nav.pct_change().std() * np.sqrt(252), "最大回撤": (N.nav / N.nav.cummax() - 1).min(),
            "平均股票曝險": N.expo.mean(), "年化換手率": Wk.turnover.sum() / N.nav.mean() / yrs if len(Wk) else 0.0, "天數": len(ex)}

# ---------- 1. 組合指標：A、B、15 檔等權重、0050 ----------
PLANS, NAVS, rows = {}, {}, []
for per_name, per in PERIODS.items():
    for s, src in (("B", "ml"), ("A", "hv"), ("等權重15", "ew")):
        PLANS[(per_name, s)] = plan_for(src, per)
        N, T, Wk = backtest(PLANS[(per_name, s)], per); NAVS[(per_name, s)] = N
        rows.append({"期間": per_name, "策略": s, **metrics(N, Wk)})
    c = Cl["0050"][(cal >= per[0]) & (cal <= per[1])].dropna()  # 0050 買進持有（收盤價，與 07 相同）
    NAVS[(per_name, "0050")] = pd.DataFrame({"nav": c / c.iloc[0] * CAPITAL, "expo": 1.0})
    rows.append({"期間": per_name, "策略": "0050", **metrics(NAVS[(per_name, "0050")], pd.DataFrame(columns=["turnover"]))})
PM = pd.DataFrame(rows); PM.round(4).to_csv(OUT / "portfolio_metrics.csv", index=False, encoding="utf-8-sig")
chk = pd.read_csv(M2 / "backtest_A_to_D.csv").replace({"2022–2024 驗證期": "驗證期 2022–2024", "2025–2026 事後評估": "事後評估 2025–2026（V7）"})
gap = PM.merge(chk, on=["期間", "策略"], suffixes=("", "_07")); gap = (gap.Sharpe - gap.Sharpe_07).abs().max()
assert gap < 1e-3, f"與 07 的 Sharpe 不一致（差 {gap}）"         # 安全檢查：重建的回測必須與 07 一致
print("與 07 的 Sharpe 最大差距：", round(float(gap), 6)); print(PM.round(3).to_string(index=False))
pd.concat({f"{k[0]}|{k[1]}": v.nav for k, v in NAVS.items()}, axis=1).to_csv(OUT / "nav_curves_with_benchmarks.csv")

# ---------- 2. IC 與 Newey–West 95% 信賴區間（主模型與非 ML 基準） ----------
oos = pd.read_parquet(PROC / "oos_predictions_v7.parquet")   # 05 的樣本外預測（每週、每檔）
PRIMARY = RULES["primary_model"]; IC_CFG = {PRIMARY: "Lasso（主模型）", "hv": "HV20", "ewma": "EWMA", "garch": "GARCH", "har": "HAR"}
o = oos[oos.config.isin(IC_CFG)]
weekly_ic = (o.groupby(["config", "fold", "date"]).apply(lambda g: g.p.rank().corr(g.y.rank()) if len(g) >= 5 else np.nan, include_groups=False)
             .dropna().rename("ic").reset_index())           # 每週橫斷面 Spearman IC（與 05 相同算法）
weekly_ic["期間"] = np.where(weekly_ic.fold.isin(["fold1", "fold2", "fold3"]), "驗證期 2022–2024",
                             np.where(weekly_ic.fold == "posthoc2025", "事後評估 2025–2026（V7）", "校準年 2021"))
ICT = []
for (per, cfg), g in weekly_ic[weekly_ic.期間 != "校準年 2021"].groupby(["期間", "config"]):
    m, lo, hi, se = nw_mean_ci(g.sort_values("date").ic.values)  # Newey–West（Bartlett 權重、自動落後期數）
    ICT.append({"期間": per, "模型": IC_CFG[cfg], "IC": m, "下界": lo, "上界": hi, "週數": len(g)})
ICT = pd.DataFrame(ICT); ICT.round(4).to_csv(OUT / "ic_newey_west.csv", index=False, encoding="utf-8-sig")
weekly_ic.to_csv(OUT / "weekly_ic.csv", index=False)
print(ICT.round(3).to_string(index=False))

# ---------- 3. 成本敏感度與損益兩平成本 ----------
MULTS = [0, 0.5, 1, 1.5, 2, 3, 4, 6]                         # 成本倍數：0＝成本前（gross），1＝實際假設
cs, be = [], []
for (per_name, s), plan in PLANS.items():
    per = PERIODS[per_name]
    sr_at = lambda k: sharpe_ci(excess(backtest(plan, per, k)[0].nav))[0]  # 某個成本倍數下的 Sharpe
    for k in MULTS:
        cs.append({"期間": per_name, "策略": s, "成本倍數": k, "來回成本 bps": k * RT_BPS, "Sharpe": sr_at(k)})
    g0 = cs[-len(MULTS)]["Sharpe"]                           # 成本前 Sharpe
    if g0 <= 0: kb, note = np.nan, "成本前 Sharpe 已 ≤ 0，沒有損益兩平點"
    elif sr_at(100) > 0: kb, note = np.nan, "成本放大到 100 倍仍為正"
    else: kb = brentq(sr_at, 0, 100, xtol=1e-2); note = ""    # 解 Sharpe(k) = 0（成本倍數 0～100 之間）
    be.append({"期間": per_name, "策略": s, "成本前 Sharpe": g0, "扣成本 Sharpe": cs[-len(MULTS) + 2]["Sharpe"],
               "損益兩平成本倍數": kb, "損益兩平來回成本 bps": kb * RT_BPS, "說明": note})
pd.DataFrame(cs).round(4).to_csv(OUT / "cost_sweep.csv", index=False, encoding="utf-8-sig")
BE = pd.DataFrame(be); BE.round(4).to_csv(OUT / "break_even.csv", index=False, encoding="utf-8-sig")
print(BE.round(3).to_string(index=False))

# ---------- 4. 風險疊加：有／沒有波動目標 ----------
ov = []
for per_name, per in PERIODS.items():
    for s, src in (("B", "ml"), ("A", "hv")):
        N0, _, W0 = backtest(plan_for(src, per, target=1e9), per)  # 目標設成極大 → a＝1，股票全額投入（沒有疊加）
        m0, m1 = metrics(N0, W0), PM[(PM.期間 == per_name) & (PM.策略 == s)].iloc[0]
        ov.append({"期間": per_name, "策略": s, "有疊加 Sharpe": m1.Sharpe, "無疊加 Sharpe": m0["Sharpe"],
                   "有疊加 最大回撤": m1.最大回撤, "無疊加 最大回撤": m0["最大回撤"], "有疊加 年化波動": m1.年化波動,
                   "無疊加 年化波動": m0["年化波動"], "有疊加 平均曝險": m1.平均股票曝險})
OV = pd.DataFrame(ov); OV.round(4).to_csv(OUT / "risk_overlay.csv", index=False, encoding="utf-8-sig"); print(OV.round(3).to_string(index=False))

# ---------- 5. Deflated Sharpe：用研究帳本的實際試驗次數 ----------
led = pd.read_csv(ROOT / "run_log.csv", low_memory=False)
led = led[led.trial_family != "HOLDOUT"]                      # holdout 那次不算搜尋試驗
key = ["trial_family", "family", "config", "fset", "lookback", "strategy", "window", "alpha"]
N_ALL = int(led[key].astype(str).drop_duplicates().shape[0])  # 帳本裡所有不同設定（含 Model 1 的預測試驗）＝最保守
st = led[led.Sharpe.notna()].copy()                           # 有回測 Sharpe 的策略試驗
N_STRAT = int(st[key].astype(str).drop_duplicates().shape[0])
st["dsr_daily"] = st.daily_sharpe.fillna(st.Sharpe / np.sqrt(252))  # 每日 Sharpe（帳本多數記年化值）
trial_sd = float(st.drop_duplicates(subset=key).dsr_daily.std(ddof=1))  # 試驗之間 Sharpe 的標準差

def dsr(ex, n_trials, sd=trial_sd):                          # Bailey & López de Prado (2014)
    sr = ex.mean() / ex.std(); T_ = len(ex); g3 = skew(ex); g4 = kurtosis(ex, fisher=False); emc = 0.5772156649
    sr0 = sd * ((1 - emc) * norm.ppf(1 - 1 / n_trials) + emc * norm.ppf(1 - 1 / (n_trials * np.e)))  # 預期最大 Sharpe（純運氣）
    return float(norm.cdf((sr - sr0) * np.sqrt(T_ - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))), float(sr0 * np.sqrt(252))
ds = []
for per_name in PERIODS:
    ex = excess(NAVS[(per_name, "B")].nav)
    for lab, n in (("帳本全部設定（主要）", N_ALL), ("帳本中有回測 Sharpe 的策略試驗", N_STRAT), ("07 原本的 6 次", 6)):
        p_, sr0 = dsr(ex, n); ds.append({"期間": per_name, "策略": "B", "試驗次數定義": lab, "試驗次數": n, "門檻 Sharpe（年化）": sr0, "Deflated Sharpe 機率": p_})
DS = pd.DataFrame(ds); DS.round(4).to_csv(OUT / "deflated_sharpe_ledger.csv", index=False, encoding="utf-8-sig"); print(DS.round(3).to_string(index=False))

# ---------- 6. 前瞻測試（有資料才放） ----------
perf = ROOT / "paper_v7" / "performance.csv"
FWD = pd.read_csv(perf).set_index("strategy") if perf.exists() else None
fwd_start = sorted((ROOT / "paper_v7" / "sessions").glob("*.json"))
fwd_note = f"{fwd_start[0].stem} 起登記，12/4 凍結" if fwd_start else "尚未開始"

# ---------- 7. 總表（指南第 3 節）：列＝訊號、組合、成本、風險疊加；欄＝驗證期、holdout、事後評估、前瞻、基準 ----------
H = ROOT / "outputs" / "tables"                               # v1 holdout 的結果（2026-11-12 只跑一次；這裡只讀取）
hp = pd.read_csv(H / "backtest_holdout_perf.csv", encoding="utf-8-sig").set_index("strategy")
hi_ = pd.read_csv(H / "holdout_prediction_metrics.csv", index_col=0)
hc = pd.read_csv(H / "cost_sweep_holdout.csv"); hc = hc[hc.strategy == "LGBM_dyn_EW"].set_index("cost_mult")
f2 = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"
pct = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1%}"
ci = lambda m, lo, hi: f"{m:.2f} [{lo:.2f}, {hi:.2f}]"
def col_v7(per, s):                                          # 定義：V7 某期間某策略的一欄
    p = PM[(PM.期間 == per) & (PM.策略 == s)].iloc[0]
    icr = ICT[(ICT.期間 == per) & (ICT.模型 == ("Lasso（主模型）" if s == "B" else "HV20"))] if s in ("B", "A") else None
    b = BE[(BE.期間 == per) & (BE.策略 == s)]; o_ = OV[(OV.期間 == per) & (OV.策略 == s)]; d = DS[(DS.期間 == per) & (DS.試驗次數定義 == "帳本全部設定（主要）")]
    return {"IC（NW 95% CI）": ci(*icr[["IC", "下界", "上界"]].iloc[0]) if icr is not None and len(icr) else "—",
            "Sharpe（95% CI）": ci(p.Sharpe, p["Sharpe 下界"], p["Sharpe 上界"]), "最大回撤": pct(p.最大回撤),
            "年化換手率": f2(p.年化換手率), "成本前 Sharpe": f2(b["成本前 Sharpe"].iloc[0]) if len(b) else "—",
            "扣成本 Sharpe": f2(p.Sharpe),
            "損益兩平來回成本": ("—" if not len(b) else (f"{b['損益兩平來回成本 bps'].iloc[0]:.0f} bps" if not np.isnan(b["損益兩平來回成本 bps"].iloc[0]) else b["說明"].iloc[0])),
            "風險疊加：無疊加 Sharpe／最大回撤": f"{f2(o_['無疊加 Sharpe'].iloc[0])}／{pct(o_['無疊加 最大回撤'].iloc[0])}" if len(o_) else "—",
            "Deflated Sharpe 機率": f2(d["Deflated Sharpe 機率"].iloc[0]) if s == "B" else "—"}
def col_holdout(name, icname):                               # 定義：v1 holdout 的一欄（只讀取 11/12 的結果）
    p = hp.loc[name]; g = hc.loc["gross", "Sharpe"] if name == "LGBM_dyn_EW" else np.nan
    return {"IC（NW 95% CI）": ci(*hi_.loc[icname, ["IC", "IC_lo", "IC_hi"]]) if icname else "—",
            "Sharpe（95% CI）": ci(p.Sharpe, p.Sharpe_lo, p.Sharpe_hi), "最大回撤": pct(p.MDD), "年化換手率": f2(p.turnover_2way),
            "成本前 Sharpe": f2(g), "扣成本 Sharpe": f2(p.Sharpe),
            "損益兩平來回成本": "成本放大到 4 倍（每邊 77 bps）仍為正" if name == "LGBM_dyn_EW" else "—",
            "風險疊加：無疊加 Sharpe／最大回撤": f"{f2(hp.loc['LGBM_dyn_EW_overlay15', 'Sharpe'])}（overlay 未觸發，與主策略相同）" if name == "LGBM_dyn_EW" else "—",
            "Deflated Sharpe 機率": "—"}
def col_fwd(s):                                              # 定義：前瞻測試的一欄
    if FWD is None or s not in FWD.index: return {k: f"尚無資料（{fwd_note}）" if k == "Sharpe（95% CI）" else "—" for k in col_v7("驗證期 2022–2024", "A")}
    r = FWD.loc[s]; return {"IC（NW 95% CI）": "—", "Sharpe（95% CI）": f2(r.annualized_sharpe), "最大回撤": pct(r.max_drawdown), "年化換手率": "—",
                            "成本前 Sharpe": "—", "扣成本 Sharpe": f2(r.annualized_sharpe), "損益兩平來回成本": "—", "風險疊加：無疊加 Sharpe／最大回撤": "—", "Deflated Sharpe 機率": "—"}
V, P = "驗證期 2022–2024", "事後評估 2025–2026（V7）"
HEAD = {
    "驗證期｜V7 B（ML）": col_v7(V, "B"), "驗證期｜A（非 ML，HV20）": col_v7(V, "A"),
    "驗證期｜15 檔等權重": col_v7(V, "等權重15"), "驗證期｜0050": col_v7(V, "0050"),
    "Holdout｜v1 LGBM（ML）": col_holdout("LGBM_dyn_EW", "lgbm"), "Holdout｜v1 HV（非 ML）": col_holdout("HV_dyn_EW", "hv"),
    "Holdout｜股票等權": col_holdout("EW100_股票等權", None), "Holdout｜0050": col_holdout("Passive_0050", None),
    "事後評估｜V7 B（ML）": col_v7(P, "B"), "事後評估｜A（非 ML）": col_v7(P, "A"),
    "事後評估｜15 檔等權重": col_v7(P, "等權重15"), "事後評估｜0050": col_v7(P, "0050"),
    "前瞻｜V7 B（ML）": col_fwd("B"), "前瞻｜A（非 ML）": col_fwd("A"),
}
HT = pd.DataFrame(HEAD); HT.to_csv(OUT / "headline_table.csv", encoding="utf-8-sig")
notes = [f"- 研究帳本試驗次數：全部設定 {N_ALL}（Deflated Sharpe 主要採用）；有回測 Sharpe 的策略試驗 {N_STRAT}；試驗間每日 Sharpe 標準差 {trial_sd:.4f}。",
         f"- 實際成本假設：手續費 0.1425%（雙邊）＋滑價 5 bps（雙邊）＋證交稅 0.3%（賣出）＝來回 {RT_BPS:.1f} bps。",
         "- Holdout 欄是 v1（LGBM＋含黃金配置）在 2026-11-12 唯一一次的結果；v1 的 Sharpe 用日報酬計算、未扣無風險利率，V7 欄有扣臺銀定存利率。",
         "- 事後評估欄是 V7 在同一段期間的結果；V7 是看過 holdout 後才設計，所以只能當參考。",
         f"- 前瞻欄：{fwd_note}，結果由 src/17_paper_v7.py report 產生。",
         "- Sharpe 信賴區間採 Lo (2002) 公式（與 v1 holdout 相同）；IC 信賴區間採 Newey–West（Bartlett 權重、自動落後期數）。"]
with open(OUT / "headline_table.md", "w", encoding="utf-8") as f:   # Markdown 版：分三張表，報告比較好排版
    for title, cols in (("驗證期與基準", [c for c in HT.columns if c.startswith("驗證期")]),
                        ("Holdout（v1，只跑一次）與基準", [c for c in HT.columns if c.startswith("Holdout")]),
                        ("事後評估（V7）、前瞻測試與基準", [c for c in HT.columns if c.startswith(("事後評估", "前瞻"))])):
        sub = HT[cols]; f.write(f"### {title}\n\n| 指標 | " + " | ".join(c.replace("｜", " ") for c in cols) + " |\n|" + "---|" * (len(cols) + 1) + "\n")
        for idx, r in sub.iterrows(): f.write(f"| {idx} | " + " | ".join(str(v) for v in r.values) + " |\n")
        f.write("\n")
    f.write("\n".join(notes) + "\n")
print(open(OUT / "headline_table.md", encoding="utf-8").read())

# ---------- 8. 指南要求的四張圖（outputs/v7/figures/v7_fig12～15） ----------
import matplotlib.pyplot as plt, matplotlib.dates as mdates  # 載入：畫圖、日期刻度
from common import VFIG, setup_fonts                         # 載入：圖檔資料夾、中文字型
setup_fonts()                                                # 讓圖可以顯示中文
BLUE, GREY, ORANGE, LIGHT = "#2a6fdb", "#555555", "#d9822b", "#b0b0b0"  # B、A、等權重、0050 的顏色（與 11 一致，等權重用橘色）
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "figure.dpi": 150})
STY = {"B": (BLUE, "-", 2.0, "B：Model 1＋等風險（ML）"), "A": (GREY, "-", 1.4, "A：HV20＋等風險（非 ML）"),
       "等權重15": (ORANGE, "--", 1.3, "15 檔等權重（被動）"), "0050": (LIGHT, ":", 1.3, "0050 買進持有")}
def save(fig, name):                                         # 定義：存檔並關閉
    fig.tight_layout(); fig.savefig(VFIG / name, bbox_inches="tight"); plt.close(fig); print("已存", name)

# 圖 12：扣成本淨值曲線（2022 初＝1），標出 holdout／事後評估起點與前瞻起點
fig, ax = plt.subplots(figsize=(10, 4.6))
for s, (c, ls, lw, lab) in STY.items():
    v = NAVS[(V, s)].nav / CAPITAL; p = NAVS[(P, s)].nav / NAVS[(P, s)].nav.iloc[0] * v.iloc[-1]  # 事後評估接在驗證期末端
    ax.plot(pd.concat([v, p]), color=c, ls=ls, lw=lw, label=lab)
t0 = pd.Timestamp(POST[0]); ax.axvspan(t0, pd.Timestamp(POST[1]), color="#f3f0e6", zorder=0)
ax.axvline(t0, color="#8a6d1e", lw=1.2); ax.text(t0, ax.get_ylim()[1] * 0.97, " Holdout 期間起點（2025-01）\n v1 於 2026-11-12 只跑一次；\n 此段 V7 為事後評估", fontsize=8, va="top", color="#8a6d1e")
ax.text(pd.Timestamp("2022-02-01"), ax.get_ylim()[1] * 0.97, "驗證期 2022–2024", fontsize=8, va="top", color=GREY)
ax.annotate("前瞻測試：2026-12-08 起\n（12/4 凍結，見 paper_v7/）", xy=(pd.Timestamp(POST[1]), ax.get_ylim()[0] + 0.05), fontsize=8, ha="right", color=BLUE)
ax.set_ylabel("淨值（扣成本，2022 年初＝1）"); ax.legend(loc="upper left", bbox_to_anchor=(0, 0.82), fontsize=8, frameon=False)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7))); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.set_title("扣成本淨值：驗證期接事後評估（holdout 期間以底色標示）", loc="left", fontsize=11); save(fig, "v7_fig12_equity_holdout_marked.png")

# 圖 13：滾動 IC（26 週）與滾動 Sharpe（126 個交易日）
fig, axes = plt.subplots(2, 1, figsize=(10, 6.4))
wi = weekly_ic[weekly_ic.期間 != "校準年 2021"]
for cfg, c, lab in ((PRIMARY, BLUE, "Lasso（主模型）"), ("hv", GREY, "HV20（非 ML）")):
    g = wi[wi.config == cfg].set_index("date").ic.sort_index(); axes[0].plot(g.rolling(26, min_periods=13).mean(), color=c, lw=1.6 if c == BLUE else 1.2, label=lab)
axes[0].set_ylabel("26 週滾動平均 IC"); axes[0].legend(fontsize=8, frameon=False, loc="lower right"); axes[0].set_title("滾動 IC：預測排序與實際波動排序的相關", loc="left", fontsize=11)
for s in ("B", "A"):
    c, ls, lw, lab = STY[s]; ex = pd.concat([excess(NAVS[(V, s)].nav), excess(NAVS[(P, s)].nav)])
    axes[1].plot(ex.rolling(126, min_periods=100).mean() / ex.rolling(126, min_periods=100).std() * np.sqrt(252), color=c, lw=lw, label=lab)
axes[1].axhline(0, color="#999999", lw=0.8); axes[1].set_ylabel("126 日滾動 Sharpe"); axes[1].legend(fontsize=8, frameon=False, loc="upper left")
axes[1].set_title("滾動 Sharpe（扣成本）", loc="left", fontsize=11)
for ax in axes:
    ax.axvline(t0, color="#8a6d1e", lw=1); ax.axvspan(t0, pd.Timestamp(POST[1]), color="#f3f0e6", zorder=0)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7))); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
save(fig, "v7_fig13_rolling_ic_sharpe.png")

# 圖 14：成本前 vs 扣成本 Sharpe（成本倍數掃描）與損益兩平成本
CS = pd.DataFrame(cs); fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, per in zip(axes, (V, P)):
    for s in ("B", "A", "等權重15"):
        c, ls, lw, lab = STY[s]; g = CS[(CS.期間 == per) & (CS.策略 == s)]
        ax.plot(g["來回成本 bps"], g.Sharpe, color=c, ls=ls, lw=lw, marker="o", ms=3, label=lab)
        b = BE[(BE.期間 == per) & (BE.策略 == s)].iloc[0]
        if not np.isnan(b["損益兩平來回成本 bps"]) and b["損益兩平來回成本 bps"] <= g["來回成本 bps"].max():
            ax.plot(b["損益兩平來回成本 bps"], 0, marker="x", color=c, ms=8)
    ax.axvline(0, color="#999999", lw=0.8); ax.axvline(RT_BPS, color="#8a6d1e", lw=1, ls="--"); ax.axhline(0, color="#999999", lw=0.8)
    ax.text(RT_BPS, ax.get_ylim()[1], f" 實際成本\n {RT_BPS:.1f} bps", fontsize=8, va="top", color="#8a6d1e")
    note = "\n".join(f"　{s if s != '等權重15' else '15 檔等權重'}：{('無（成本前已為負）' if np.isnan(r['損益兩平來回成本 bps']) else f'{r['損益兩平來回成本 bps']:.0f} bps')}"
                     for s, r in BE[BE.期間 == per].set_index("策略").iterrows())
    ax.set_title(f"{per}", loc="left", fontsize=10)
    ax.text(0.98, 0.04 if per == P else 0.96, "損益兩平來回成本\n" + note, transform=ax.transAxes, ha="right", va="bottom" if per == P else "top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="#dddddd"))   # 損益兩平成本放在圖內的小方框
    ax.set_xlabel("來回交易成本（bps；0＝成本前）"); ax.set_ylabel("年化 Sharpe")
axes[0].legend(fontsize=8, frameon=False, loc="lower left"); save(fig, "v7_fig14_gross_net_sharpe.png")

# 圖 15：實際部署模型（12/4 凍結的 Lasso）的特徵貢獻＝標準化係數
fzp = ROOT / "paper_v7" / "freeze.json"                     # 前瞻測試用的凍結模型（訓練至 2024-12-31）
fz = json.load(open(fzp if fzp.exists() else ROOT / "outputs" / "v7" / "paper" / "freeze.json", encoding="utf-8"))  # 沒有前瞻日誌時用副本
coef = pd.Series(fz["fit"]["coefficients"], index=fz["features"]).sort_values()
fig, ax = plt.subplots(figsize=(8, 5.2))
ax.barh(coef.index, coef.values, color=[BLUE if v > 0 else (GREY if v < 0 else LIGHT) for v in coef.values])
for i, (f_, v) in enumerate(coef.items()):
    if v == 0: ax.text(0, i, "  Lasso 設為 0（未使用）", va="center", fontsize=7, color="#888888")
ax.axvline(0, color="#999999", lw=0.8); ax.set_xlabel("標準化係數（特徵增加 1 個標準差，預測年化波動的變化）")
ax.set_title(f"部署模型的特徵貢獻：Lasso（α_frac 0.1），訓練至 2024-12-31，{(coef != 0).sum()}／{len(coef)} 項非零", loc="left", fontsize=10)
save(fig, "v7_fig15_feature_attribution.png")
pd.DataFrame({"feature": coef.index, "standardized_coefficient": coef.values}).to_csv(OUT / "feature_attribution_lasso.csv", index=False)
