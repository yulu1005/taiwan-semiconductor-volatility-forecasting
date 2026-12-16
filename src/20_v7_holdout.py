# 20_v7_holdout.py — V7 的 holdout（依教授指示的第 2、3 部分；規則見 holdout_v7/preregistration.md）
#   第 2 部分：2026-11-04 至 2026-12-02（V7 沒看過的新資料）
#   第 3 部分：2025-01-01 至 2026-12-02（原本的 holdout 期間＋新的 holdout，同一次連續回測）
#   第 1 部分（v1 在 2026-11-12 的 holdout）不重跑，報告只引用當時結果。
# 用法：
#   python src/20_v7_holdout.py --dry-run   先測試：只用 2026-10-30 以前（已看過）的資料，結果必須和 07 的事後評估一致
#   python src/20_v7_holdout.py             正式執行（只能一次；成功後寫入 holdout_v7/HOLDOUT_V7_USED.txt，之後拒絕再執行）
# 只讀取凍結的模型與規則，不改任何凍結檔案、不寫研究帳本。
import argparse, json                                        # 載入：讀參數、讀寫 JSON
from datetime import datetime, timedelta, timezone           # 載入：記錄執行時間（台北時間）
from hashlib import sha256                                   # 載入：計算檔案指紋
import numpy as np, pandas as pd                             # 載入：數值、表格
from common import CFG, PROC, ROOT, VTAB, nw_mean_ci         # 載入：設定、路徑、Newey–West 區間
from models import FLOOR, load                               # 載入：合格樣本、預測下限
from model2_v7 import window_correlation, allocate           # 載入：V7 的相關矩陣與配置（凍結檔案，只呼叫）
from model2_execution import execute_plan                    # 載入：V7 的成交引擎（凍結檔案，只呼叫）
from model2_historical_rate import deposit_rate              # 載入：臺銀定存利率

ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); DRY = ap.parse_args().dry_run  # 讀取參數
HD = ROOT / "holdout_v7"; PREREG = HD / "preregistration.md"; GUARD = HD / "HOLDOUT_V7_USED.txt"  # 檔案位置
FREEZE = ROOT / "paper_v7" / "freeze.json"; RULESF = VTAB / "model2" / "frozen_rules.json"  # 凍結的模型與規則
if not PREREG.exists(): raise SystemExit("找不到事先登記檔 holdout_v7/preregistration.md，不能執行。")
if DRY:                                                      # 測試模式：只用已看過的資料
    P3, P2, OUT = ("2025-01-01", "2026-10-30"), ("2026-10-01", "2026-10-30"), HD / "dry_run"
else:                                                        # 正式模式：依事先登記的期間
    if GUARD.exists(): raise SystemExit(f"V7 holdout 已執行過（{GUARD.read_text(encoding='utf-8').splitlines()[0]}），不能再執行。")
    P3, P2, OUT = ("2025-01-01", "2026-12-02"), ("2026-11-04", "2026-12-02"), HD / "results"
OUT.mkdir(parents=True, exist_ok=True)
FZ = json.loads(FREEZE.read_text(encoding="utf-8")); RULES = json.loads(RULESF.read_text(encoding="utf-8"))
L, TARGET, ALPHA = RULES["window"], RULES["sigma_target"], RULES["alpha"]  # 20 日、20.94%、0
CAPITAL = 3e8; COST = dict(comm=0.001425, tax=0.003, slip=0.0005); STOCKS = CFG["universe"]["stocks"]

# ---------- 1. 資料 ----------
df = load()                                                  # 合格樣本（含特徵、標籤 y、label_end）
panel = pd.read_parquet(PROC / "panel.parquet")
cal = pd.DatetimeIndex(sorted(panel[(panel.sid == "0050") & panel.valid].date.unique()))  # 交易日曆
if cal.max() < pd.Timestamp(P3[1]): raise SystemExit(f"資料只到 {cal.max().date()}，請先更新資料到 {P3[1]} 以後。")
O = panel[panel.valid].pivot(index="date", columns="sid", values="aopen").reindex(cal)   # 還原開盤價
Cl = panel[panel.valid].pivot(index="date", columns="sid", values="aclose").reindex(cal)  # 還原收盤價
RO = np.log(O / O.shift(1))                                  # 開盤到開盤日報酬
ADV = panel.assign(amt=panel.amount.where(panel.valid)).sort_values(["sid", "date"]).groupby("sid").amt.transform(lambda x: x.rolling(20, min_periods=15).mean())
ADV = pd.Series(ADV.values, index=pd.MultiIndex.from_frame(panel.loc[ADV.index, ["date", "sid"]])).to_dict()

# ---------- 2. Model 1 預測：凍結的 Lasso（訓練至 2024-12-31，與 2025–2026 事後評估同一個模型） ----------
dec = df[df.is_decision_wk.fillna(False).astype(bool)].copy()  # 每週決策日的列
fit, feats = FZ["fit"], FZ["features"]
x = dec[feats].to_numpy(float); x = np.where(np.isnan(x), fit["med"], x)  # 缺值補訓練期中位數
dec["ml_frozen"] = np.maximum((np.clip(x, fit["lo"], fit["hi"]) - fit["mu"]) / fit["sd"] @ fit["coefficients"] + fit["intercept"], FLOOR)
ML07 = pd.read_parquet(PROC / "model2_sigma_ml_v7.parquet")  # 07 存下的預測（2024 年由 fold3 模型、2025 起由訓練至 2024 的模型）
dec = dec.merge(ML07, on=["date", "sid"], how="left")
chk = dec[(dec.date >= "2025-01-01") & dec.ml.notna() & dec.garch_oo5.notna()]
gap = float((chk.ml - chk.ml_frozen).abs().max())           # 同一個模型：2025 年起兩者應一致
assert gap < 1e-3, f"凍結模型與 07 的預測不一致（最大差 {gap}）"
dec["ml"] = np.where(dec.date >= "2025-01-01", dec.ml_frozen, dec.ml)  # 2025 起一律用凍結模型（含 11–12 月）
DECS = sorted(dec.date.unique())

def universe(t):                                             # 定義：決策日 t 的可交易名單（與 07 相同）
    x = dec[(dec.date == t) & dec.tradable.fillna(False).astype(bool) & dec.rv20.notna() & dec.garch_oo5.notna()]
    return x[x.ml.notna()].sort_values("sid")

def plan_for(src):                                           # 定義：2024 年起每週的目標權重
    out = []
    for t in DECS:
        if t.year < 2024 or t > pd.Timestamp(P3[1]): continue
        x = universe(t)
        if len(x) == 0: continue
        sids = list(x.sid)
        if src == "ew":                                      # 15 檔等權重：每檔 1/15，其餘現金
            w = np.full(len(sids), 1 / len(STOCKS)); q = np.full(len(sids), 1 / len(sids))
            out.append(dict(date=t, sids=sids, w=w, a=w.sum(), sigma_p=np.nan, method="equal weight", exception=False, rc=q, b=q, lam=0, est_fail=False)); continue
        sig = (x.ml if src == "ml" else x.rv20).values.astype(float)  # B 用 Model 1，A 用 HV20
        i = cal.get_loc(t); R, lam, nobs, ev, fail = window_correlation(RO.iloc[max(0, i - L + 1): i + 1][sids], L)
        out.append(dict(date=t, sids=sids, lam=lam, est_fail=fail, **allocate(sig, R, ALPHA, TARGET)))
    return out

def run(plan, k=1.0):                                        # 定義：從 2025-01-01 連續回測到 P3 終點；k＝成本倍數
    return execute_plan(plan, cal, O, Cl, ADV, P3[0], P3[1], capital=CAPITAL, deposit_rate=deposit_rate,
                        slip=COST["slip"] * k, comm=COST["comm"] * k, tax=COST["tax"] * k)

def daily(nav, s, e):                                        # 定義：期間 [s, e] 的每日報酬與超額報酬
    r = nav.pct_change(); d = nav.index.to_series().diff().dt.days
    m = (nav.index >= pd.Timestamp(s)) & (nav.index <= pd.Timestamp(e))
    r, d = r[m].dropna(), d[m].reindex(r[m].dropna().index)
    return r, r - pd.Series([deposit_rate(t) for t in r.index], index=r.index) * d / 365

def metrics(nav, expo, wk, s, e):                            # 定義：期間指標（都用策略報酬計算）
    r, ex = daily(nav, s, e); n = len(ex)
    sd = ex.mean() / ex.std(); se = np.sqrt((1 + sd ** 2 / 2) / n)      # Lo (2002)
    i0 = nav.index.get_indexer([r.index[0]])[0]; path = nav.iloc[i0 - 1: nav.index.get_loc(r.index[-1]) + 1]  # 含期初前一天的淨值
    tv = wk[(wk.exec >= pd.Timestamp(s)) & (wk.exec <= pd.Timestamp(e))].turnover.sum() if len(wk) else 0.0
    return {"天數": n, "Sharpe": sd * np.sqrt(252), "Sharpe 下界": (sd - 1.96 * se) * np.sqrt(252), "Sharpe 上界": (sd + 1.96 * se) * np.sqrt(252),
            "期間報酬": float(np.prod(1 + r) - 1), "年化報酬": float(np.prod(1 + r) ** (252 / n) - 1), "年化波動": r.std() * np.sqrt(252),
            "最大回撤": float((path / path.cummax() - 1).min()), "平均股票曝險": float(expo[r.index].mean()),
            "年化換手率": tv / path.mean() / (n / 252)}

# ---------- 3. 連續回測（成本 1 倍與 0 倍） ----------
PLANS = {"B": plan_for("ml"), "A": plan_for("hv"), "等權重15": plan_for("ew")}
RUN = {s: run(p) for s, p in PLANS.items()}; GROSS = {s: run(p, 0.0) for s, p in PLANS.items()}
c50 = Cl["0050"][(cal >= pd.Timestamp(P3[0]) - pd.Timedelta(days=10)) & (cal <= pd.Timestamp(P3[1]))].dropna()  # 0050 買進持有
NAV50 = c50 / c50[c50.index >= P3[0]].iloc[0] * CAPITAL
PARTS = {"第 3 部分（原本＋新 holdout）": P3, "第 2 部分（新 holdout）": P2}
rows = []
for part, (s, e) in PARTS.items():
    for st in ("B", "A", "等權重15"):
        N, T, Wk = RUN[st]; g = metrics(GROSS[st][0].nav, GROSS[st][0].expo, GROSS[st][2], s, e)
        rows.append({"部分": part, "策略": st, **metrics(N.nav, N.expo, Wk, s, e), "成本前 Sharpe": g["Sharpe"]})
    rows.append({"部分": part, "策略": "0050", **metrics(NAV50, pd.Series(1.0, index=NAV50.index), pd.DataFrame(columns=["exec", "turnover"]), s, e), "成本前 Sharpe": np.nan})
PM = pd.DataFrame(rows)
if DRY:                                                      # 測試：第 3 部分（2025-01～2026-10）必須等於 07 的事後評估
    ref = pd.read_csv(VTAB / "model2" / "backtest_A_to_D.csv"); ref = ref[ref.期間.str.contains("2025")].set_index("策略").Sharpe
    got = PM[PM.部分.str.startswith("第 3")].set_index("策略").Sharpe
    d = max(abs(got[s] - ref[s]) for s in ("A", "B")); print(f"dry-run 與 07 事後評估的 Sharpe 最大差距：{d:.6f}")
    assert d < 1e-3, "dry-run 與 07 不一致，程式有問題，請勿正式執行"

# ---------- 4. 主要比較：B − A 每日報酬差（Newey–West） ----------
cmp = []
for part, (s, e) in PARTS.items():
    for lab, R_ in (("扣成本", RUN), ("成本前", GROSS)):
        diff = daily(R_["B"][0].nav, s, e)[0] - daily(R_["A"][0].nav, s, e)[0]
        m, lo, hi, se = nw_mean_ci(diff.values)
        cmp.append({"部分": part, "成本": lab, "天數": len(diff), "B−A 年化": m * 252, "下界": lo * 252, "上界": hi * 252})
CMP = pd.DataFrame(cmp)
net = CMP[(CMP.部分.str.startswith("第 2")) & (CMP.成本 == "扣成本")].iloc[0]; gro = CMP[(CMP.部分.str.startswith("第 2")) & (CMP.成本 == "成本前")].iloc[0]
VERDICT = "holds" if net.下界 > 0 else ("flips sign" if net.上界 < 0 else "never resolves")  # 事先登記的歸類規則
NOTE = "survives only before costs" if (gro.下界 > 0 or gro.上界 < 0) and net.下界 <= 0 <= net.上界 else ""

# ---------- 5. Model 1 預測準確度（Lasso 對 HV20） ----------
m1 = []
for part, (s, e) in PARTS.items():
    t = pd.concat([universe(d_) for d_ in DECS if pd.Timestamp(s) <= d_ <= pd.Timestamp(e)] or [pd.DataFrame(columns=dec.columns)])
    t = t[t.y.notna() & (pd.to_datetime(t.label_end) <= pd.Timestamp(e))]  # 標籤在期間終點前結束的週
    for name, col in (("Lasso（B）", "ml"), ("HV20（A）", "rv20")):
        q = (t.y / t[col]) ** 2; ql = float((q - np.log(q) - 1).mean())
        ic = t.groupby("date").apply(lambda g: g[col].rank().corr(g.y.rank()) if len(g) >= 5 else np.nan, include_groups=False).dropna()
        mi, lo, hi, _ = nw_mean_ci(ic.values) if len(ic) >= 2 else (float(ic.mean()) if len(ic) else np.nan, np.nan, np.nan, np.nan)
        m1.append({"部分": part, "模型": name, "週數": len(ic), "股票週數": len(t), "QLIKE": ql, "IC": mi, "IC 下界": lo, "IC 上界": hi,
                   "決策日": ", ".join(sorted({str(x.date()) for x in pd.to_datetime(t.date.unique())})) if part.startswith("第 2") else ""})
M1 = pd.DataFrame(m1)

# ---------- 6. 存檔與執行紀錄 ----------
def md(t):                                                   # 定義：表格轉成 Markdown（不需要額外套件）
    t = t.round(4).astype(object).where(t.notna(), "")
    return "\n".join(["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)] + ["| " + " | ".join(map(str, r)) + " |" for r in t.values])
PM.round(4).to_csv(OUT / "portfolio_metrics.csv", index=False, encoding="utf-8-sig")
CMP.round(4).to_csv(OUT / "b_minus_a.csv", index=False, encoding="utf-8-sig")
M1.round(4).to_csv(OUT / "model1_accuracy.csv", index=False, encoding="utf-8-sig")
navs = pd.DataFrame({s: RUN[s][0].nav for s in RUN}).assign(**{"0050": NAV50}); navs.to_csv(OUT / "nav_2025_to_end.csv")
manifest = json.loads((ROOT / "data" / "raw" / "manifest.json").read_text(encoding="utf-8"))
now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
summary = [f"# V7 holdout 結果（{'dry-run，只用已看過的資料' if DRY else '正式執行，只執行一次'}）", "",
           f"- 執行時間：{now}；資料快照：{manifest.get('downloaded_at')}；凍結模型與 07 預測最大差：{gap:.2e}",
           f"- 第 2 部分歸類（事先登記規則）：**{VERDICT}**" + (f"（{NOTE}）" if NOTE else ""), "",
           "## 組合", "", md(PM), "", "## B − A 每日報酬差（年化，Newey–West 95%）", "",
           md(CMP), "", "## Model 1 預測準確度", "", md(M1), ""]
(OUT / "summary.md").write_text("\n".join(summary), encoding="utf-8")
if not DRY:                                                  # 正式執行成功：寫入使用紀錄，之後拒絕再執行
    h = lambda p: sha256(p.read_bytes()).hexdigest()
    GUARD.write_text(f"V7 holdout executed once at {now}\npreregistration.md sha256 {h(PREREG)}\nfreeze.json sha256 {h(FREEZE)}\n"
                     f"frozen_rules.json sha256 {h(RULESF)}\ndata snapshot {manifest.get('downloaded_at')}\nverdict (part 2) {VERDICT} {NOTE}\n", encoding="utf-8")
print("\n".join(summary))
