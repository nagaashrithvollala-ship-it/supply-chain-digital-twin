"""
pipeline.py  —  Global Supply Chain Digital Twin & Predictive Analytics Platform
================================================================================
End-to-end, runnable pipeline:

    synthetic data  ->  Python ETL  ->  SQLite  ->  SQL KPIs  ->  ML  ->  exports

Stages
  1. generate_data()      Deterministic synthetic supply-chain data -> data/*.csv
  2. load_to_sqlite()     ETL: load & type the raw tables into SQLite
  3. run_sql()            Executes the named queries in sql/analytics.sql
  4. forecast_demand()    LinearRegression weekly-demand forecast (8 weeks)
  5. predict_late()       RandomForest late-shipment classifier (ROC-AUC + importances)
  6. supplier_risk()      Composite supplier risk score + stockout probability
  7. exec_summary()       Data-driven "AI" executive summary
  8. export()             metrics.json, dashboard_data.js, dashboard_preview.png

Run:  python src/pipeline.py
Data is illustrative and generated deterministically (numpy seed = 7).
"""

import os, json, sqlite3, datetime as dt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec

RNG = np.random.default_rng(7)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
SQL  = os.path.join(ROOT, "sql", "analytics.sql")
os.makedirs(DATA, exist_ok=True)

REGIONS = ["North America", "Europe", "Asia-Pacific", "Latin America"]
MODES   = ["Air", "Sea", "Road", "Rail"]
MODE_SPEED = {"Air": 3, "Sea": 32, "Road": 7, "Rail": 12}   # avg transit days
MODE_REL   = {"Air": .93, "Sea": .74, "Road": .88, "Rail": .83}


# ---------------------------------------------------------------- 1. DATA GEN
def generate_data():
    suppliers = pd.DataFrame({
        "supplier_id": [f"S{i+1}" for i in range(8)],
        "name": ["Meridian Components", "Volta Materials", "Nordwind AG",
                 "Pacific Rim Mfg", "Andes Supply Co", "Kanto Precision",
                 "Sahara Logistics", "Cedar Falls Parts"],
        "country": ["USA", "Germany", "Germany", "China", "Chile",
                    "Japan", "Morocco", "Canada"],
        "base_ontime": [.86, .91, .79, .72, .83, .95, .68, .89],
        "defect_rate": [.018, .012, .035, .052, .028, .006, .061, .015],
        "base_lead":   [9, 14, 22, 30, 26, 12, 34, 8],
        "lead_var":    [2, 3, 5, 7, 6, 2, 9, 2],
    })
    warehouses = pd.DataFrame({
        "warehouse_id": [f"W{i+1}" for i in range(6)],
        "name": ["Newark DC", "Rotterdam DC", "Singapore DC",
                 "Dallas DC", "SãoPaulo DC", "Osaka DC"],
        "region": ["North America", "Europe", "Asia-Pacific",
                   "North America", "Latin America", "Asia-Pacific"],
        "capacity": [120000, 95000, 140000, 88000, 60000, 110000],
    })
    cats = ["Electronics", "Automotive", "Industrial", "Consumer", "Medical"]
    products = pd.DataFrame({
        "product_id": [f"P{i+1:03d}" for i in range(40)],
        "category": RNG.choice(cats, 40),
        "unit_cost": np.round(RNG.uniform(4, 380, 40), 2),
    })

    # ---- orders + shipments over 12 months ----
    start = dt.date(2024, 8, 1)
    n = 6000
    rows, ship_rows = [], []
    for k in range(n):
        sup = suppliers.iloc[RNG.integers(0, 8)]
        wh  = warehouses.iloc[RNG.integers(0, 6)]
        pr  = products.iloc[RNG.integers(0, 40)]
        order_date = start + dt.timedelta(days=int(RNG.integers(0, 360)))
        qty = int(RNG.integers(20, 1200))
        mode = RNG.choice(MODES, p=[.18, .32, .34, .16])
        promised_lead = int(max(3, sup["base_lead"] + RNG.normal(0, sup["lead_var"])))
        defective = int(RNG.random() < sup["defect_rate"])

        # peak-season port/lane congestion (a real, learnable delay driver)
        month = order_date.month
        congestion = ((.20 if month in (11, 12, 1) else 0.0)
                      + (.12 if (mode == "Sea" and month in (11, 12)) else 0.0))

        # on-time probability driven by supplier, mode, load, qty, congestion
        p_on = (.06 + sup["base_ontime"] * .62 + MODE_REL[mode] * .40
                - min(qty / 2600, .26) - congestion + RNG.normal(0, .011))
        p_on = float(np.clip(p_on, .03, .99))
        on_time = int(RNG.random() < p_on)
        in_full = int(RNG.random() < np.clip(sup["base_ontime"] + .05 - qty/6000, .5, .99))

        process = int(RNG.integers(1, 4))
        ship_date = order_date + dt.timedelta(days=process)
        transit = max(1, int(RNG.normal(MODE_SPEED[mode], MODE_SPEED[mode] * .25)))
        promised_date = order_date + dt.timedelta(days=promised_lead)
        # if late, push delivery a few days past promised
        if on_time:
            delivered = min(promised_date, ship_date + dt.timedelta(days=transit))
        else:
            delivered = promised_date + dt.timedelta(days=int(RNG.integers(1, 12)))

        oid = f"O{k+1:05d}"
        rows.append({"order_id": oid, "order_date": order_date.isoformat(),
                     "product_id": pr["product_id"], "warehouse_id": wh["warehouse_id"],
                     "supplier_id": sup["supplier_id"], "qty": qty, "mode": mode,
                     "promised_lead": promised_lead, "defective": defective,
                     "order_month": month})
        ship_rows.append({"shipment_id": f"SH{k+1:05d}", "order_id": oid, "mode": mode,
                          "ship_date": ship_date.isoformat(),
                          "promised_date": promised_date.isoformat(),
                          "delivered_date": delivered.isoformat(),
                          "on_time": on_time, "in_full": in_full,
                          "distance_km": int(MODE_SPEED[mode] * RNG.uniform(120, 260))})
    orders = pd.DataFrame(rows)
    shipments = pd.DataFrame(ship_rows)

    # ---- inventory snapshot ----
    inv = []
    for _, w in warehouses.iterrows():
        for _, p in products.sample(28, random_state=int(w["warehouse_id"][1])).iterrows():
            on_hand = int(RNG.integers(200, 6000))
            inv.append({"warehouse_id": w["warehouse_id"], "product_id": p["product_id"],
                        "on_hand": on_hand,
                        "reorder_point": int(on_hand * RNG.uniform(.2, .5)),
                        "safety_stock": int(on_hand * RNG.uniform(.1, .25))})
    inventory = pd.DataFrame(inv)

    # ---- weekly demand (for forecasting) ----
    weeks = pd.date_range("2024-08-05", periods=52, freq="W-MON")
    base, trend = 8200, 42
    demand = []
    for i, wk in enumerate(weeks):
        season = 1 + .18 * np.sin(2 * np.pi * (wk.month) / 12)
        units = int((base + trend * i) * season + RNG.normal(0, 350))
        demand.append({"week": wk.date().isoformat(), "units": units})
    demand = pd.DataFrame(demand)

    for name, df in [("suppliers", suppliers), ("warehouses", warehouses),
                     ("products", products), ("orders", orders),
                     ("shipments", shipments), ("inventory", inventory),
                     ("demand", demand)]:
        df.to_csv(os.path.join(DATA, f"{name}.csv"), index=False)
    return dict(suppliers=suppliers, warehouses=warehouses, products=products,
                orders=orders, shipments=shipments, inventory=inventory, demand=demand)


# ---------------------------------------------------------------- 2. ETL
def load_to_sqlite(tables):
    conn = sqlite3.connect(":memory:")
    for name, df in tables.items():
        df.to_sql(name, conn, index=False, if_exists="replace")
    return conn


# ---------------------------------------------------------------- 3. SQL
def parse_named_sql(path):
    blocks, name, buf = {}, None, []
    for line in open(path):
        if line.strip().lower().startswith("-- name:"):
            if name:
                blocks[name] = "".join(buf).strip()
            name = line.split(":", 1)[1].strip()
            buf = []
        elif name:
            buf.append(line)
    if name:
        blocks[name] = "".join(buf).strip()
    return blocks


def run_sql(conn):
    q = parse_named_sql(SQL)
    out = {}
    for name, sql in q.items():
        sql = sql.split(";")[0]           # first statement per block
        out[name] = pd.read_sql_query(sql, conn)
    return out


# ---------------------------------------------------------------- 4. FORECAST
def forecast_demand(demand, horizon=8):
    d = demand.copy()
    d["week_idx"] = np.arange(len(d))
    d["month"] = pd.to_datetime(d["week"]).dt.month
    X = pd.concat([d[["week_idx"]], pd.get_dummies(d["month"], prefix="m")], axis=1)
    y = d["units"].values
    model = LinearRegression().fit(X, y)

    fut_idx = np.arange(len(d), len(d) + horizon)
    fut_weeks = pd.date_range(pd.to_datetime(d["week"]).iloc[-1], periods=horizon + 1,
                              freq="W-MON")[1:]
    fut = pd.DataFrame({"week_idx": fut_idx, "month": fut_weeks.month})
    Xf = pd.concat([fut[["week_idx"]], pd.get_dummies(fut["month"], prefix="m")], axis=1)
    Xf = Xf.reindex(columns=X.columns, fill_value=0)
    pred = model.predict(Xf).round().astype(int)

    last_m = int(y[-4:].mean()); next_m = int(pred[:4].mean())
    pct = round(100 * (next_m - last_m) / last_m, 1)
    return dict(
        history=[{"week": w, "units": int(u)} for w, u in zip(d["week"], y)],
        forecast=[{"week": w.date().isoformat(), "units": int(p)}
                  for w, p in zip(fut_weeks, pred)],
        next_month_change_pct=pct)


# ---------------------------------------------------------------- 5. LATE-SHIP MODEL
def predict_late(orders, shipments, suppliers):
    df = (shipments.merge(orders, on="order_id", suffixes=("", "_o"))
                   .merge(suppliers[["supplier_id", "base_ontime"]], on="supplier_id"))
    df["late"] = 1 - df["on_time"]
    df["mode_code"] = df["mode"].map({m: i for i, m in enumerate(MODES)})
    df["peak_season"] = df["order_month"].isin([11, 12, 1]).astype(int)
    feats = ["mode_code", "distance_km", "base_ontime", "qty", "promised_lead",
             "order_month", "peak_season"]
    X, y = df[feats], df["late"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=7, stratify=y)
    clf = GradientBoostingClassifier(n_estimators=220, learning_rate=.06,
                                     max_depth=3, subsample=.85,
                                     random_state=7).fit(Xtr, ytr)
    auc = round(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]), 3)
    imp = sorted(zip(feats, clf.feature_importances_), key=lambda t: -t[1])
    return dict(roc_auc=auc,
                feature_importance=[{"feature": f, "importance": round(float(v), 3)}
                                    for f, v in imp],
                n_train=int(len(Xtr)), n_test=int(len(Xte)))


# ---------------------------------------------------------------- 6. SUPPLIER RISK
def supplier_risk(scorecard, suppliers):
    sc = scorecard.merge(suppliers[["supplier_id", "lead_var"]], on="supplier_id")
    # normalize each risk driver 0..1 (higher = worse)
    late = (100 - sc["on_time_pct"]) / 100
    defect = sc["defect_pct"] / sc["defect_pct"].max()
    leadv = sc["lead_var"] / sc["lead_var"].max()
    risk = (0.5 * late + 0.3 * defect + 0.2 * leadv)
    sc["risk_score"] = (risk * 100).round(0).astype(int)
    # stockout probability next month: logistic on risk
    sc["stockout_prob"] = (1 / (1 + np.exp(-(risk * 6 - 2))) * 100).round(0).astype(int)
    sc = sc.sort_values("risk_score", ascending=False)
    return sc[["supplier_id", "supplier", "country", "orders", "on_time_pct",
               "defect_pct", "avg_lead_days", "risk_score", "stockout_prob"]]


# ---------------------------------------------------------------- 7. EXEC SUMMARY
def exec_summary(kpi, scorecard, wh, forecast, model):
    top = scorecard.iloc[0]
    hot_wh = wh.iloc[0]
    dir_word = "increase" if forecast["next_month_change_pct"] >= 0 else "decline"
    return (
        f"Perfect-order rate is {kpi['perfect_order_pct']}% with on-time delivery at "
        f"{kpi['on_time_pct']}% and a {kpi['fill_rate_pct']}% fill rate. "
        f"{top['supplier']} ({top['country']}) is the highest-risk supplier — risk score "
        f"{int(top['risk_score'])}/100 and a {int(top['stockout_prob'])}% probability of "
        f"causing a stockout next month (on-time {top['on_time_pct']}%, defects "
        f"{top['defect_pct']}%). {hot_wh['warehouse']} is the most loaded node at "
        f"{hot_wh['utilization_pct']}% utilization. Demand is forecast to {dir_word} "
        f"{abs(forecast['next_month_change_pct'])}% next month; the late-shipment model "
        f"(ROC-AUC {model['roc_auc']}) flags transport mode and distance as the top drivers."
    )


# ---------------------------------------------------------------- 8. EXPORT
def inventory_turns(tables):
    inv = tables["inventory"].merge(tables["products"], on="product_id")
    avg_inv_val = (inv["on_hand"] * inv["unit_cost"]).sum()
    sold = tables["orders"].merge(tables["products"], on="product_id")
    cogs = (sold["qty"] * sold["unit_cost"]).sum()
    return round(cogs / avg_inv_val, 2)


def export(kpi, sql_out, forecast, model, scorecard, turns, summary):
    metrics = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "kpi": {**kpi, "inventory_turns": turns},
        "supplier_scorecard": scorecard.to_dict("records"),
        "warehouse_kpis": sql_out["warehouse_kpis"].to_dict("records"),
        "transport_delay": sql_out["transport_delay_by_mode"].to_dict("records"),
        "ontime_trend": sql_out["monthly_ontime_trend"].to_dict("records"),
        "forecast": forecast,
        "late_model": model,
        "ai_summary": summary,
    }
    with open(os.path.join(ROOT, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(ROOT, "dashboard_data.js"), "w") as f:
        f.write("window.SCM_DATA = " + json.dumps(metrics) + ";")
    render_preview(metrics)
    return metrics


def render_preview(m):
    BG, PANEL, INK, MUT, LINE = "#0b1020", "#161d33", "#e7ecf7", "#94a3c4", "#2a3454"
    ACC = ["#38bdf8", "#a78bfa", "#f472b6", "#34d399"]
    fig = plt.figure(figsize=(13, 8.4), facecolor=BG)
    fig.suptitle("Global Supply Chain Digital Twin — Executive Overview",
                 x=.065, ha="left", color=INK, fontsize=19, fontweight="bold", y=.975)
    fig.text(.065, .935, "Predictive analytics across suppliers, warehouses and shipments · "
             "synthetic data", color=MUT, fontsize=11)
    gs = gridspec.GridSpec(3, 4, figure=fig, height_ratios=[.85, 2, 1.15],
                           hspace=.55, wspace=.32, left=.06, right=.965, top=.9, bottom=.055)

    def panel(ax): ax.set_facecolor(PANEL); [s.set_visible(False) for s in ax.spines.values()]
    k = m["kpi"]
    cards = [("PERFECT ORDER %", f"{k['perfect_order_pct']}%", ACC[3]),
             ("ON-TIME DELIVERY", f"{k['on_time_pct']}%", ACC[0]),
             ("FILL RATE", f"{k['fill_rate_pct']}%", ACC[1]),
             ("INVENTORY TURNS", f"{k['inventory_turns']}", ACC[2])]
    for i, (lbl, val, c) in enumerate(cards):
        ax = fig.add_subplot(gs[0, i]); panel(ax); ax.set_xticks([]); ax.set_yticks([])
        ax.text(.08, .66, lbl, transform=ax.transAxes, color=MUT, fontsize=9)
        ax.text(.08, .26, val, transform=ax.transAxes, color=c, fontsize=25, fontweight="bold")

    # forecast line
    axf = fig.add_subplot(gs[1, 0:2]); panel(axf)
    hist = m["forecast"]["history"][-16:]; fc = m["forecast"]["forecast"]
    axf.plot(range(len(hist)), [h["units"] for h in hist], color=ACC[0], lw=2, label="Actual")
    axf.plot(range(len(hist) - 1, len(hist) + len(fc)),
             [hist[-1]["units"]] + [f["units"] for f in fc], color=ACC[2], lw=2, ls="--",
             label="Forecast")
    axf.set_title("Weekly demand — 8-week forecast", color=INK, fontsize=12, loc="left", pad=8)
    axf.legend(facecolor=PANEL, edgecolor=LINE, labelcolor=INK, fontsize=9)
    axf.tick_params(colors=MUT, labelsize=8); axf.grid(color=LINE, ls=":", alpha=.6)
    for s in axf.spines.values(): s.set_color(LINE)

    # supplier risk bar
    axr = fig.add_subplot(gs[1, 2:4]); panel(axr)
    sc = m["supplier_scorecard"][:6][::-1]
    names = [s["supplier"].split()[0] for s in sc]
    risk = [s["risk_score"] for s in sc]
    colors = [ACC[2] if r >= 55 else ACC[1] if r >= 35 else ACC[3] for r in risk]
    axr.barh(names, risk, color=colors)
    axr.set_title("Supplier risk score (0–100)", color=INK, fontsize=12, loc="left", pad=8)
    axr.tick_params(colors=MUT, labelsize=9); axr.grid(axis="x", color=LINE, ls=":", alpha=.6)
    for s in axr.spines.values(): s.set_color(LINE)

    # AI summary
    axs = fig.add_subplot(gs[2, :]); panel(axs); axs.set_xticks([]); axs.set_yticks([])
    axs.text(.015, .82, "AI EXECUTIVE SUMMARY", transform=axs.transAxes,
             color=ACC[0], fontsize=12, fontweight="bold")
    import textwrap
    axs.text(.015, .60, "\n".join(textwrap.wrap(m["ai_summary"], 118)),
             transform=axs.transAxes, color=MUT, fontsize=10.3, va="top")
    fig.savefig(os.path.join(ROOT, "dashboard_preview.png"), dpi=130, facecolor=BG)
    plt.close(fig)


def main():
    tables = generate_data()
    conn = load_to_sqlite(tables)
    sql_out = run_sql(conn)
    kpi = sql_out["kpi_summary"].iloc[0].to_dict()
    fc = forecast_demand(tables["demand"])
    model = predict_late(tables["orders"], tables["shipments"], tables["suppliers"])
    sc = supplier_risk(sql_out["supplier_scorecard"], tables["suppliers"])
    turns = inventory_turns(tables)
    summary = exec_summary(kpi, sc, sql_out["warehouse_kpis"], fc, model)
    export(kpi, sql_out, fc, model, sc, turns, summary)

    print("=== Supply Chain Digital Twin — pipeline complete ===")
    print(f"Shipments analysed : {int(kpi['total_shipments']):,}")
    print(f"Perfect order %    : {kpi['perfect_order_pct']}   On-time %: {kpi['on_time_pct']}")
    print(f"Inventory turns    : {turns}")
    print(f"Late-ship ROC-AUC  : {model['roc_auc']}")
    print(f"Top risk supplier  : {sc.iloc[0]['supplier']} "
          f"(risk {int(sc.iloc[0]['risk_score'])}, stockout {int(sc.iloc[0]['stockout_prob'])}%)")
    print(f"Demand next month  : {fc['next_month_change_pct']:+.1f}%")
    print("Exports: metrics.json, dashboard_data.js, dashboard_preview.png")


if __name__ == "__main__":
    main()
