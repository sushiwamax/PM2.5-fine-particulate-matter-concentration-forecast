import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from datetime import timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from features import features

st.set_page_config(page_title="Hanoi PM2.5 Forecast", page_icon="🌫️", layout="wide")
TREES = {1: 137, 6: 90, 24: 69}
# Reference levels from the US EPA PM2.5 scale (2024); check the official standard before use
LEVELS = [(9.0, "Good"), (35.4, "Moderate"), (55.4, "Unhealthy for sensitive groups"),
          (125.4, "Unhealthy"), (225.4, "Very unhealthy"), (1e9, "Hazardous")]
level = lambda v: next(n for t, n in LEVELS if v <= t)
ADVICE = {
    "Good": ("success", "Air quality is good. Enjoy outdoor activities as usual."),
    "Moderate": ("info", "Acceptable. Unusually sensitive people should watch for symptoms."),
    "Unhealthy for sensitive groups": ("warning", "Children, older adults and people with lung or heart disease should limit hard outdoor exercise and consider a mask."),
    "Unhealthy": ("error", "Everyone should cut down outdoor activity, wear an N95/KN95 mask and close windows."),
    "Very unhealthy": ("error", "Limit going out and use an air purifier if you have one. Sensitive groups should stay indoors."),
    "Hazardous": ("error", "Avoid going outside and follow local health guidance."),
}


COLORS = ["#2E8B57", "#C99700", "#E07B24", "#D0342C", "#8E44AD", "#7B1E3A"]
CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;600;700&display=swap');
h1,h2,h3,p,label,button,.aq{font-family:'Be Vietnam Pro',sans-serif}
.block-container{max-width:1100px;padding-top:3rem}
[data-testid="stMetric"]{background:#fff;border:1px solid #D5E3E6;border-radius:12px;padding:14px 18px}
.aq{background:#fff;border-radius:16px;border-left:10px solid var(--c);padding:20px 24px;margin:8px 0 16px}
.aq .n{font-size:3.4rem;font-weight:700;color:var(--c);line-height:1.1}
.aq .l{font-size:1.4rem;font-weight:600}
.bar{display:flex;position:relative;height:12px;margin:18px 0 6px}
.bar i{flex:1}
.bar b{position:absolute;top:-6px;width:6px;height:24px;margin-left:-3px;background:#16323A;border:2px solid #fff;border-radius:3px}
.tk{display:flex;font-size:.75rem;opacity:.75}
.tk span{flex:1}
</style>"""


def position(v):
    """Position (%) on the scale: six equal-width levels."""
    edges = [0, 9.0, 35.4, 55.4, 125.4, 225.4, 325.4]
    return float(np.interp(v, edges, np.linspace(0, 100, 7)))


def advice_box(pred, rmse, title="PM2.5 forecast"):
    lv = level(pred)
    c = COLORS[[n for _, n in LEVELS].index(lv)]
    segs = "".join(f'<i style="background:{x}"></i>' for x in COLORS)
    ticks = "".join(f"<span>{n}</span>" for n in ["Good", "Moderate", "Sensitive", "Unhealthy", "Very unhealthy", "Hazardous"])
    st.markdown(f"""<div class="aq" style="--c:{c}"><div>{title}</div>
<div class="n">{pred:.0f} <small style="font-size:1rem">µg/m³</small></div>
<div class="l">{lv}</div><div>{ADVICE[lv][1]}</div>
<div class="bar">{segs}<b style="left:{position(pred):.1f}%"></b></div><div class="tk">{ticks}</div></div>""",
                unsafe_allow_html=True)
    st.caption(f"Forecast range: {max(pred - rmse, 0):.0f} - {pred + rmse:.0f} µg/m³")


def risk_chart(hist, t, H, pred, act=np.nan, path=None):
    df = pd.DataFrame({"time": hist.index.tz_localize(None), "pm25": hist.values})
    ymax = float(max(np.nanmax(df["pm25"].values), pred, 0 if np.isnan(act) else act))
    if path:
        ymax = max(ymax, max(path.values()))
    th = [(35.4, "Unhealthy for sensitive groups", "#e9a23b"), (55.4, "Unhealthy", "#d62728")]
    if ymax > 100:
        th.append((125.4, "Very unhealthy", "#a066d3"))
    top = max(ymax * 1.15, 60)
    line = alt.Chart(df).mark_line().encode(
        x=alt.X("time:T", title="Hanoi time"),
        y=alt.Y("pm25:Q", title="PM2.5 (µg/m³)", scale=alt.Scale(domain=[0, top])))
    rd = pd.DataFrame(th, columns=["y", "name", "color"])
    rules = alt.Chart(rd).mark_rule(strokeDash=[6, 4], strokeWidth=2).encode(
        y="y:Q", color=alt.Color("color:N", scale=None))
    labels = alt.Chart(rd).mark_text(align="left", dx=4, dy=-6).encode(
        y="y:Q", text="name:N", x=alt.value(4), color=alt.Color("color:N", scale=None))
    tf = t.tz_localize(None) + pd.Timedelta(hours=H)
    pts = [("Forecast", tf, pred)] + ([] if np.isnan(act) else [("Actual", tf, act)])
    pdf = pd.DataFrame(pts, columns=["type", "time", "val"])
    colmap = {"Forecast": "#1f77b4", "Actual": "#111111"}
    dom = list(pdf["type"].unique())                     # legend only for types with data
    points = alt.Chart(pdf).mark_point(size=180, filled=True).encode(
        x="time:T", y="val:Q",
        color=alt.Color("type:N", scale=alt.Scale(domain=dom, range=[colmap[k] for k in dom]),
                        legend=alt.Legend(title=None, orient="top")))
    layers = [line, rules, labels, points]
    cur = hist.get(t, np.nan)                                 # horizontal line: current PM2.5
    if not np.isnan(cur):
        cd = pd.DataFrame({"y": [float(cur)], "name": [f"Now: {cur:.1f} µg/m³"]})
        layers.append(alt.Chart(cd).mark_rule(color="#2ca02c", strokeWidth=2).encode(y="y:Q"))
        layers.append(alt.Chart(cd).mark_text(align="left", dx=4, dy=-6, color="#2ca02c", fontWeight="bold")
                      .encode(y="y:Q", text="name:N", x=alt.value(260)))
    if path:                                              # forecast path for all 3 horizons, from the current value
        t0 = t.tz_localize(None)
        pp = pd.DataFrame([("p", t0, float(hist.get(t, np.nan)))] +
                          [("p", t0 + pd.Timedelta(hours=h), v) for h, v in path.items()],
                          columns=["g", "time", "val"]).dropna()
        layers.insert(1, alt.Chart(pp).mark_line(strokeDash=[4, 3], color="#1f77b4", point=True)
                      .encode(x="time:T", y="val:Q"))
    st.altair_chart(alt.layer(*layers), width="stretch")


def multi_panel(d, Frow, t, hist, act, H_sel, pred_sel):
    with st.spinner("Training models for 1, 6 and 24 hours (slower the first time)..."):
        path = {h: float(predict(*train(d, h, delta), Frow, delta)["XGBoost"][0]) for h in (1, 6, 24)}
    now = float(Frow["pm25_lag0"].iloc[0])
    st.subheader("All three forecasts (XGBoost)")
    for c, (h, p) in zip(st.columns(3), path.items()):
        c.metric(f"In {h} h", f"{p:.1f} µg/m³", f"{p - now:+.1f}", delta_color="off")
    over = next(((h, p) for h, p in path.items() if p > 55.4), None)
    mid = next(((h, p) for h, p in path.items() if p > 35.4), None)
    if over:
        st.error(f"⚠️ Early warning: expected to exceed 55.4 µg/m³ in about {over[0]} h (forecast {over[1]:.0f}).")
    elif mid:
        st.warning(f"Expected to exceed 35.4 µg/m³ (unhealthy for sensitive groups) in about {mid[0]} h (forecast {mid[1]:.0f}).")
    else:
        st.success("Not expected to exceed 35.4 µg/m³ in the next 24 hours.")
    risk_chart(hist, t, H_sel, pred_sel, act, path)


@st.cache_data
def load(src):
    d = pd.read_csv(src, index_col=0)
    d["time"] = pd.to_datetime(d["timestamp_utc"], utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")
    return d.set_index("time").drop(columns="timestamp_utc").sort_index()


@st.cache_resource
def train(d, H, delta):
    F = features(d)
    y = d["pm25"].shift(-H)
    t1 = d.index[int(len(d) * 0.70)]                      # first 70% for training
    ok = y.notna() & F["pm25_lag0"].notna() & (F.index < t1)
    med = F[ok].median().fillna(0)
    X = F[ok].fillna(med)
    tgt = y[ok] - F.loc[ok, "pm25_lag0"] if delta else y[ok]   # delta: learn the change from the current value
    ms = {
        "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 2, 11), cv=TimeSeriesSplit(4))).fit(X, tgt),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=42).fit(X, tgt),
        "XGBoost": XGBRegressor(n_estimators=TREES[H], max_depth=6, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, min_child_weight=5, tree_method="hist",
                                random_state=11, n_jobs=-1).fit(X, tgt),
    }
    return ms, med


def predict(ms, med, X, delta):
    X = X.fillna(med)
    now = X["pm25_lag0"].values
    out = {"Persistence": now}
    for k, m in ms.items():
        out[k] = m.predict(X) + (now if delta else 0)
    out["Fusion (3-model mean)"] = np.mean([out[k] for k in ms], axis=0)    # average of Ridge, Random Forest, XGBoost
    return out


def live_frame(key, ids):
    end = pd.Timestamp.now(tz="UTC").floor("h")
    start = (end - pd.Timedelta(hours=96)).strftime("%Y-%m-%dT%H:%M:%SZ")
    cols = {}
    for name, sid in ids.items():
        if sid:
            r = requests.get(f"https://api.openaq.org/v3/sensors/{sid}/hours", headers={"X-API-Key": key},
                             params={"datetime_from": start, "limit": 200}, timeout=30)
            r.raise_for_status()
            cols[name] = pd.Series({pd.to_datetime(x["period"]["datetimeFrom"]["utc"]): x["value"]
                                    for x in r.json().get("results", [])})
    if "pm25" not in cols or cols["pm25"].empty:
        raise ValueError("Could not get PM2.5 from OpenAQ (check the PM2.5 sensor ID and API key).")
    r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=30, params={
        "latitude": 21.0285, "longitude": 105.8542, "past_days": 5, "forecast_days": 1, "timezone": "UTC",
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,surface_pressure,wind_speed_10m,wind_direction_10m"})
    body = r.json() if "json" in r.headers.get("content-type", "") else {}
    if "hourly" not in body:
        raise ValueError(f"Open-Meteo returned no weather data (HTTP {r.status_code}): {body.get('reason', r.text[:200])}")
    w = body["hourly"]
    wd = pd.DataFrame(w); wd["time"] = pd.to_datetime(wd["time"], utc=True)
    df = wd.set_index("time").join(pd.DataFrame(cols))
    df = df[df.index <= end]
    for c in ["pm25", "pm10", "no2"]:
        if c not in df:
            df[c] = np.nan
    df.index = df.index.tz_convert("Asia/Ho_Chi_Minh")
    return df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))


def secret(name):
    try:
        return str(st.secrets.get(name, ""))
    except Exception:
        return ""


@st.cache_data(ttl=600)
def live_cached(key, ids):                      # cache for 10 minutes to avoid repeated API calls
    return live_frame(key, dict(ids))


st.markdown(CSS, unsafe_allow_html=True)
st.title("What will Hanoi's air be like?")
st.caption("Course project demo: one OpenAQ station + Open-Meteo weather (Aug 2025 - Jul 2026).")

up = st.sidebar.file_uploader("Data file (CSV)", type="csv")
try:
    d = load(up or "hanoi_air_quality_weather_hourly.csv")
except Exception:
    st.error("Could not read the data. Put hanoi_air_quality_weather_hourly.csv next to app.py or upload it in the sidebar.")
    st.stop()
H = st.sidebar.selectbox("Forecast horizon (hours)", [1, 6, 24], index=1)
delta = st.sidebar.checkbox("Predict the change from now (reduces seasonal bias)", value=False,
                            help="Toggle it and compare the error table in the Replay tab.")
F = features(d)
ms, med = train(d, H, delta)

tab1, tab2, tab3 = st.tabs(["Replay test data", "Live data", "Manual input"])

with tab1:
    t_start = d.index[int(len(d) * 0.85)] + timedelta(hours=H)
    cand = F.index[(F.index >= t_start) & F["pm25_lag0"].notna()]
    P = predict(ms, med, F.loc[cand], delta)
    yt = d["pm25"].shift(-H).reindex(cand).values
    m = ~np.isnan(yt)
    RMSE_X = float(np.sqrt(np.mean((P["XGBoost"][m] - yt[m]) ** 2)))
    naive = cand.tz_localize(None)
    sel = st.slider("Forecast time (Hanoi time)", naive.min().to_pydatetime(), naive.max().to_pydatetime(),
                    naive[len(naive) // 2].to_pydatetime(), step=timedelta(hours=1), format="DD/MM HH:mm")
    i = naive.get_indexer([pd.Timestamp(sel)], method="nearest")[0]
    t = cand[i]
    st.caption(f"Data time: {t:%d/%m/%Y %H:%M}")
    act = d["pm25"].get(t + timedelta(hours=H), np.nan)
    now = float(P["Persistence"][i])
    c1, c2, c3 = st.columns(3)
    c1.metric("Current PM2.5", f"{now:.1f} µg/m³")
    c2.metric(f"XGBoost forecast, {H} h ahead", f"{P['XGBoost'][i]:.1f} µg/m³", f"{P['XGBoost'][i] - now:+.1f}")
    c3.metric("Actual", "n/a" if np.isnan(act) else f"{act:.1f} µg/m³")
    advice_box(float(P["XGBoost"][i]), RMSE_X, f"XGBoost forecast, {H} h ahead")
    with st.expander("Compare models at this time"):
        st.dataframe(pd.DataFrame({"Forecast (µg/m³)": {k: round(float(v[i]), 1) for k, v in P.items()},
                               "Error vs actual": {k: (None if np.isnan(act) else round(float(v[i] - act), 1))
                                                         for k, v in P.items()}}))
    multi_panel(d, F.loc[[t]], t, d["pm25"].loc[t - timedelta(hours=72): t + timedelta(hours=24)], act, H, float(P["XGBoost"][i]))
    with st.expander("Accuracy on the test set"):
        st.dataframe(pd.DataFrame({k: {"RMSE": np.sqrt(np.mean((v[m] - yt[m]) ** 2)), "MAE": np.mean(np.abs(v[m] - yt[m])),
                                       "Bias (forecast - actual)": np.mean(v[m] - yt[m])} for k, v in P.items()}).T.round(2))
    with st.expander("Which features does XGBoost rely on?"):
        st.bar_chart(pd.Series(ms["XGBoost"].feature_importances_, index=F.columns).nlargest(8).rename("Importance"))
    out = pd.DataFrame({"thoi_diem": cand.tz_localize(None), "thuc_te": yt, **P})
    st.download_button("Download forecasts (CSV)", out.to_csv(index=False).encode("utf-8-sig"), "pm25_forecast.csv", "text/csv")

with tab2:
    st.write("Fetches the last 96 hours from OpenAQ (PM2.5, PM10, NO₂) and Open-Meteo, then forecasts. "
             "Needs an API key and your station's **sensor IDs** (OpenAQ gives each pollutant its own ID).")
    cfg = bool(secret("OPENAQ_KEY") and secret("SENSOR_PM25"))
    with st.expander("Connection settings", expanded=not cfg):
        key = st.text_input("OpenAQ API key", type="password", value=secret("OPENAQ_KEY"))
        a, b, c = st.columns(3)
        ids = {"pm25": a.text_input("PM2.5 sensor ID", value=secret("SENSOR_PM25")),
               "pm10": b.text_input("PM10 sensor ID (optional)", value=secret("SENSOR_PM10")),
               "no2": c.text_input("NO₂ sensor ID (optional)", value=secret("SENSOR_NO2"))}
    if st.button("Refresh data"):
        live_cached.clear()
    if key and ids["pm25"]:                                  # forecast automatically once configured
        try:
            df = live_cached(key, tuple(ids.items()))
            Fl = features(df)
            ok = Fl["pm25_lag0"].notna()
            t = Fl.index[ok][-1]
            age = (pd.Timestamp.now(tz=t.tz) - t) / pd.Timedelta(hours=1)
            Pl = predict(ms, med, Fl.loc[[t]], delta)
            st.metric(f"XGBoost forecast, {H} h ahead (from {t:%d/%m %H:%M})", f"{Pl['XGBoost'][0]:.1f} µg/m³")
            advice_box(float(Pl["XGBoost"][0]), RMSE_X)
            st.dataframe(pd.DataFrame({"Forecast (µg/m³)": {k: round(float(v[0]), 1) for k, v in Pl.items()}}))
            multi_panel(d, Fl.loc[[t]], t, df["pm25"], np.nan, H, float(Pl["XGBoost"][0]))
            if age > 3:
                st.warning(f"The latest PM2.5 reading is about {age:.0f} hours old.")
        except Exception as e:
            st.error(f"Could not get data: {e}")

with tab3:
    st.write("Enter a few values. Other features use training medians, so the result is only an estimate.")
    c = st.columns(4)
    lag = {k: c[j % 4].number_input(f"PM2.5 {k} h ago" if k else "Current PM2.5", 0.0, 500.0, 30.0)
           for j, k in enumerate([0, 1, 3, 6, 12, 24])}
    pm10 = c[0].number_input("PM10", 0.0, 600.0, 50.0)
    no2 = c[1].number_input("NO₂", 0.0, 300.0, 30.0)
    temp = c[2].number_input("Temperature (°C)", 0.0, 45.0, 25.0)
    hum = c[3].number_input("Humidity (%)", 0.0, 100.0, 80.0)
    ws = c[0].number_input("Wind speed", 0.0, 60.0, 8.0)
    hr = c[1].number_input("Hour of day", 0, 23, 8)
    if st.button("Forecast"):
        row = med.astype("float64")
        for k, v in lag.items():
            row[f"pm25_lag{k}"] = v; row[f"na_pm25_lag{k}"] = 0
        row["pm25_roll6"] = np.mean([lag[0], lag[1], lag[3], lag[6]])   # approximation
        row["pm25_roll24"] = np.mean(list(lag.values()))                # approximation
        row["pm10"], row["no2"], row["na_pm10"], row["na_no2"] = pm10, no2, 0, 0
        row["temperature_2m"], row["relative_humidity_2m"], row["wind_speed_10m"] = temp, hum, ws
        row["hour"] = hr
        row["hour_sin"], row["hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
        Pm = predict(ms, med, pd.DataFrame([row]), delta)
        st.metric(f"XGBoost forecast, {H} h ahead", f"{Pm['XGBoost'][0]:.1f} µg/m³")
        advice_box(float(Pm["XGBoost"][0]), RMSE_X)
        st.dataframe(pd.DataFrame({"Forecast (µg/m³)": {k: round(float(v[0]), 1) for k, v in Pm.items()}}))

st.warning("The models learn from one year of data at one station. At 6 hours, test results may not clearly beat keeping "
           "the current value. For study only, not for health warnings.")
