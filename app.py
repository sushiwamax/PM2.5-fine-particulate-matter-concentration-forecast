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

st.set_page_config(page_title="Dự báo PM2.5 Hà Nội", page_icon="🌫️", layout="wide")
TREES = {1: 137, 6: 90, 24: 69}
# Mức tham khảo theo thang PM2.5 của EPA (bản 2024); hãy đối chiếu tiêu chuẩn chính thức khi dùng
LEVELS = [(9.0, "Tốt"), (35.4, "Trung bình"), (55.4, "Kém với nhóm nhạy cảm"),
          (125.4, "Kém"), (225.4, "Rất kém"), (1e9, "Nguy hại")]
level = lambda v: next(n for t, n in LEVELS if v <= t)
ADVICE = {
    "Tốt": ("success", "Không khí tốt, sinh hoạt ngoài trời bình thường."),
    "Trung bình": ("info", "Chấp nhận được; người rất nhạy cảm nên theo dõi triệu chứng."),
    "Kém với nhóm nhạy cảm": ("warning", "Trẻ em, người già, người có bệnh hô hấp hoặc tim mạch nên hạn chế vận động mạnh ngoài trời, cân nhắc đeo khẩu trang."),
    "Kém": ("error", "Mọi người nên giảm hoạt động ngoài trời, đeo khẩu trang lọc bụi mịn (N95/KN95) và đóng cửa sổ."),
    "Rất kém": ("error", "Hạn chế ra ngoài, dùng máy lọc không khí nếu có; nhóm nhạy cảm nên ở trong nhà."),
    "Nguy hại": ("error", "Tránh ra ngoài và làm theo khuyến cáo của cơ quan y tế địa phương."),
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
    """Vị trí (%) trên thước: 6 mức rộng bằng nhau."""
    edges = [0, 9.0, 35.4, 55.4, 125.4, 225.4, 325.4]
    return float(np.interp(v, edges, np.linspace(0, 100, 7)))


def advice_box(pred, rmse, title="Dự báo PM2.5"):
    lv = level(pred)
    c = COLORS[[n for _, n in LEVELS].index(lv)]
    segs = "".join(f'<i style="background:{x}"></i>' for x in COLORS)
    ticks = "".join(f"<span>{n}</span>" for n in ["Tốt", "Trung bình", "Nhạy cảm", "Kém", "Rất kém", "Nguy hại"])
    st.markdown(f"""<div class="aq" style="--c:{c}"><div>{title}</div>
<div class="n">{pred:.0f} <small style="font-size:1rem">µg/m³</small></div>
<div class="l">{lv}</div><div>{ADVICE[lv][1]}</div>
<div class="bar">{segs}<b style="left:{position(pred):.1f}%"></b></div><div class="tk">{ticks}</div></div>""",
                unsafe_allow_html=True)
    st.caption(f"Khoảng dự báo: {max(pred - rmse, 0):.0f} - {pred + rmse:.0f} µg/m³")


def risk_chart(hist, t, H, pred, act=np.nan, path=None):
    df = pd.DataFrame({"time": hist.index.tz_localize(None), "pm25": hist.values})
    ymax = float(max(np.nanmax(df["pm25"].values), pred, 0 if np.isnan(act) else act))
    if path:
        ymax = max(ymax, max(path.values()))
    th = [(35.4, "Kém với nhóm nhạy cảm", "#e9a23b"), (55.4, "Kém", "#d62728")]
    if ymax > 100:
        th.append((125.4, "Rất kém", "#a066d3"))
    top = max(ymax * 1.15, 60)
    line = alt.Chart(df).mark_line().encode(
        x=alt.X("time:T", title="Giờ Hà Nội"),
        y=alt.Y("pm25:Q", title="PM2.5 (µg/m³)", scale=alt.Scale(domain=[0, top])))
    rd = pd.DataFrame(th, columns=["y", "name", "color"])
    rules = alt.Chart(rd).mark_rule(strokeDash=[6, 4], strokeWidth=2).encode(
        y="y:Q", color=alt.Color("color:N", scale=None))
    labels = alt.Chart(rd).mark_text(align="left", dx=4, dy=-6).encode(
        y="y:Q", text="name:N", x=alt.value(4), color=alt.Color("color:N", scale=None))
    tf = t.tz_localize(None) + pd.Timedelta(hours=H)
    pts = [("Dự báo", tf, pred)] + ([] if np.isnan(act) else [("Thực tế", tf, act)])
    pdf = pd.DataFrame(pts, columns=["loại", "time", "val"])
    colmap = {"Dự báo": "#1f77b4", "Thực tế": "#111111"}
    dom = list(pdf["loại"].unique())                     # chỉ hiện chú giải cho loại có dữ liệu
    points = alt.Chart(pdf).mark_point(size=180, filled=True).encode(
        x="time:T", y="val:Q",
        color=alt.Color("loại:N", scale=alt.Scale(domain=dom, range=[colmap[k] for k in dom]),
                        legend=alt.Legend(title=None, orient="top")))
    layers = [line, rules, labels, points]
    cur = hist.get(t, np.nan)                                 # đường ngang: PM2.5 hiện tại
    if not np.isnan(cur):
        cd = pd.DataFrame({"y": [float(cur)], "name": [f"Hiện tại: {cur:.1f} µg/m³"]})
        layers.append(alt.Chart(cd).mark_rule(color="#2ca02c", strokeWidth=2).encode(y="y:Q"))
        layers.append(alt.Chart(cd).mark_text(align="left", dx=4, dy=-6, color="#2ca02c", fontWeight="bold")
                      .encode(y="y:Q", text="name:N", x=alt.value(260)))
    if path:                                              # đường dự báo cả 3 mốc, nối từ giá trị hiện tại
        t0 = t.tz_localize(None)
        pp = pd.DataFrame([("p", t0, float(hist.get(t, np.nan)))] +
                          [("p", t0 + pd.Timedelta(hours=h), v) for h, v in path.items()],
                          columns=["g", "time", "val"]).dropna()
        layers.insert(1, alt.Chart(pp).mark_line(strokeDash=[4, 3], color="#1f77b4", point=True)
                      .encode(x="time:T", y="val:Q"))
    st.altair_chart(alt.layer(*layers), width="stretch")


def multi_panel(d, Frow, t, hist, act, H_sel, pred_sel):
    with st.spinner("Đang huấn luyện mô hình cho các mốc 1, 6, 24 giờ (lần đầu hơi lâu)..."):
        path = {h: float(predict(*train(d, h, delta), Frow, delta)["XGBoost"][0]) for h in (1, 6, 24)}
    now = float(Frow["pm25_lag0"].iloc[0])
    st.subheader("Dự báo cả ba mốc (XGBoost)")
    for c, (h, p) in zip(st.columns(3), path.items()):
        c.metric(f"Sau {h} giờ", f"{p:.1f} µg/m³", f"{p - now:+.1f}", delta_color="off")
    over = next(((h, p) for h, p in path.items() if p > 55.4), None)
    mid = next(((h, p) for h, p in path.items() if p > 35.4), None)
    if over:
        st.error(f"⚠️ Cảnh báo sớm: dự kiến vượt ngưỡng 55,4 µg/m³ sau khoảng {over[0]} giờ (dự báo {over[1]:.0f}).")
    elif mid:
        st.warning(f"Dự kiến vượt ngưỡng 35,4 µg/m³ (kém với nhóm nhạy cảm) sau khoảng {mid[0]} giờ (dự báo {mid[1]:.0f}).")
    else:
        st.success("Không dự kiến vượt ngưỡng 35,4 µg/m³ trong 24 giờ tới.")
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
    t1 = d.index[int(len(d) * 0.70)]                      # 70% đầu để huấn luyện
    ok = y.notna() & F["pm25_lag0"].notna() & (F.index < t1)
    med = F[ok].median().fillna(0)
    X = F[ok].fillna(med)
    tgt = y[ok] - F.loc[ok, "pm25_lag0"] if delta else y[ok]   # delta: học phần chênh so với hiện tại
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
    out["Fusion (TB 3 mô hình)"] = np.mean([out[k] for k in ms], axis=0)    # kết hợp: trung bình Ridge, Random Forest, XGBoost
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
        raise ValueError("Không lấy được PM2.5 từ OpenAQ (kiểm tra mã cảm biến PM2.5 và API key).")
    w = requests.get("https://api.open-meteo.com/v1/forecast", timeout=30, params={
        "latitude": 21.0285, "longitude": 105.8542, "past_days": 5, "forecast_days": 1, "timezone": "UTC",
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,surface_pressure,wind_speed_10m,wind_direction_10m"}).json()["hourly"]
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
def live_cached(key, ids):                      # nhớ kết quả 10 phút để không gọi API liên tục
    return live_frame(key, dict(ids))


st.markdown(CSS, unsafe_allow_html=True)
st.title("Không khí Hà Nội sắp tới thế nào?")
st.caption("Demo đồ án: dữ liệu một trạm OpenAQ + thời tiết Open-Meteo (08/2025 - 08/2026).")

up = st.sidebar.file_uploader("File dữ liệu CSV", type="csv")
try:
    d = load(up or "hanoi_air_quality_weather_hourly.csv")
except Exception:
    st.error("Không đọc được dữ liệu. Đặt file hanoi_air_quality_weather_hourly.csv cạnh app.py hoặc tải lên ở thanh bên.")
    st.stop()
H = st.sidebar.selectbox("Dự báo trước (giờ)", [1, 6, 24], index=1)
delta = st.sidebar.checkbox("Dự báo phần chênh so với hiện tại (giảm lệch theo mùa)", value=False,
                            help="Bật/tắt rồi xem bảng sai số ở tab Phát lại để so sánh.")
F = features(d)
ms, med = train(d, H, delta)

tab1, tab2, tab3 = st.tabs(["Phát lại dữ liệu kiểm tra", "Dữ liệu trực tiếp", "Nhập tay"])

with tab1:
    t_start = d.index[int(len(d) * 0.85)] + timedelta(hours=H)
    cand = F.index[(F.index >= t_start) & F["pm25_lag0"].notna()]
    P = predict(ms, med, F.loc[cand], delta)
    yt = d["pm25"].shift(-H).reindex(cand).values
    m = ~np.isnan(yt)
    RMSE_X = float(np.sqrt(np.mean((P["XGBoost"][m] - yt[m]) ** 2)))
    naive = cand.tz_localize(None)
    sel = st.slider("Thời điểm dự báo (giờ Hà Nội)", naive.min().to_pydatetime(), naive.max().to_pydatetime(),
                    naive[len(naive) // 2].to_pydatetime(), step=timedelta(hours=1), format="DD/MM HH:mm")
    i = naive.get_indexer([pd.Timestamp(sel)], method="nearest")[0]
    t = cand[i]
    st.caption(f"Thời điểm dữ liệu: {t:%d/%m/%Y %H:%M}")
    act = d["pm25"].get(t + timedelta(hours=H), np.nan)
    now = float(P["Persistence"][i])
    c1, c2, c3 = st.columns(3)
    c1.metric("PM2.5 hiện tại", f"{now:.1f} µg/m³")
    c2.metric(f"XGBoost dự báo sau {H} giờ", f"{P['XGBoost'][i]:.1f} µg/m³", f"{P['XGBoost'][i] - now:+.1f}")
    c3.metric("Thực tế", "không có" if np.isnan(act) else f"{act:.1f} µg/m³")
    advice_box(float(P["XGBoost"][i]), RMSE_X, f"XGBoost dự báo sau {H} giờ")
    with st.expander("So sánh các mô hình tại thời điểm này"):
        st.dataframe(pd.DataFrame({"Dự báo (µg/m³)": {k: round(float(v[i]), 1) for k, v in P.items()},
                               "Sai số so với thực tế": {k: (None if np.isnan(act) else round(float(v[i] - act), 1))
                                                         for k, v in P.items()}}))
    multi_panel(d, F.loc[[t]], t, d["pm25"].loc[t - timedelta(hours=72): t + timedelta(hours=24)], act, H, float(P["XGBoost"][i]))
    with st.expander("Độ chính xác trên tập kiểm tra"):
        st.dataframe(pd.DataFrame({k: {"RMSE": np.sqrt(np.mean((v[m] - yt[m]) ** 2)), "MAE": np.mean(np.abs(v[m] - yt[m])),
                                       "Độ lệch (dự báo - thật)": np.mean(v[m] - yt[m])} for k, v in P.items()}).T.round(2))
    with st.expander("Mô hình dựa vào đặc trưng nào? (XGBoost)"):
        st.bar_chart(pd.Series(ms["XGBoost"].feature_importances_, index=F.columns).nlargest(8).rename("Mức quan trọng"))
    out = pd.DataFrame({"thoi_diem": cand.tz_localize(None), "thuc_te": yt, **P})
    st.download_button("Tải bảng dự báo (CSV)", out.to_csv(index=False).encode("utf-8-sig"), "du_bao_pm25.csv", "text/csv")

with tab2:
    st.write("Lấy số liệu 96 giờ gần nhất từ OpenAQ (PM2.5, PM10, NO₂) và Open-Meteo rồi dự báo. "
             "Cần API key và **mã cảm biến** của trạm bạn đã dùng (trên OpenAQ, mỗi chất có một mã cảm biến riêng).")
    cfg = bool(secret("OPENAQ_KEY") and secret("SENSOR_PM25"))
    with st.expander("Thiết lập kết nối", expanded=not cfg):
        key = st.text_input("OpenAQ API key", type="password", value=secret("OPENAQ_KEY"))
        a, b, c = st.columns(3)
        ids = {"pm25": a.text_input("Mã cảm biến PM2.5", value=secret("SENSOR_PM25")),
               "pm10": b.text_input("Mã cảm biến PM10 (tùy chọn)", value=secret("SENSOR_PM10")),
               "no2": c.text_input("Mã cảm biến NO₂ (tùy chọn)", value=secret("SENSOR_NO2"))}
    if st.button("Làm mới dữ liệu"):
        live_cached.clear()
    if key and ids["pm25"]:                                  # đủ thông tin thì tự dự báo, không cần bấm nút
        try:
            df = live_cached(key, tuple(ids.items()))
            Fl = features(df)
            ok = Fl["pm25_lag0"].notna()
            t = Fl.index[ok][-1]
            age = (pd.Timestamp.now(tz=t.tz) - t) / pd.Timedelta(hours=1)
            Pl = predict(ms, med, Fl.loc[[t]], delta)
            st.metric(f"XGBoost dự báo sau {H} giờ (từ {t:%d/%m %H:%M})", f"{Pl['XGBoost'][0]:.1f} µg/m³")
            advice_box(float(Pl["XGBoost"][0]), RMSE_X)
            st.dataframe(pd.DataFrame({"Dự báo (µg/m³)": {k: round(float(v[0]), 1) for k, v in Pl.items()}}))
            multi_panel(d, Fl.loc[[t]], t, df["pm25"], np.nan, H, float(Pl["XGBoost"][0]))
            if age > 3:
                st.warning(f"Số liệu PM2.5 mới nhất cách hiện tại khoảng {age:.0f} giờ.")
        except Exception as e:
            st.error(f"Không lấy được dữ liệu: {e}")

with tab3:
    st.write("Nhập vài giá trị; các đặc trưng còn lại lấy bằng trung vị của dữ liệu huấn luyện, nên kết quả chỉ mang tính ước lượng.")
    c = st.columns(4)
    lag = {k: c[j % 4].number_input(f"PM2.5 {k} giờ trước" if k else "PM2.5 hiện tại", 0.0, 500.0, 30.0)
           for j, k in enumerate([0, 1, 3, 6, 12, 24])}
    pm10 = c[0].number_input("PM10", 0.0, 600.0, 50.0)
    no2 = c[1].number_input("NO₂", 0.0, 300.0, 30.0)
    temp = c[2].number_input("Nhiệt độ (°C)", 0.0, 45.0, 25.0)
    hum = c[3].number_input("Độ ẩm (%)", 0.0, 100.0, 80.0)
    ws = c[0].number_input("Tốc độ gió", 0.0, 60.0, 8.0)
    hr = c[1].number_input("Giờ trong ngày", 0, 23, 8)
    if st.button("Dự báo"):
        row = med.astype("float64")
        for k, v in lag.items():
            row[f"pm25_lag{k}"] = v; row[f"na_pm25_lag{k}"] = 0
        row["pm25_roll6"] = np.mean([lag[0], lag[1], lag[3], lag[6]])   # xấp xỉ
        row["pm25_roll24"] = np.mean(list(lag.values()))                # xấp xỉ
        row["pm10"], row["no2"], row["na_pm10"], row["na_no2"] = pm10, no2, 0, 0
        row["temperature_2m"], row["relative_humidity_2m"], row["wind_speed_10m"] = temp, hum, ws
        row["hour"] = hr
        row["hour_sin"], row["hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
        Pm = predict(ms, med, pd.DataFrame([row]), delta)
        st.metric(f"XGBoost dự báo sau {H} giờ", f"{Pm['XGBoost'][0]:.1f} µg/m³")
        advice_box(float(Pm["XGBoost"][0]), RMSE_X)
        st.dataframe(pd.DataFrame({"Dự báo (µg/m³)": {k: round(float(v[0]), 1) for k, v in Pm.items()}}))

st.warning("Mô hình học từ một năm dữ liệu của một trạm; ở mốc 6 giờ kết quả trên tập kiểm tra chưa chắc hơn việc giữ "
           "nguyên giá trị hiện tại. Chỉ dùng cho học tập, không dùng để cảnh báo sức khỏe.")