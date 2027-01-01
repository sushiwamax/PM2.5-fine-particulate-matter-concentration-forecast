import numpy as np
import pandas as pd


def features(d):
    pm, idx = d["pm25"], d.index
    F = pd.DataFrame(index=idx)

    def add(n, s):
        F[n] = s.astype("float32")

    for c in ["pm10", "no2", "temperature_2m", "relative_humidity_2m",
              "precipitation", "surface_pressure", "wind_speed_10m"]:
        add(c, d[c])
        if c in ("pm10", "no2"):
            add("na_" + c, d[c].isna())
    rad = np.deg2rad(d["wind_direction_10m"])
    add("wind_sin", np.sin(rad)); add("wind_cos", np.cos(rad))
    for n, v, p in [("month", idx.month, 12), ("day", idx.day, None), ("hour", idx.hour, 24)]:
        add(n, pd.Series(v, index=idx))
        if p:
            add(n + "_sin", pd.Series(np.sin(2 * np.pi * v / p), index=idx))
            add(n + "_cos", pd.Series(np.cos(2 * np.pi * v / p), index=idx))
    for k in [0, 1, 3, 6, 12, 24, 48, 72]:
        s = pm.shift(k); add(f"pm25_lag{k}", s); add(f"na_pm25_lag{k}", s.isna())
    prev = pm.shift(1)
    for w in [6, 24]:
        s = prev.rolling(w, min_periods=1).mean(); add(f"pm25_roll{w}", s); add(f"na_pm25_roll{w}", s.isna())
    return F
