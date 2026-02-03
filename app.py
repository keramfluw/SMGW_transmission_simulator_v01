import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

st.set_page_config(page_title="iMSys Energieflüsse & Steuerbefehle", layout="wide")

# -----------------------------
# Helpers
# -----------------------------
def clamp(series, lo=0.0, hi=None):
    if hi is None:
        return np.maximum(series, lo)
    return np.minimum(np.maximum(series, lo), hi)

def generate_synthetic_data(start: datetime, periods: int, freq_min: int, seed: int = 42):
    """
    Generates time series resembling:
    - grid_import_kW (positive)
    - grid_export_kW (positive)
    - pv_gen_kW (positive)
    - building_load_kW (positive)
    - controllable_load_kW (subset of building load that is dimmable)
    - dim_command_pct (0..100)
    plus non-electric meters (gas/water/heat) as interval rates.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, periods=periods, freq=f"{freq_min}min", tz="Europe/Berlin")

    t = np.arange(periods)
    # PV curve: day-like sinus, clipped
    pv = 25 * np.sin((t / periods) * 2 * np.pi * 1.0) + 5
    pv = clamp(pv, 0)

    # Building base load with noise
    base = 18 + 3 * np.sin((t / periods) * 2 * np.pi * 2.5) + rng.normal(0, 1.2, size=periods)
    base = clamp(base, 5)

    # Dimmable share changes over time
    dimmable_share = 0.25 + 0.10 * np.sin((t / periods) * 2 * np.pi * 1.7) + rng.normal(0, 0.03, size=periods)
    dimmable_share = np.clip(dimmable_share, 0.10, 0.55)
    controllable = base * dimmable_share

    # Grid balance (import/export) before dimming
    net = base - pv
    grid_import = clamp(net, 0)
    grid_export = clamp(-net, 0)

    # Synthetic grid stress indicator (0..1) and derived dim command
    grid_stress = 0.35 + 0.35 * np.sin((t / periods) * 2 * np.pi * 3.1) + rng.normal(0, 0.08, size=periods)
    grid_stress = np.clip(grid_stress, 0, 1)

    threshold = 0.60
    max_dim = 60  # max 60% reduction
    dim_cmd = np.where(grid_stress <= threshold, 0, (grid_stress - threshold) / (1 - threshold) * max_dim)
    dim_cmd = np.clip(dim_cmd, 0, max_dim)

    # Apply dimming to controllable load
    dim_factor = 1 - (dim_cmd / 100.0)
    controllable_after = controllable * dim_factor
    building_after = (base - controllable) + controllable_after

    net_after = building_after - pv
    grid_import_after = clamp(net_after, 0)
    grid_export_after = clamp(-net_after, 0)

    # Non-electric meters (simple models)
    gas_kWh = clamp(3 + 2 * np.sin((t / periods) * 2 * np.pi * 2.0) + rng.normal(0, 0.6, size=periods), 0)
    water_L = clamp(120 + 40 * np.sin((t / periods) * 2 * np.pi * 4.0) + rng.normal(0, 12, size=periods), 0)
    heat_kWh = clamp(8 + 4 * np.sin((t / periods) * 2 * np.pi * 1.3) + rng.normal(0, 1.0, size=periods), 0)

    df = pd.DataFrame(
        {
            "timestamp": idx,
            "pv_gen_kW": pv,
            "building_load_kW_before": base,
            "controllable_load_kW_before": controllable,
            "dim_command_pct": dim_cmd,
            "building_load_kW_after": building_after,
            "controllable_load_kW_after": controllable_after,
            "grid_import_kW_before": grid_import,
            "grid_export_kW_before": grid_export,
            "grid_import_kW_after": grid_import_after,
            "grid_export_kW_after": grid_export_after,
            "grid_stress": grid_stress,
            "gas_kWh_per_interval": gas_kWh,
            "water_L_per_interval": water_L,
            "heat_kWh_per_interval": heat_kWh,
        }
    )
    return df

def sankey_flows(pv, grid_import, grid_export, building_load):
    """
    Simple flow model for Sankey at a single timepoint:
    Sources: Grid, PV
    Sinks: Building load, Export
    """
    pv_to_load = min(pv, building_load)
    pv_to_export = max(pv - pv_to_load, 0)
    grid_to_load = max(building_load - pv_to_load, 0)
    export = pv_to_export if pv_to_export > 0 else grid_export

    labels = ["Netz (Import)", "PV (Erzeugung)", "Gebäude-Last", "Netz (Export)"]
    source = [0, 1, 1]
    target = [2, 2, 3]
    value = [grid_to_load, pv_to_load, export]

    fig = go.Figure(
        data=[
            go.Sankey(
                node=dict(pad=18, thickness=16, label=labels),
                link=dict(source=source, target=target, value=value),
            )
        ]
    )
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=360)
    return fig

def ensure_timestamp(df: pd.DataFrame):
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
    else:
        ts = pd.to_datetime(df.iloc[:, 0], errors="coerce")
        df = df.rename(columns={df.columns[0]: "timestamp"})
    df["timestamp"] = ts
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    return df

# -----------------------------
# Sidebar: Data source + model
# -----------------------------
st.sidebar.title("Datenquelle")
mode = st.sidebar.radio("Quelle", ["Synthetisch (Demo)", "CSV-Upload"], index=0)

if mode == "Synthetisch (Demo)":
    st.sidebar.caption("Erzeugt Beispielzeitreihen für Stromflüsse + Submetering + Dimmen.")
    days = st.sidebar.slider("Zeitraum (Tage)", 1, 14, 2)
    freq_min = st.sidebar.select_slider("Auflösung (Minuten)", options=[1, 5, 15, 60], value=15)
    seed = st.sidebar.number_input("Seed", min_value=0, max_value=999999, value=42, step=1)
    start = datetime.now().replace(second=0, microsecond=0) - timedelta(days=days)
    periods = int((days * 24 * 60) / freq_min)
    df = generate_synthetic_data(start=start, periods=periods, freq_min=freq_min, seed=seed)
else:
    st.sidebar.caption(
        "CSV muss eine Zeitspalte enthalten (timestamp). "
        "Erwartete Spalten z. B.: pv_gen_kW, building_load_kW_before/after, grid_import_kW_before/after, dim_command_pct."
    )
    up = st.sidebar.file_uploader("CSV hochladen", type=["csv"])
    if up is None:
        st.stop()
    df = pd.read_csv(up)
    df = ensure_timestamp(df)

# -----------------------------
# Column mapping
# -----------------------------
st.sidebar.title("Spalten-Mapping")
cols = df.columns

def pick_col(label, candidates, default=None):
    opts = ["(nicht vorhanden)"] + list(candidates)
    if default in candidates:
        idx = 1 + list(candidates).index(default)
    else:
        idx = 0
    choice = st.sidebar.selectbox(label, opts, index=idx)
    return None if choice == "(nicht vorhanden)" else choice

col_pv = pick_col("PV-Erzeugung [kW]", cols, "pv_gen_kW")
col_load_after = pick_col("Gebäude-Last nach Dimmen [kW]", cols, "building_load_kW_after")
col_load_before = pick_col("Gebäude-Last vor Dimmen [kW]", cols, "building_load_kW_before")
col_import_after = pick_col("Netz-Import nach Dimmen [kW]", cols, "grid_import_kW_after")
col_export_after = pick_col("Netz-Export nach Dimmen [kW]", cols, "grid_export_kW_after")
col_dim = pick_col("Dimmbefehl [%]", cols, "dim_command_pct")
col_ctrl_before = pick_col("steuerbare Last vor Dimmen [kW]", cols, "controllable_load_kW_before")
col_ctrl_after = pick_col("steuerbare Last nach Dimmen [kW]", cols, "controllable_load_kW_after")

col_gas = pick_col("Gas [kWh/Intervall]", cols, "gas_kWh_per_interval")
col_water = pick_col("Wasser [L/Intervall]", cols, "water_L_per_interval")
col_heat = pick_col("Wärme [kWh_th/Intervall]", cols, "heat_kWh_per_interval")

# -----------------------------
# Main UI
# -----------------------------
st.title("Visualisierung iMSys: Energieflüsse & netzdienliches Schalten")

min_ts = df["timestamp"].min()
max_ts = df["timestamp"].max()

c1, c2 = st.columns([2, 1])
with c1:
    # step: try to infer data frequency; fallback 15min
    try:
        step_sec = int(pd.Series(df["timestamp"]).diff().dt.total_seconds().median())
        if not step_sec or step_sec <= 0:
            step_sec = 900
    except Exception:
        step_sec = 900

    start_ts, end_ts = st.slider(
        "Zeitraum auswählen",
        min_value=min_ts.to_pydatetime(),
        max_value=max_ts.to_pydatetime(),
        value=(min_ts.to_pydatetime(), max_ts.to_pydatetime()),
        step=timedelta(seconds=step_sec),
    )
with c2:
    st.metric("Datenpunkte", f"{len(df):,}".replace(",", "."))

mask = (df["timestamp"] >= pd.Timestamp(start_ts)) & (df["timestamp"] <= pd.Timestamp(end_ts))
dff = df.loc[mask].copy()

if dff.empty:
    st.warning("Keine Daten im gewählten Zeitraum.")
    st.stop()

def energy_kwh(series_kw, timestamps):
    if series_kw is None:
        return None
    ts = pd.to_datetime(timestamps)
    dt_hours = ts.diff().dt.total_seconds().median() / 3600.0
    if pd.isna(dt_hours) or dt_hours <= 0:
        return None
    return float(np.nansum(series_kw) * dt_hours)

pv_kwh = energy_kwh(dff[col_pv] if col_pv else None, dff["timestamp"])
imp_kwh = energy_kwh(dff[col_import_after] if col_import_after else None, dff["timestamp"])
exp_kwh = energy_kwh(dff[col_export_after] if col_export_after else None, dff["timestamp"])

dim_mean = float(np.nanmean(dff[col_dim])) if col_dim else None
dim_points = int(np.sum(dff[col_dim] > 0)) if col_dim else 0

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric("PV-Erzeugung (∑ kWh)", "-" if pv_kwh is None else f"{pv_kwh:,.0f}".replace(",", "."))
with kpi2:
    st.metric("Netz-Import (∑ kWh)", "-" if imp_kwh is None else f"{imp_kwh:,.0f}".replace(",", "."))
with kpi3:
    st.metric("Netz-Export (∑ kWh)", "-" if exp_kwh is None else f"{exp_kwh:,.0f}".replace(",", "."))
with kpi4:
    st.metric("Dimmen", "-" if dim_mean is None else f"Ø {dim_mean:.1f}% | Punkte>0: {dim_points}")

st.divider()

left, right = st.columns([2, 1])

with left:
    st.subheader("Zeitreihen: Stromflüsse")
    ts_df = pd.DataFrame({"timestamp": dff["timestamp"]})

    if col_pv: ts_df["PV [kW]"] = dff[col_pv]
    if col_load_before: ts_df["Last vor [kW]"] = dff[col_load_before]
    if col_load_after: ts_df["Last nach [kW]"] = dff[col_load_after]
    if col_import_after: ts_df["Import nach [kW]"] = dff[col_import_after]
    if col_export_after: ts_df["Export nach [kW]"] = dff[col_export_after]

    fig = go.Figure()
    for c in ts_df.columns:
        if c == "timestamp":
            continue
        fig.add_trace(go.Scatter(x=ts_df["timestamp"], y=ts_df[c], mode="lines", name=c))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="kW")
    st.plotly_chart(fig, use_container_width=True)

    if col_ctrl_before or col_ctrl_after or col_dim:
        st.subheader("Zeitreihen: steuerbare Last & Dimmbefehl")
        ctrl_df = pd.DataFrame({"timestamp": dff["timestamp"]})
        if col_ctrl_before: ctrl_df["steuerbar vor [kW]"] = dff[col_ctrl_before]
        if col_ctrl_after: ctrl_df["steuerbar nach [kW]"] = dff[col_ctrl_after]
        if col_dim: ctrl_df["Dimmbefehl [%]"] = dff[col_dim]

        fig2 = go.Figure()
        for c in ctrl_df.columns:
            if c == "timestamp":
                continue
            fig2.add_trace(go.Scatter(x=ctrl_df["timestamp"], y=ctrl_df[c], mode="lines", name=c))
        fig2.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig2, use_container_width=True)

with right:
    st.subheader("Sankey: Momentaufnahme")
    row = st.slider("Zeitpunkt (Index)", 0, len(dff) - 1, len(dff) - 1)

    pv = float(dff.iloc[row][col_pv]) if col_pv else 0.0
    load = float(dff.iloc[row][col_load_after]) if col_load_after else (float(dff.iloc[row][col_load_before]) if col_load_before else 0.0)
    imp = float(dff.iloc[row][col_import_after]) if col_import_after else 0.0
    exp = float(dff.iloc[row][col_export_after]) if col_export_after else 0.0

    st.caption(f"Zeitpunkt: {pd.to_datetime(dff.iloc[row]['timestamp']).strftime('%Y-%m-%d %H:%M')}")
    st.plotly_chart(sankey_flows(pv=pv, grid_import=imp, grid_export=exp, building_load=load), use_container_width=True)

    st.subheader("Steuerbefehle")
    if col_dim:
        dim_now = float(dff.iloc[row][col_dim])
        st.metric("Dimmbefehl aktuell", f"{dim_now:.1f}%")
        st.caption(
            "In dieser Demo wirkt der Befehl als prozentuale Reduktion der steuerbaren Last. "
            "Für reale Systeme empfiehlt sich ein separates Command-Log (Command-ID, Ziel, Dauer, Ack)."
        )
    else:
        st.info("Keine Dimmbefehl-Spalte gemappt (dim_command_pct).")

st.divider()

st.subheader("Submetering über IoT-Gateway: Gas / Wasser / Wärme")
sub_cols = st.columns(3)

def plot_single_series(col_name, title, unit):
    if col_name is None:
        st.info(f"{title}: keine Spalte gemappt.")
        return
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dff["timestamp"], y=dff[col_name], mode="lines", name=f"{title} [{unit}]"))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), yaxis_title=unit)
    st.plotly_chart(fig, use_container_width=True)

with sub_cols[0]:
    plot_single_series(col_gas, "Gas", "kWh/Intervall")
with sub_cols[1]:
    plot_single_series(col_water, "Wasser", "L/Intervall")
with sub_cols[2]:
    plot_single_series(col_heat, "Wärme", "kWh_th/Intervall")

st.divider()

st.subheader("Datenexport (gefilterter Zeitraum)")
exp_df = dff.copy()
cols_order = ["timestamp"] + [c for c in exp_df.columns if c != "timestamp"]
exp_df = exp_df[cols_order]
csv_bytes = exp_df.to_csv(index=False).encode("utf-8")
st.download_button("CSV herunterladen", data=csv_bytes, file_name="imsys_export.csv", mime="text/csv")

with st.expander("CSV-Spaltenbeispiel (Minimal)"):
    st.code(
        "timestamp,pv_gen_kW,building_load_kW_after,grid_import_kW_after,grid_export_kW_after,dim_command_pct\n"
        "2026-02-03 08:00:00,3.2,18.4,15.2,0.0,0\n"
        "2026-02-03 08:15:00,4.1,17.8,13.7,0.0,10\n",
        language="text",
    )
