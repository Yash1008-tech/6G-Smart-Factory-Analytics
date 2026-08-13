import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="6G Smart Factory Analytics",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path(__file__).parent / "data" / "manufacturing_data.csv"

# -----------------------------
# Data loading and feature logic
# -----------------------------
@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    # Normalize column names and strip whitespace
    df.columns = df.columns.str.strip()

    # Ensure Machine_ID exists and is string
    if "Machine_ID" in df.columns:
        df["Machine_ID"] = df["Machine_ID"].astype(str)

    # Build a DateTime column robustly: accept either 'Timestamp' or 'Time' or only 'Date'
    time_col = None
    if "Timestamp" in df.columns:
        time_col = "Timestamp"
    elif "Time" in df.columns:
        time_col = "Time"

    if "Date" in df.columns and time_col is not None:
        df["DateTime"] = pd.to_datetime(
            df["Date"].astype(str) + " " + df[time_col].astype(str),
            dayfirst=True,
            errors="coerce",
        )
    elif "Date" in df.columns:
        df["DateTime"] = pd.to_datetime(df["Date"].astype(str), dayfirst=True, errors="coerce")
    else:
        # No date information available
        df["DateTime"] = pd.NaT

    numeric_cols = [
        "Temperature_C",
        "Vibration_Hz",
        "Power_Consumption_kW",
        "Network_Latency_ms",
        "Packet_Loss_%",
        "Quality_Control_Defect_Rate_%",
        "Production_Speed_units_per_hr",
        "Predictive_Maintenance_Score",
        "Error_Rate_%",
    ]
    # Coerce listed numeric columns if they exist; handle typo-safe column names
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # Some datasets may have a percent column named with or without trailing commas/typos
    if "Error_Rate_%" not in df.columns and "Error_Rate_,%" in df.columns:
        df["Error_Rate_%"] = pd.to_numeric(df["Error_Rate_,%"], errors="coerce")

    return (
        df.dropna(subset=["DateTime"]) if "DateTime" in df.columns else df
    ).sort_values("DateTime", na_position="last").reset_index(drop=True)


def percentile_score(series, higher_is_better=True):
    """Convert a metric to a 0-100 relative score using its percentile rank."""
    s = pd.to_numeric(series, errors="coerce")
    score = s.rank(pct=True, method="average") * 100
    return score if higher_is_better else 100 - score


def add_features(df):
    out = df.copy()

    def s(col):
        return pd.to_numeric(out[col], errors="coerce") if col in out.columns else pd.Series(np.nan, index=out.index)

    # Relative diagnostic components. Use safe series getters so missing columns don't crash.
    out["Maintenance_Readiness_Score"] = (s("Predictive_Maintenance_Score").clip(0, 1) * 100)
    out["Quality_Score"] = percentile_score(s("Quality_Control_Defect_Rate_%"), higher_is_better=False)
    out["Error_Score"] = percentile_score(s("Error_Rate_%"), higher_is_better=False)
    out["Network_Latency_Score"] = percentile_score(s("Network_Latency_ms"), higher_is_better=False)
    out["Packet_Loss_Score"] = percentile_score(s("Packet_Loss_%"), higher_is_better=False)
    out["Production_Score"] = percentile_score(s("Production_Speed_units_per_hr"), higher_is_better=True)

    # Sensor extremeness: observations near the dataset median are treated
    # as less anomalous than observations toward either tail.
    sensor_scores = []
    for col in ["Temperature_C", "Vibration_Hz", "Power_Consumption_kW"]:
        series = s(col)
        # rank handles NaN by leaving NaN
        rank = series.rank(pct=True, method="average")
        extremeness = (rank - 0.5).abs() * 2
        sensor_scores.append((1 - extremeness) * 100)
    if sensor_scores:
        # stack into array; may contain NaN, use nanmean
        out["Sensor_Stability_Score"] = np.nanmean(np.vstack(sensor_scores), axis=0)
    else:
        out["Sensor_Stability_Score"] = np.nan

    # Compose Machine Health Index from components; handle missing values by computing with available components
    components = [
        (0.25, "Maintenance_Readiness_Score"),
        (0.15, "Quality_Score"),
        (0.15, "Error_Score"),
        (0.10, "Network_Latency_Score"),
        (0.05, "Packet_Loss_Score"),
        (0.15, "Production_Score"),
        (0.15, "Sensor_Stability_Score"),
    ]
    # Weighted sum but skip NaNs by computing numerator/denominator
    vals = pd.DataFrame({name: pd.to_numeric(out[name], errors="coerce") for _, name in components})
    weights = np.array([w for w, _ in components])
    # Multiply, ignoring NaN contributions
    weighted = vals.mul(weights, axis=1)
    out_vals = weighted.sum(axis=1)
    # compute sum of weights where value is not NaN
    valid_weights = (~vals.isna()).mul(weights).sum(axis=1)
    out["Machine_Health_Index"] = (out_vals / valid_weights.replace(0, np.nan)).clip(0, 100)

    # Network reliability
    nl = pd.to_numeric(out.get("Network_Latency_Score", pd.Series(np.nan)), errors="coerce")
    pl = pd.to_numeric(out.get("Packet_Loss_Score", pd.Series(np.nan)), errors="coerce")
    out["Network_Reliability_Score"] = (0.65 * nl + 0.35 * pl).clip(0, 100)

    out["Defect_Density_per_1000_units"] = pd.to_numeric(out.get("Quality_Control_Defect_Rate_%", pd.Series(np.nan)), errors="coerce") * 10
    out["Health_Status"] = pd.cut(
        pd.to_numeric(out["Machine_Health_Index"], errors="coerce"),
        bins=[-np.inf, 40, 60, 80, np.inf],
        labels=["Critical", "Attention", "Watch", "Healthy"],
        right=False,
    )

    return out


def status_counts(df):
    # Robustly produce a DataFrame with columns ["Efficiency_Status", "Count"]
    order = ["High", "Medium", "Low"]
    col = "Efficiency_Status"
    if col not in df.columns:
        return pd.DataFrame(columns=[col, "Count"])

    ser = df[col].astype(str)
    vc = ser.value_counts()
    # Reindex to ensure consistent order and include zeros
    vc = vc.reindex(order).fillna(0)
    out = vc.rename_axis(col).reset_index(name="Count")
    return out


def kpi_delta(value, reference):
    return f"{value - reference:+.1f}"


def require_columns(df, cols, context="operation"):
    """Return True if all cols present in df; otherwise show a warning and return False."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        st.warning(f"Skipping {context}: missing columns: {missing}")
        return False
    return True


def safe_plotly_chart(build_fig_fn, df_for_check, required_cols, key, empty_message=None):
    """Helper to check prerequisites for a Plotly chart and render it safely."""
    if not require_columns(df_for_check, required_cols, context=key):
        return
    if df_for_check.empty:
        if empty_message:
            st.info(empty_message)
        return
    try:
        fig = build_fig_fn()
        st.plotly_chart(fig, width="stretch", key=key)
    except Exception as e:
        st.error(f"Failed to render chart ({key}): {e}")


def normalize_series_for_scoring(s: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Normalize a pandas Series to 0-100. If no variation, return 50 for all entries."""
    s_num = pd.to_numeric(s, errors="coerce")
    valid = s_num.dropna()
    if valid.empty or valid.nunique() <= 1:
        return pd.Series(50.0, index=s.index)
    lo = valid.min()
    hi = valid.max()
    if hi == lo:
        return pd.Series(50.0, index=s.index)
    if higher_is_better:
        scaled = (s_num - lo) / (hi - lo) * 100
    else:
        scaled = (hi - s_num) / (hi - lo) * 100
    return scaled.fillna(50.0)


def compute_machine_health_summary(df):
    """Compute machine-level aggregated metrics and a robust Machine Health Index (0-100).

    Returns a DataFrame with Machine_ID, component scores, Health_Index, Health_Status.
    """
    if "Machine_ID" not in df.columns:
        return pd.DataFrame()

    # Aggregate raw metrics to machine-level means
    agg_cols = {
        "Temperature_C": ("Temperature_C", "mean"),
        "Vibration_Hz": ("Vibration_Hz", "mean"),
        "Power_Consumption_kW": ("Power_Consumption_kW", "mean"),
        "Network_Latency_ms": ("Network_Latency_ms", "mean"),
        "Packet_Loss_%": ("Packet_Loss_%", "mean"),
        "Quality_Control_Defect_Rate_%": ("Quality_Control_Defect_Rate_%", "mean"),
        "Production_Speed_units_per_hr": ("Production_Speed_units_per_hr", "mean"),
        "Predictive_Maintenance_Score": ("Predictive_Maintenance_Score", "mean"),
        "Error_Rate_%": ("Error_Rate_%", "mean"),
        "Network_Reliability_Score": ("Network_Reliability_Score", "mean"),
        "Sensor_Stability_Score": ("Sensor_Stability_Score", "mean"),
    }

    # Only include columns that actually exist in df
    used = {k: v for k, v in agg_cols.items() if v[0] in df.columns}
    if not used:
        return pd.DataFrame()

    grouped = df.groupby("Machine_ID").agg(**{k: v for k, v in used.items()}).reset_index()

    # Prepare component series for normalization
    # Directionality: higher is better for production, maintenance, network reliability, sensor stability
    comps = {}
    # Maintenance readiness (0-1 -> scale to 0-100)
    if "Predictive_Maintenance_Score" in grouped.columns:
        comps["Maintenance_Readiness_Score"] = pd.to_numeric(grouped["Predictive_Maintenance_Score"], errors="coerce").clip(0, 1) * 100
    # Quality (defect rate) -> lower is better
    if "Quality_Control_Defect_Rate_%" in grouped.columns:
        comps["Quality_Score"] = normalize_series_for_scoring(grouped["Quality_Control_Defect_Rate_%"], higher_is_better=False)
    # Error rate -> lower better
    if "Error_Rate_%" in grouped.columns:
        comps["Error_Score"] = normalize_series_for_scoring(grouped["Error_Rate_%"], higher_is_better=False)
    # Network reliability -> higher better
    if "Network_Reliability_Score" in grouped.columns:
        comps["Network_Reliability_Score"] = normalize_series_for_scoring(grouped["Network_Reliability_Score"], higher_is_better=True)
    else:
        # fallback: use latency/packet loss if present to compose a reliability proxy
        if set(["Network_Latency_ms", "Packet_Loss_%"]).issubset(grouped.columns):
            lat_score = normalize_series_for_scoring(grouped["Network_Latency_ms"], higher_is_better=False)
            pl_score = normalize_series_for_scoring(grouped["Packet_Loss_%"], higher_is_better=False)
            comps["Network_Reliability_Score"] = (0.65 * lat_score + 0.35 * pl_score)
    # Packet loss score individually
    if "Packet_Loss_%" in grouped.columns:
        comps["Packet_Loss_Score"] = normalize_series_for_scoring(grouped["Packet_Loss_%"], higher_is_better=False)
    # Production -> higher better
    if "Production_Speed_units_per_hr" in grouped.columns:
        comps["Production_Score"] = normalize_series_for_scoring(grouped["Production_Speed_units_per_hr"], higher_is_better=True)
    # Sensor stability (the higher the better)
    if "Sensor_Stability_Score" in grouped.columns:
        comps["Sensor_Stability_Score"] = normalize_series_for_scoring(grouped["Sensor_Stability_Score"], higher_is_better=True)
    # Temperature, Vibration, Power -> higher worse
    if "Temperature_C" in grouped.columns:
        comps["Temperature_Score"] = normalize_series_for_scoring(grouped["Temperature_C"], higher_is_better=False)
    if "Vibration_Hz" in grouped.columns:
        comps["Vibration_Score"] = normalize_series_for_scoring(grouped["Vibration_Hz"], higher_is_better=False)
    if "Power_Consumption_kW" in grouped.columns:
        comps["Power_Score"] = normalize_series_for_scoring(grouped["Power_Consumption_kW"], higher_is_better=False)

    # Build a result DataFrame and include aggregated raw metrics with friendly aliases
    res = grouped[["Machine_ID"]].copy()
    # Add alias columns expected by the UI
    alias_map = {
        "Temperature_C": "Temperature",
        "Vibration_Hz": "Vibration",
        "Power_Consumption_kW": "Power",
        "Error_Rate_%": "Error_Rate",
        "Quality_Control_Defect_Rate_%": "Defect_Rate",
        "Production_Speed_units_per_hr": "Production_Speed",
        "Network_Reliability_Score": "Network_Reliability",
        "Predictive_Maintenance_Score": "Maintenance_Readiness",
    }
    for src, alias in alias_map.items():
        if src in grouped.columns:
            res[alias] = grouped[src].values
    for name, series in comps.items():
        res[name] = series.values

    # Weights (sum to 1.0) - mirror original intention but applied to machine-level components
    weights = {
        "Maintenance_Readiness_Score": 0.25,
        "Quality_Score": 0.15,
        "Error_Score": 0.15,
        "Network_Reliability_Score": 0.10,
        "Packet_Loss_Score": 0.05,
        "Production_Score": 0.15,
        "Sensor_Stability_Score": 0.15,
    }

    # Compute weighted sum using available components; missing components are ignored and weights re-normalized
    avail = [k for k in weights.keys() if k in res.columns]
    if not avail:
        res["Health_Index"] = 50.0
    else:
        w = np.array([weights[k] for k in avail], dtype=float)
        # renormalize
        w = w / w.sum()
        vals = res[avail].to_numpy(dtype=float)
        res["Health_Index"] = np.nansum(vals * w, axis=1)
    res["Health_Index"] = np.clip(res["Health_Index"], 0, 100)

    # Health_Status per requirement 12
    res["Health_Status"] = pd.cut(
        res["Health_Index"],
        bins=[-np.inf, 60, 80, np.inf],
        labels=["Attention", "Watch", "Healthy"],
        right=False,
    )

    return res


# -----------------------------
# Global processing (compute once from the complete dataset)
# -----------------------------
# Load full dataset and compute derived features once
df_full = add_features(load_data(DATA_PATH))

# Compute machine-level health summary from the COMPLETE dataset (global reference)
global_machine_summary = compute_machine_health_summary(df_full)

# Map global machine-level Health_Index and Health_Status back to the full row-level dataframe
if not global_machine_summary.empty and "Machine_ID" in df_full.columns:
    global_mapping_index = dict(zip(global_machine_summary["Machine_ID"], global_machine_summary["Health_Index"]))
    global_mapping_status = dict(zip(global_machine_summary["Machine_ID"], global_machine_summary["Health_Status"]))
    # Create columns on the full dataframe so they are available regardless of filters
    df_full["Machine_Health_Index"] = df_full["Machine_ID"].map(global_mapping_index)
    df_full["Health_Status"] = df_full["Machine_ID"].map(global_mapping_status)
else:
    # Ensure columns exist even if no Machine_ID present
    df_full["Machine_Health_Index"] = np.nan
    df_full["Health_Status"] = pd.Categorical([None] * len(df_full))

# From here on, treat df_full as the canonical dataset and apply user filters to it
df = df_full.copy()

# -----------------------------
# Header
# -----------------------------
st.title("🏭 Manufacturing Process Health & Operational Efficiency")
st.caption("6G-Enabled Smart Factory Diagnostic Intelligence Layer")

# -----------------------------
# Sidebar filters
# -----------------------------
with st.sidebar:
    st.header("🔎 Factory Filters")

    if "Machine_ID" in df.columns:
        try:
            machine_options = sorted(df["Machine_ID"].dropna().unique(), key=lambda x: int(x))
        except Exception:
            machine_options = sorted([str(x) for x in df["Machine_ID"].dropna().unique()])
    else:
        machine_options = []
    selected_machines = st.multiselect(
        "Machine",
        machine_options,
        default=[],
        help="Leave empty to include all machines.",
    )

    if "Operation_Mode" in df.columns:
        mode_options = sorted(df["Operation_Mode"].dropna().unique())
    else:
        mode_options = []
    selected_modes = st.multiselect(
        "Operation Mode",
        mode_options,
        default=[],
        help="Leave empty to include all operation modes.",
    )

    efficiency_options = ["High", "Medium", "Low"]
    selected_efficiency = st.multiselect(
        "Efficiency Status",
        efficiency_options,
        default=[],
        help="Optional filter for High / Medium / Low efficiency.",
    )

    # Date range defaults: if DateTime missing or all NaT, use today's date
    if "DateTime" in df.columns and not df["DateTime"].dropna().empty:
        min_date = pd.to_datetime(df["DateTime"]).min().date()
        max_date = pd.to_datetime(df["DateTime"]).max().date()
    else:
        today = pd.Timestamp.now().date()
        min_date = today
        max_date = today
    date_range = st.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

# -----------------------------
# Apply filters to the precomputed global dataframe
# -----------------------------
filtered = df.copy()

if selected_machines:
    filtered = filtered[filtered["Machine_ID"].isin(selected_machines)]
if selected_modes:
    filtered = filtered[filtered["Operation_Mode"].isin(selected_modes)]
if selected_efficiency:
    filtered = filtered[filtered["Efficiency_Status"].isin(selected_efficiency)]

if isinstance(date_range, tuple) and len(date_range) == 2:
    start = pd.Timestamp(date_range[0])
    end = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    filtered = filtered[(filtered["DateTime"] >= start) & (filtered["DateTime"] <= end)]

if filtered.empty:
    st.warning("No records match the selected filters. Please widen the filters.")
    st.stop()

# Use the precomputed global machine summary, but restrict to machines present in the filtered view
if not global_machine_summary.empty and "Machine_ID" in filtered.columns:
    machines_in_view = filtered["Machine_ID"].dropna().unique().tolist()
    # machine_summary for display is the global summary restricted to the machines currently visible
    machine_summary = global_machine_summary[global_machine_summary["Machine_ID"].isin(machines_in_view)].copy()
else:
    machine_summary = pd.DataFrame()

# -----------------------------
# Navigation
# -----------------------------
tabs = st.tabs(
    [
        "🏠 Factory Overview",
        "🩺 Machine Health",
        "⚙️ Production & Quality",
        "📡 6G Network Health",
        "📊 Efficiency Diagnostics",
        "🔬 Cross-Metric Analysis",
    ]
)

# -----------------------------
# 1. Factory Overview
# -----------------------------
with tabs[0]:
    st.subheader("Factory Health Overview")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Records", f"{len(filtered):,}")
    c2.metric("Machines", f"{filtered['Machine_ID'].nunique():,}")
    # Use machine-level mean Health_Index where available (from global machine_summary restricted to view)
    if not machine_summary.empty:
        c3.metric("Health Index", f"{machine_summary['Health_Index'].mean():.1f}/100")
    else:
        c3.metric("Health Index", f"{pd.to_numeric(filtered.get('Machine_Health_Index', pd.Series([np.nan]))).mean():.1f}/100")
    c4.metric(
        "Production Speed",
        f"{filtered['Production_Speed_units_per_hr'].mean():.1f} u/hr",
    )
    c5.metric(
        "Defect Rate",
        f"{filtered['Quality_Control_Defect_Rate_%'].mean():.2f}%",
    )
    c6.metric(
        "Network Reliability",
        f"{filtered['Network_Reliability_Score'].mean():.1f}/100",
    )

    st.info(
        "Diagnostic note: Health and Network scores are dataset-relative analytical "
        "benchmarks. They are not certified engineering safety limits."
    )

    left, right = st.columns(2)

    with left:
        eff = status_counts(filtered)
        def _build_eff_fig():
            # Ensure eff has the expected columns
            if eff.empty or "Efficiency_Status" not in eff.columns or "Count" not in eff.columns:
                # Return an empty figure with a message
                fig = go.Figure()
                fig.update_layout(title="No efficiency status data to display")
                return fig
            return px.pie(
                eff,
                names="Efficiency_Status",
                values="Count",
                hole=0.58,
                title="Efficiency Status Distribution",
            )

        safe_plotly_chart(
            _build_eff_fig,
            eff,
            required_cols=["Efficiency_Status", "Count"],
            key="overview_efficiency_pie",
            empty_message="No efficiency status data to display.",
        )

    with right:
        # Health status distribution
        if "Health_Status" in filtered.columns:
            health = (
                filtered.groupby("Health_Status", observed=False)
                .size()
                .reindex(["Healthy", "Watch", "Attention", "Critical"])
                .fillna(0)
                .reset_index(name="Count")
            )

            def _build_health_fig():
                if health.empty or "Health_Status" not in health.columns or "Count" not in health.columns:
                    fig = go.Figure()
                    fig.update_layout(title="No health status data to display")
                    return fig
                return px.bar(
                    health,
                    x="Health_Status",
                    y="Count",
                    title="Diagnostic Health Status Distribution",
                    text_auto=True,
                )

            safe_plotly_chart(
                _build_health_fig,
                health,
                required_cols=["Health_Status", "Count"],
                key="overview_health_status",
                empty_message="No health status data to display.",
            )
        else:
            st.info("Health status column not available in the data.")

    st.markdown("### Factory Operating Snapshot")
    gb_col = "Operation_Mode" if "Operation_Mode" in filtered.columns else None
    if gb_col is None:
        # create a single-row snapshot over all data
        snapshot = (
            filtered.agg(
                Records=("Machine_ID", "size") if "Machine_ID" in filtered.columns else ("DateTime", "size"),
                Machines=("Machine_ID", "nunique") if "Machine_ID" in filtered.columns else ("DateTime", "nunique"),
                Health_Index=("Machine_Health_Index", "mean"),
                Production_Speed=("Production_Speed_units_per_hr", "mean"),
                Defect_Rate=("Quality_Control_Defect_Rate_%", "mean"),
                Error_Rate=("Error_Rate_%", "mean"),
                Network_Reliability=("Network_Reliability_Score", "mean"),
            )
        )
        # convert Series to one-row DataFrame
        snapshot = snapshot.to_frame().T
    else:
        snapshot = (
            filtered.groupby(gb_col)
            .agg(
                Records=("Machine_ID", "size") if "Machine_ID" in filtered.columns else (gb_col, "size"),
                Machines=("Machine_ID", "nunique") if "Machine_ID" in filtered.columns else (gb_col, "nunique"),
                Health_Index=("Machine_Health_Index", "mean"),
                Production_Speed=("Production_Speed_units_per_hr", "mean"),
                Defect_Rate=("Quality_Control_Defect_Rate_%", "mean"),
                Error_Rate=("Error_Rate_%", "mean"),
                Network_Reliability=("Network_Reliability_Score", "mean"),
            )
            .reset_index()
            .sort_values("Health_Index", ascending=False)
        )

    st.dataframe(snapshot.round(2), width="stretch", hide_index=True)

# -----------------------------
# 2. Machine Health
# -----------------------------
with tabs[1]:
    st.subheader("Machine Health Dashboard")
    if not machine_summary.empty:
        ms = machine_summary.copy().sort_values("Health_Index", ascending=True)

        def _build_machine_health():
            fig = px.bar(
                ms,
                x="Health_Index",
                y="Machine_ID",
                orientation="h",
                color="Health_Status",
                title="Machine Health Ranking — Lower Scores Need Attention",
                hover_data=[col for col in ms.columns if col not in ["Machine_ID"]],
            )
            for x_val, label in [(60, "Attention boundary"), (80, "Watch boundary")]:
                fig.add_vline(x=x_val, line_dash="dash", annotation_text=label)
            return fig

        safe_plotly_chart(_build_machine_health, ms, ["Machine_ID", "Health_Index", "Health_Status"], key="machine_health_ranking")
    else:
        st.info("Machine-level views require a 'Machine_ID' column and sufficient data to compute scores.")
    # Diagnostic summary for machine health
    if not machine_summary.empty:
        with st.expander("Health diagnostics (machine-level)"):
            n = len(machine_summary)
            mn = machine_summary["Health_Index"].min()
            mx = machine_summary["Health_Index"].max()
            mean = machine_summary["Health_Index"].mean()
            counts = machine_summary["Health_Status"].value_counts(dropna=False).to_dict()
            st.write(f"Machines: {n}")
            st.write(f"Min Health_Index: {mn:.2f}")
            st.write(f"Max Health_Index: {mx:.2f}")
            st.write(f"Mean Health_Index: {mean:.2f}")
            st.write("Status counts:")
            st.json(counts)

    st.markdown("### Investigate One Machine")
    if "Machine_ID" in filtered.columns:
        try:
            machine_select_options = sorted(filtered["Machine_ID"].dropna().unique(), key=lambda x: int(x))
        except Exception:
            machine_select_options = sorted([str(x) for x in filtered["Machine_ID"].dropna().unique()])
        selected_machine = st.selectbox(
            "Machine to inspect",
            machine_select_options,
            key="machine_inspect",
        )
        md = filtered[filtered["Machine_ID"] == selected_machine].sort_values("DateTime")

        # If machine_summary contains the selected machine, use it; otherwise fallback to aggregated row-level values
        if not machine_summary.empty and selected_machine in machine_summary["Machine_ID"].values:
            one_row = machine_summary[machine_summary["Machine_ID"] == selected_machine].iloc[0]
            # Use alias names if present
            a_val = one_row.get("Health_Index", np.nan)
            b_val = one_row.get("Production_Speed", np.nan)
            c_val = one_row.get("Defect_Rate", np.nan)
            d_val = one_row.get("Network_Reliability", np.nan)
        else:
            # fallback to row-level aggregated metrics
            agg = md.agg(
                Health_Index=("Machine_Health_Index", "mean"),
                Production_Speed=("Production_Speed_units_per_hr", "mean"),
                Defect_Rate=("Quality_Control_Defect_Rate_%", "mean"),
                Network_Reliability=("Network_Reliability_Score", "mean"),
            )
            a_val = agg["Health_Index"]
            b_val = agg["Production_Speed"]
            c_val = agg["Defect_Rate"]
            d_val = agg["Network_Reliability"]

        a, b, c, d = st.columns(4)
        a.metric("Health Index", f"{a_val:.1f}/100")
        b.metric("Production", f"{b_val:.1f} u/hr")
        c.metric("Defect Rate", f"{c_val:.2f}%")
        d.metric("Network", f"{d_val:.1f}/100")

        metric_map = {
            "Temperature": "Temperature_C",
            "Vibration": "Vibration_Hz",
            "Power": "Power_Consumption_kW",
            "Error Rate": "Error_Rate_%",
            "Defect Rate": "Quality_Control_Defect_Rate_%",
            "Production Speed": "Production_Speed_units_per_hr",
            "Network Latency": "Network_Latency_ms",
        }
        selected_metrics = st.multiselect(
            "Trend metrics",
            list(metric_map.keys()),
            default=["Temperature", "Vibration", "Error Rate"],
            key="machine_metrics",
        )
        if selected_metrics:
            cols = [metric_map[x] for x in selected_metrics if metric_map[x] in md.columns]
            if cols:
                # Build a multi-axis Plotly figure so Temperature, Vibration, and Error Rate are readable
                fig = go.Figure()

                # Helper to add a trace with optional yaxis assignment
                def add_trace_for(col_name, display_name, yaxis_name="y", mode="lines"):
                    fig.add_trace(
                        go.Scatter(
                            x=md["DateTime"],
                            y=md[col_name],
                            mode=mode,
                            name=display_name,
                            yaxis=yaxis_name,
                        )
                    )

                # Map metric columns to axes:
                # - Temperature_C -> left y-axis (y)
                # - Vibration_Hz -> right y-axis (y2)
                # - Error_Rate_% -> additional right axis (y3) slightly offset
                # Other selected metrics will use the primary y-axis.
                axis_used = {"y": False, "y2": False, "y3": False}
                for metric_key in selected_metrics:
                    col = metric_map.get(metric_key)
                    if col not in md.columns:
                        continue
                    if metric_key == "Temperature":
                        add_trace_for(col, "Temperature (C)", yaxis_name="y")
                        axis_used["y"] = True
                    elif metric_key == "Vibration":
                        add_trace_for(col, "Vibration (Hz)", yaxis_name="y2")
                        axis_used["y2"] = True
                    elif metric_key == "Error Rate":
                        add_trace_for(col, "Error Rate (%)", yaxis_name="y3")
                        axis_used["y3"] = True
                    else:
                        # default: primary axis
                        add_trace_for(col, metric_key, yaxis_name="y")
                        axis_used["y"] = True

                # Configure layout for multiple y-axes only if they are used
                layout_kwargs = dict(
                    title=f"Machine {selected_machine} — Operational Trends",
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )

                # Primary y-axis (left) - only add title if used
                if axis_used["y"]:
                    layout_kwargs["yaxis"] = dict(title="Primary metric")
                # Secondary y-axis (right) for Vibration
                if axis_used["y2"]:
                    layout_kwargs["yaxis2"] = dict(
                        title="Vibration (Hz)",
                        overlaying="y",
                        side="right",
                        position=0.98,
                    )
                # Third axis (right, slightly left of yaxis2) for Error Rate
                if axis_used["y3"]:
                    # position slightly left of yaxis2 so both labels are readable
                    layout_kwargs["yaxis3"] = dict(
                        title="Error Rate (%)",
                        overlaying="y",
                        side="right",
                        position=0.88,
                    )

                fig.update_layout(**layout_kwargs)

                st.plotly_chart(fig, width="stretch", key="machine_trends")
            else:
                st.info("Selected metrics are not available for this machine.")
        else:
            st.info("No trend metrics selected.")

        st.dataframe(machine_summary.round(2), width="stretch", hide_index=True)
    else:
        st.info("Machine-level views require a 'Machine_ID' column.")

# -----------------------------
# 3. Production & Quality
# -----------------------------
with tabs[2]:
    st.subheader("Production & Quality Diagnostics")

    machine_prod = (
        filtered.groupby("Machine_ID").agg(
            Production_Speed=("Production_Speed_units_per_hr", "mean"),
            Defect_Rate=("Quality_Control_Defect_Rate_%", "mean"),
            Error_Rate=("Error_Rate_%", "mean"),
            Health_Index=("Machine_Health_Index", "mean"),
        ).reset_index() if "Machine_ID" in filtered.columns else pd.DataFrame(columns=["Machine_ID","Production_Speed","Defect_Rate","Error_Rate","Health_Index"]) 
    )

    left, right = st.columns(2)

    with left:
        if not machine_prod.empty:
            fig = px.bar(
                machine_prod.sort_values("Production_Speed", ascending=False).head(15),
                x="Production_Speed",
                y="Machine_ID",
                orientation="h",
                title="Top 15 Machines by Production Speed",
                text_auto=".1f",
            )
            st.plotly_chart(fig, width="stretch", key="top_production")
        else:
            st.info("No machine-level production data available.")

    with right:
        if not machine_prod.empty:
            fig = px.bar(
                machine_prod.sort_values("Defect_Rate", ascending=False).head(15),
                x="Defect_Rate",
                y="Machine_ID",
                orientation="h",
                title="Top 15 Machines by Defect Rate",
                text_auto=".2f",
            )
            st.plotly_chart(fig, width="stretch", key="top_defect")
        else:
            st.info("No machine-level defect data available.")

    st.markdown("### Production Speed vs Defect Rate")
    # Aggregate to machine level so the diagnostic pattern is readable.
    if not machine_prod.empty:
        fig = px.scatter(
            machine_prod,
            x="Production_Speed",
            y="Defect_Rate",
            size="Error_Rate" if "Error_Rate" in machine_prod.columns else None,
            color="Health_Index" if "Health_Index" in machine_prod.columns else None,
            hover_name="Machine_ID",
            color_continuous_scale="Turbo",
            title="Machine-Level Production vs Quality",
            labels={
                "Production_Speed": "Average Production Speed (units/hr)",
                "Defect_Rate": "Average Defect Rate (%)",
                "Health_Index": "Health Index",
            },
        )
        st.plotly_chart(fig, width="stretch", key="machine_prod_quality")
    else:
        st.info("No machine-level production vs quality data available.")

    # Daily aggregated trends: require DateTime
    if "DateTime" in filtered.columns and not filtered["DateTime"].dropna().empty:
        daily = (
            filtered.set_index("DateTime")
            .resample("D")
            .agg(
                Production_Speed=("Production_Speed_units_per_hr", "mean"),
                Defect_Rate=("Quality_Control_Defect_Rate_%", "mean"),
                Error_Rate=("Error_Rate_%", "mean"),
            )
            .reset_index()
        )
        fig = go.Figure()
        if "Production_Speed" in daily.columns:
            fig.add_trace(go.Scatter(x=daily["DateTime"], y=daily["Production_Speed"], name="Production Speed"))
        if "Defect_Rate" in daily.columns:
            fig.add_trace(go.Scatter(x=daily["DateTime"], y=daily["Defect_Rate"], name="Defect Rate"))
        if "Error_Rate" in daily.columns:
            fig.add_trace(go.Scatter(x=daily["DateTime"], y=daily["Error_Rate"], name="Error Rate"))
        fig.update_layout(title="Daily Trends", xaxis_title="Date", yaxis_title="Value", hovermode="x unified")
        st.plotly_chart(fig, width="stretch", key="daily_trends")
    else:
        st.info("No DateTime data available for daily trends.")

# -----------------------------
# 4. 6G Network Health
# -----------------------------
with tabs[3]:
    st.subheader("6G Network Health Diagnostics")

    # Network-level aggregates
    net_cols = ["Network_Latency_ms", "Packet_Loss_%", "Network_Reliability_Score"]
    available_net_cols = [c for c in net_cols if c in filtered.columns]
    if available_net_cols:
        net_agg = filtered[available_net_cols].agg(["mean", "median", "std"]).T
        st.dataframe(net_agg.round(2), width="stretch")
    else:
        st.info("No network metrics available in the dataset.")

    # Latency distribution
    if "Network_Latency_ms" in filtered.columns:
        fig = px.histogram(filtered, x="Network_Latency_ms", nbins=50, title="Network Latency Distribution")
        st.plotly_chart(fig, width="stretch", key="latency_hist")
    else:
        st.info("Network latency not available.")

    # Packet loss distribution
    if "Packet_Loss_%" in filtered.columns:
        fig = px.histogram(filtered, x="Packet_Loss_%", nbins=50, title="Packet Loss Distribution")
        st.plotly_chart(fig, width="stretch", key="packet_loss_hist")
    else:
        st.info("Packet loss not available.")

# -----------------------------
# 5. Efficiency Diagnostics
# -----------------------------
with tabs[4]:
    st.subheader("Efficiency Diagnostics")

    eff = status_counts(filtered)
    if not eff.empty:
        fig = px.bar(eff, x="Efficiency_Status", y="Count", title="Efficiency Status Counts", text_auto=True)
        st.plotly_chart(fig, width="stretch", key="eff_counts")
    else:
        st.info("No efficiency status data available.")

    # Efficiency vs Health
    if "Efficiency_Status" in filtered.columns and "Machine_Health_Index" in filtered.columns:
        eff_map = {"High": 3, "Medium": 2, "Low": 1}
        filtered["_eff_numeric"] = filtered["Efficiency_Status"].map(eff_map).astype(float)
        fig = px.box(filtered, x="Efficiency_Status", y="Machine_Health_Index", points="all", title="Health Index by Efficiency Status")
        st.plotly_chart(fig, width="stretch", key="eff_vs_health")
        filtered.drop(columns=["_eff_numeric"], inplace=True, errors="ignore")
    else:
        st.info("Insufficient columns for efficiency vs health analysis.")

# -----------------------------
# 6. Cross-Metric Analysis
# -----------------------------
with tabs[5]:
    st.subheader("Cross-Metric Analysis")

    # Correlation heatmap for numeric columns
    numeric = filtered.select_dtypes(include=[np.number])
    if not numeric.empty:
        corr = numeric.corr()
        fig = px.imshow(corr, text_auto=True, title="Correlation Matrix (numeric features)")
        st.plotly_chart(fig, width="stretch", key="corr_matrix")
    else:
        st.info("No numeric columns available for correlation analysis.")

    # Scatter matrix for a few key metrics if present
    scatter_cols = [c for c in ["Machine_Health_Index", "Production_Speed_units_per_hr", "Quality_Control_Defect_Rate_%", "Error_Rate_%"] if c in filtered.columns]
    if len(scatter_cols) >= 2:
        color_arg = "Health_Status" if "Health_Status" in filtered.columns else None
        fig = px.scatter_matrix(filtered, dimensions=scatter_cols, color=color_arg, title="Scatter Matrix")
        st.plotly_chart(fig, width="stretch", key="scatter_matrix")
    else:
        st.info("Not enough metrics available for scatter matrix.")
