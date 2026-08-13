import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path(__file__).parents[1] / 'data' / 'manufacturing_data.csv'

def normalize_series_for_scoring(s: pd.Series, higher_is_better: bool = True) -> pd.Series:
    s_num = pd.to_numeric(s, errors='coerce')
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
    if 'Machine_ID' not in df.columns:
        return pd.DataFrame()
    agg_cols = {
        'Temperature_C': ('Temperature_C', 'mean'),
        'Vibration_Hz': ('Vibration_Hz', 'mean'),
        'Power_Consumption_kW': ('Power_Consumption_kW', 'mean'),
        'Network_Latency_ms': ('Network_Latency_ms', 'mean'),
        'Packet_Loss_%': ('Packet_Loss_%', 'mean'),
        'Quality_Control_Defect_Rate_%': ('Quality_Control_Defect_Rate_%', 'mean'),
        'Production_Speed_units_per_hr': ('Production_Speed_units_per_hr', 'mean'),
        'Predictive_Maintenance_Score': ('Predictive_Maintenance_Score', 'mean'),
        'Error_Rate_%': ('Error_Rate_%', 'mean'),
        'Network_Reliability_Score': ('Network_Reliability_Score', 'mean'),
        'Sensor_Stability_Score': ('Sensor_Stability_Score', 'mean'),
    }
    used = {k: v for k, v in agg_cols.items() if v[0] in df.columns}
    if not used:
        return pd.DataFrame()
    grouped = df.groupby('Machine_ID').agg(**{k: v for k, v in used.items()}).reset_index()
    comps = {}
    if 'Predictive_Maintenance_Score' in grouped.columns:
        comps['Maintenance_Readiness_Score'] = pd.to_numeric(grouped['Predictive_Maintenance_Score'], errors='coerce').clip(0,1)*100
    if 'Quality_Control_Defect_Rate_%' in grouped.columns:
        comps['Quality_Score'] = normalize_series_for_scoring(grouped['Quality_Control_Defect_Rate_%'], higher_is_better=False)
    if 'Error_Rate_%' in grouped.columns:
        comps['Error_Score'] = normalize_series_for_scoring(grouped['Error_Rate_%'], higher_is_better=False)
    if 'Network_Reliability_Score' in grouped.columns:
        comps['Network_Reliability_Score'] = normalize_series_for_scoring(grouped['Network_Reliability_Score'], higher_is_better=True)
    else:
        if set(['Network_Latency_ms','Packet_Loss_%']).issubset(grouped.columns):
            lat_score = normalize_series_for_scoring(grouped['Network_Latency_ms'], higher_is_better=False)
            pl_score = normalize_series_for_scoring(grouped['Packet_Loss_%'], higher_is_better=False)
            comps['Network_Reliability_Score'] = 0.65*lat_score + 0.35*pl_score
    if 'Packet_Loss_%' in grouped.columns:
        comps['Packet_Loss_Score'] = normalize_series_for_scoring(grouped['Packet_Loss_%'], higher_is_better=False)
    if 'Production_Speed_units_per_hr' in grouped.columns:
        comps['Production_Score'] = normalize_series_for_scoring(grouped['Production_Speed_units_per_hr'], higher_is_better=True)
    if 'Sensor_Stability_Score' in grouped.columns:
        comps['Sensor_Stability_Score'] = normalize_series_for_scoring(grouped['Sensor_Stability_Score'], higher_is_better=True)
    if 'Temperature_C' in grouped.columns:
        comps['Temperature_Score'] = normalize_series_for_scoring(grouped['Temperature_C'], higher_is_better=False)
    if 'Vibration_Hz' in grouped.columns:
        comps['Vibration_Score'] = normalize_series_for_scoring(grouped['Vibration_Hz'], higher_is_better=False)
    if 'Power_Consumption_kW' in grouped.columns:
        comps['Power_Score'] = normalize_series_for_scoring(grouped['Power_Consumption_kW'], higher_is_better=False)
    res = grouped[['Machine_ID']].copy()
    for name, series in comps.items():
        res[name] = series.values
    # add aliases
    alias_map = {
        'Temperature_C':'Temperature','Vibration_Hz':'Vibration','Power_Consumption_kW':'Power',
        'Error_Rate_%':'Error_Rate','Quality_Control_Defect_Rate_%':'Defect_Rate','Production_Speed_units_per_hr':'Production_Speed',
        'Network_Reliability_Score':'Network_Reliability','Predictive_Maintenance_Score':'Maintenance_Readiness'
    }
    for src, alias in alias_map.items():
        if src in grouped.columns:
            res[alias] = grouped[src].values
    weights = {
        'Maintenance_Readiness_Score':0.25,'Quality_Score':0.15,'Error_Score':0.15,'Network_Reliability_Score':0.10,
        'Packet_Loss_Score':0.05,'Production_Score':0.15,'Sensor_Stability_Score':0.15
    }
    avail = [k for k in weights.keys() if k in res.columns]
    if not avail:
        res['Health_Index'] = 50.0
    else:
        w = np.array([weights[k] for k in avail], dtype=float)
        w = w / w.sum()
        vals = res[avail].to_numpy(dtype=float)
        res['Health_Index'] = np.nansum(vals * w, axis=1)
    res['Health_Index'] = np.clip(res['Health_Index'], 0, 100)
    res['Health_Status'] = pd.cut(res['Health_Index'], bins=[-np.inf,60,80,np.inf], labels=['Attention','Watch','Healthy'], right=False)
    return res


def main():
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    # minimal datetime handling
    if 'Date' in df.columns:
        if 'Timestamp' in df.columns:
            df['DateTime'] = pd.to_datetime(df['Date'].astype(str)+ ' ' + df['Timestamp'].astype(str), dayfirst=True, errors='coerce')
        else:
            df['DateTime'] = pd.to_datetime(df['Date'].astype(str), dayfirst=True, errors='coerce')
    df = df.dropna(subset=['DateTime']) if 'DateTime' in df.columns else df
    ms = compute_machine_health_summary(df)
    if ms.empty:
        print('No machine summary computed')
        return
    print('Machines:', len(ms))
    print('Health min/max/mean:', ms['Health_Index'].min(), ms['Health_Index'].max(), ms['Health_Index'].mean())
    print('Status counts:')
    print(ms['Health_Status'].value_counts(dropna=False))

if __name__ == '__main__':
    main()
