"""
Predictive Risk Intelligence Console (PRIC) — Beverage Production Line
NUST MEng Research · Mark Mbewe (N02534127N) · Supervisor: Eng T. Muhla

Advanced Real-Time Version: 
- Native 1s simulation loop using Gaussian noise random walks.
- Rolling Predictive Engine evaluating Trend Trajectories (Δx/Δt).
- Proactive Early Warning System (EWS) for imminent high-risk events.
- Actionable operational insights to move from reactive to predictive maintenance.
- Live Diagnostic Event Logger with CSV download support.
"""

import streamlit as st
import pandas as pd
import numpy as np
import time
from datetime import datetime

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Predictive Risk Intelligence Console (PRIC)",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# GLOBAL DARK/CYBER THEME CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main, .block-container {
    background-color: #060c14 !important;
    color: #c8dff0 !important;
  }
  [data-testid="stSidebar"] {
    background: #0b1623 !important;
    border-right: 1px solid #1a3050;
  }
  [data-testid="stSidebar"] * { color: #c8dff0 !important; }
  h1,h2,h3,h4,h5,h6,p,label,div { color: #c8dff0; }
  
  .metric-card {
    background: #0f1b2d;
    border: 1px solid #1e3556;
    padding: 12px;
    border-radius: 8px;
    margin-bottom: 10px;
  }
  .machine-header {
    background: #12253f;
    padding: 8px 12px;
    border-radius: 4px;
    margin-top: 15px;
    font-weight: bold;
    border-left: 4px solid #00a8ff;
  }
  .ews-card {
    background: #1e1116;
    border: 1px solid #4a1525;
    padding: 15px;
    border-radius: 8px;
    margin-bottom: 15px;
  }
  .insight-card {
    background: #0b1d28;
    border-left: 4px solid #00e676;
    padding: 12px;
    margin-bottom: 10px;
    border-radius: 0 8px 8px 0;
  }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# DATA LOADING & STATISTICAL KNOWLEDGE BASE
# ─────────────────────────────────────────────
DATA_PATH = "MARK_MBEWE_DATA_SET.csv"

@st.cache_data
def load_and_analyze_dataset(path):
    df = pd.read_csv(path)
    machine_metrics = {
        "KHS Innofill": ["khs_innofill_speed_bph", "khs_innofill_product_temp_C", "khs_innofill_co2_pressure_bar"],
        "Krones Checkmat": ["krones_checkmat_throughput_bph", "krones_checkmat_reject_rate_pct", "krones_checkmat_camera_temp_C"],
        "Sidel SBO Blow": ["sidel_sbo_blow_cycle_time_s", "sidel_sbo_oven_temp_C", "sidel_sbo_stretch_pressure_bar", "sidel_sbo_output_rate_bph"],
        "Tetra Pak Pasteurizer": ["tetrapak_past_inlet_temp_C", "tetrapak_past_outlet_temp_C", "tetrapak_past_hold_time_s", "tetrapak_past_flow_rate_Lhr"],
        "Krones Variopac": ["krones_variopac_film_tension_N", "krones_variopac_tunnel_temp_C", "krones_variopac_speed_packs_min", "krones_variopac_film_remaining_pct"],
        "Heuft Spectrum": ["heuft_spectrum_belt_speed_ms", "heuft_spectrum_motor_current_A", "heuft_spectrum_vibration_mms", "heuft_spectrum_jam_count"]
    }
    
    stats = {}
    for machine, columns in machine_metrics.items():
        stats[machine] = {}
        for col in columns:
            if col in df.columns:
                stats[machine][col] = {
                    "mean": float(df[col].mean()),
                    "std": float(df[col].std()) if df[col].std() > 0 else 1.0,
                    "min": float(df[col].min()),
                    "max": float(df[col].max())
                }
    return df, stats, machine_metrics

try:
    df_historical, historical_stats, MACHINE_COLUMNS = load_and_analyze_dataset(DATA_PATH)
except Exception as e:
    st.error(f"Failed to process CSV file. Error: {e}")
    st.stop()

# ─────────────────────────────────────────────
# SIMULATION ENGINE WITH STATE PRESERVATION
# ─────────────────────────────────────────────
MAX_HISTORY = 50

if "sim_history" not in st.session_state:
    last_row = df_historical.iloc[-1]
    initial_state = {"timestamp": datetime.now().strftime("%H:%M:%S")}
    for machine, metrics in MACHINE_COLUMNS.items():
        for metric in metrics:
            initial_state[metric] = float(last_row[metric]) if metric in df_historical.columns else historical_stats[machine][metric]["mean"]
    st.session_state.sim_history = [initial_state]

# Session state initialization for downloadable diagnostic logs
if "diagnostic_logs" not in st.session_state:
    st.session_state.diagnostic_logs = []

# Sidebar Parameters
st.sidebar.header("🔮 PRIC Control Panel")
drift_factor = st.sidebar.slider("Gaussian Noise Drift (σ)", 0.05, 0.40, 0.18, step=0.05)
system_stress = st.sidebar.slider("Line Micro-Stress Bias", -0.05, 0.15, 0.02, step=0.01)

# Generate next state via random walk
last_tick = st.session_state.sim_history[-1]
current_time_str = datetime.now().strftime("%H:%M:%S")
new_tick = {"timestamp": current_time_str}

for machine, metrics in MACHINE_COLUMNS.items():
    for metric in metrics:
        meta = historical_stats[machine][metric]
        noise = np.random.normal(loc=system_stress * meta["std"], scale=drift_factor * meta["std"])
        updated_val = last_tick[metric] + noise
        updated_val = max(meta["min"] * 0.7, min(meta["max"] * 1.3, updated_val))
        new_tick[metric] = round(updated_val, 2)

st.session_state.sim_history.append(new_tick)
if len(st.session_state.sim_history) > MAX_HISTORY:
    st.session_state.sim_history.pop(0)

df_sim = pd.DataFrame(st.session_state.sim_history)

# ─────────────────────────────────────────────
# PREDICTIVE ANALYTICS ENGINE (EWS) & LOGGER
# ─────────────────────────────────────────────
predicted_risks = []
actionable_insights = []
step_severity_level = "Normal"

if len(df_sim) >= 5:
    for machine, metrics in MACHINE_COLUMNS.items():
        for metric in metrics:
            meta = historical_stats[machine][metric]
            current_val = df_sim[metric].iloc[-1]
            
            # Calculate Trajectory Trend (Slope over last 5 iterations)
            y = df_sim[metric].iloc[-5:].values
            x = np.arange(5)
            slope = np.polyfit(x, y, 1)[0]
            
            # Time-to-Breach Estimation (TTB) over 10s horizon
            extrapolated_10s = current_val + (slope * 10)
            clean_name = metric.replace(machine.lower().replace(" ", "_") + "_", "").replace("_", " ").title()
            
            if extrapolated_10s > meta["max"] and slope > 0:
                ttb = max(1, int((meta["max"] - current_val) / (slope + 1e-5)))
                severity = "HIGH" if ttb < 6 else "MEDIUM"
                if severity == "HIGH": step_severity_level = "High Predictive Risk"
                predicted_risks.append({
                    "machine": machine,
                    "metric": clean_name,
                    "type": "Upper Bound Breach",
                    "ttb": f"{ttb}s",
                    "severity": severity
                })
            elif extrapolated_10s < meta["min"] and slope < 0:
                ttb = max(1, int((current_val - meta["min"]) / (abs(slope) + 1e-5)))
                severity = "HIGH" if ttb < 6 else "MEDIUM"
                if severity == "HIGH": step_severity_level = "High Predictive Risk"
                predicted_risks.append({
                    "machine": machine,
                    "metric": clean_name,
                    "type": "Lower Bound Breach",
                    "ttb": f"{ttb}s",
                    "severity": severity
                })

# Append active step state to historical downloadable diagnostic log
active_log_entry = {
    "Timestamp": current_time_str,
    "Calculated_Risk_Status": step_severity_level,
    "Active_EWS_Alert_Count": len(predicted_risks),
    "Primary_Imminent_Risk": f"{predicted_risks[0]['machine']} ({predicted_risks[0]['metric']})" if predicted_risks else "None"
}
# Include flat telemetry tracking into the log object
for machine, metrics in MACHINE_COLUMNS.items():
    for metric in metrics:
        active_log_entry[metric] = new_tick[metric]

st.session_state.diagnostic_logs.append(active_log_entry)

# Keep memory buffer lean (max 500 rows inside table download cache)
if len(st.session_state.diagnostic_logs) > 500:
    st.session_state.diagnostic_logs.pop(0)

# Compile insights
for risk in predicted_risks:
    m = risk["machine"]
    param = risk["metric"]
    if "Temp" in param or "Oven" in param:
        actionable_insights.append(f"🔮 **{m} Thermal Surge:** Downstream cooling loops must scale up by 15% immediately.")
    elif "Pressure" in param or "Tension" in param:
        actionable_insights.append(f"🔮 **{m} Pneumatic Instability:** Check valve response; sudden drops imply early seal leakage.")
    elif "Reject" in param or "Jam" in param:
        actionable_insights.append(f"🔮 **{m} Stream Congestion:** Throttle input conveyor tracking arrays by 5%.")

# ─────────────────────────────────────────────
# UI DISPLAY LAYOUT
# ─────────────────────────────────────────────
col_title, col_clock = st.columns([3, 1])
with col_title:
    st.title("🔮 Predictive Risk Intelligence Console (PRIC)")
    st.caption("NUST Industrial & Manufacturing Engineering MEng Thesis Pipeline — Factories of the Future Framework")

with col_clock:
    st.markdown(f"""
    <div style="text-align: right; background: #0f1b2d; padding: 10px; border-radius: 6px; border: 1px solid #1a3050;">
        <span style="color: #8ab4f8; font-size: 0.82rem; font-weight: bold; letter-spacing: 1px;">LIVE SYSTEM CLOCK</span><br>
        <span style="font-family: monospace; font-size: 1.4rem; color: #00a8ff; font-weight: bold;">{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</span>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# PROACTIVE WARNING SYSTEM AND OPERATIONS PANEL
col_ews, col_insights = st.columns([1, 1])

with col_ews:
    st.markdown("### 🚨 Imminent Risk Horizon (Early Warning System)")
    if predicted_risks:
        for r in predicted_risks:
            badge_color = "#ff4b4b" if r["severity"] == "HIGH" else "#ffaa00"
            st.markdown(f"""
            <div class="ews-card">
                <span style="background:{badge_color}; color:#000; padding:2px 6px; font-weight:bold; font-size:0.75rem; border-radius:3px;">{r['severity']} RISK</span>
                <b style="color:#fff; margin-left:10px;">{r['machine']}</b> — <span style="color:#8ab4f8;">{r['metric']}</span>
                <div style="font-size:0.88rem; margin-top:5px; color:#c8dff0;">
                    Type: <i>{r['type']}</i> | Estimated Time-to-Breach: <b style="color:#ff4b4b; font-family:monospace;">{r['ttb']}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.success("✅ Steady-State Trajectories: No imminent threshold breaches predicted within the 10-second operational horizon.")

with col_insights:
    st.markdown("### 💡 Actionable Predictive Prescriptions")
    if actionable_insights:
        for insight in actionable_insights[:4]:
            st.markdown(f"<div class='insight-card'>{insight}</div>", unsafe_allow_html=True)
    else:
        st.info("System is cruising smoothly. Operational parameters match standard historical deviations perfectly.")

st.markdown("---")

# ─────────────────────────────────────────────
# LIVE MACHINE TELEMETRY & CHARTS
# ─────────────────────────────────────────────
st.subheader("🏭 Live Process Variables & Trend Vectors")
m_list = list(MACHINE_COLUMNS.keys())

def render_block(machine_name):
    st.markdown(f"<div class='machine-header'>{machine_name}</div>", unsafe_allow_html=True)
    metrics = MACHINE_COLUMNS[machine_name]
    latest = df_sim.iloc[-1]
    
    m_cols = st.columns(len(metrics))
    for idx, col in enumerate(metrics):
        with m_cols[idx]:
            label = col.replace(machine_name.lower().replace(" ", "_") + "_", "").replace("_", " ").title()
            val = latest[col]
            
            meta = historical_stats[machine_name][col]
            color = "#ff4b4b" if (val > meta["max"] or val < meta["min"]) else "#00e676"
            
            st.markdown(f"""
            <div class="metric-card">
                <span style="font-size:0.78rem; color:#8ab4f8;">{label}</span><br>
                <span style="font-size:1.2rem; font-family:monospace; color:{color}; font-weight:bold;">{val}</span>
            </div>
            """, unsafe_allow_html=True)
            
    chart_data = df_sim[["timestamp"] + metrics].set_index("timestamp")
    st.line_chart(chart_data, height=160, use_container_width=True)

# Grid implementation for the 6 primary components
r1_c1, r1_c2 = st.columns(2)
with r1_c1: render_block(m_list[0])
with r1_c2: render_block(m_list[1])

r2_c1, r2_c2 = st.columns(2)
with r2_c1: render_block(m_list[2])
with r2_c2: render_block(m_list[3])

r3_c1, r3_c2 = st.columns(2)
with r3_c1: render_block(m_list[4])
with r3_c2: render_block(m_list[5])

# ─────────────────────────────────────────────
# LIVE DIAGNOSTIC RISK LOG & CSV DOWNLOADER
# ─────────────────────────────────────────────
st.markdown("---")
st.subheader("📋 Diagnostic Intelligence Logging Base")
df_logs_export = pd.DataFrame(st.session_state.diagnostic_logs)

# Present dataframe to the view
st.dataframe(df_logs_export.sort_index(ascending=False), use_container_width=True, height=220)

# Generate CSV String data array natively without disk-writing overhead
csv_data = df_logs_export.to_csv(index=False).encode('utf-8')

st.download_button(
    label="📥 Download Session Diagnostic Log (.CSV)",
    data=csv_data,
    file_name=f"PRIC_Diagnostic_Export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    mime="text/csv",
    use_container_width=True
)

# ─────────────────────────────────────────────
# NATIVE ARCHITECTURAL SPIN LOOP
# ─────────────────────────────────────────────
time.sleep(1.0)
st.rerun()