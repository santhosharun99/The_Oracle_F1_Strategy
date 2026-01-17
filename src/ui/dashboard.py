import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os
import time

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.engine.monte_carlo import StrategySolver
from src.engine.estimator import ParameterEstimator
from src.core.physics_engine import PhysicsEngine
from src.ui.track_map import TrackMapVisualizer

# Configure page
st.set_page_config(page_title="The Oracle | Command Center", layout="wide", page_icon="🏎️")

# Custom CSS for "Premium" look
# Custom CSS for "Premium" look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;700;900&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@300;500;700&display=swap');

    /* Main Background */
    .stApp {
        background-color: #050510;
        background-image: radial-gradient(circle at 50% 50%, #1a1a2e 0%, #050510 100%);
        color: #e0e0e0;
    }

    /* Headers */
    h1, h2, h3 {
        font-family: 'Orbitron', sans-serif;
        text-transform: uppercase;
        letter-spacing: 2px;
        background: -webkit-linear-gradient(45deg, #00f2ff, #ff0055);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0px 0px 10px rgba(0, 242, 255, 0.3);
    }
    
    h3 {
        font-size: 1.2rem !important;
        margin-top: 20px !important;
    }

    /* Metrics Cards */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: #00f2ff;
        box-shadow: 0 0 15px rgba(0, 242, 255, 0.2);
    }

    div[data-testid="stMetricLabel"] {
        font-family: 'Rajdhani', sans-serif;
        font-weight: 500;
        font-size: 1.1rem;
        color: #8899ac;
    }

    div[data-testid="stMetricValue"] {
        font-family: 'Orbitron', sans-serif;
        font-weight: 700;
        color: #ffffff;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0a0a14;
        border-right: 1px solid #1f1f2e;
    }
    
    /* Buttons */
    button[kind="primary"] {
        background: linear-gradient(90deg, #ff0055 0%, #ff4b4b 100%);
        border: none;
        font-family: 'Orbitron', sans-serif;
        text-transform: uppercase;
        letter-spacing: 1px;
        transition: all 0.3s ease;
    }
    
    button[kind="primary"]:hover {
        box-shadow: 0 0 20px rgba(255, 0, 85, 0.5);
    }
    
    button[kind="secondary"] {
        border: 1px solid #00f2ff;
        color: #00f2ff;
        background: transparent;
        font-family: 'Orbitron', sans-serif;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: transparent;
    }

    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: rgba(255, 255, 255, 0.02);
        border-radius: 8px 8px 0 0;
        border: 1px solid rgba(255, 255, 255, 0.05);
        color: #8899ac;
        font-family: 'Rajdhani', sans-serif;
        font-weight: 600;
        font-size: 1.1rem;
    }

    .stTabs [aria-selected="true"] {
        background-color: rgba(0, 242, 255, 0.1) !important;
        border-color: #00f2ff !important;
        color: #00f2ff !important;
    }

    /* Dataframes */
    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        overflow: hidden;
    }

</style>
""", unsafe_allow_html=True)

# Title & Status
col_title, col_status = st.columns([3, 1])
with col_title:
    st.title("🏎️ The Oracle: Command Center v2.0")
    st.markdown("### Advanced Strategy Optimization & Live Telemetry")

with col_status:
    st.empty()
    live_mode = st.toggle("🔴 LIVE RACE MODE", value=False)

# Sidebar - Configuration
st.sidebar.header("Mission Control")

mode = st.sidebar.radio("Mode", ["Live Command Center", "Season Review", "History Channel"])

if mode == "Live Command Center":
    # Race Setup
    circuit = st.sidebar.selectbox("Circuit", ["Bahrain", "Jeddah", "Melbourne", "Baku", "Miami", "Monaco", "Barcelona", "Montreal", "Spielberg", "Silverstone", "Hungaroring", "Spa", "Zandvoort", "Monza", "Singapore", "Suzuka", "Lusail", "Austin", "Mexico", "Interlagos", "Las Vegas", "Abu Dhabi"])
    total_laps = st.sidebar.number_input("Total Laps", value=57)

    if live_mode:
        st.sidebar.markdown("---")
        st.sidebar.subheader("📡 Live Telemetry Link")
        uploaded_file = st.sidebar.file_uploader("Upload Driver Status (CSV)", type="csv")
        
        if uploaded_file is not None:
            try:
                live_data = pd.read_csv(uploaded_file)
                st.sidebar.success(f"Loaded data for {len(live_data)} drivers.")
            except Exception as e:
                st.sidebar.error(f"Error loading data: {e}")
                live_data = None
        else:
            st.sidebar.warning("Waiting for data stream...")
            live_data = None
    else:
        live_data = None
        st.sidebar.markdown("---")
        st.sidebar.subheader("Manual Override")
        current_lap = st.sidebar.slider("Current Lap", 1, total_laps - 1, 15)
        compound = st.sidebar.selectbox("My Compound", ["SOFT", "MEDIUM", "HARD"], index=1)
        tyre_age = st.sidebar.number_input("My Tyre Age", value=12)

    # Main Dashboard Grid
    col_map, col_strat = st.columns([2, 1])

    with col_map:
        st.subheader(f"📍 Track Map: {circuit}")
        
        # Init Track Map
        if 'track_viz' not in st.session_state or st.session_state.get('last_circuit') != circuit:
            with st.spinner("Loading Circuit Geometry..."):
                st.session_state['track_viz'] = TrackMapVisualizer(circuit=circuit)
                st.session_state['last_circuit'] = circuit
        
        viz = st.session_state['track_viz']
        fig_map = viz.get_track_plot()
        # ... (rest of map logic) ...

    
    # Ghost Car Animation (Simulated)
        # In a real app, we'd update X,Y based on live_data
        # Here we simulate a "Ghost" vs "Leader"
        if st.button("▶️ Replay Ghost Lap"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Simple animation loop
            for i in range(100):
                # This would be where we update the car positions on the map
                # Plotly animations in Streamlit are tricky (full re-render). 
                # We use a progress bar as a proxy for 'Running Simulation' visualization
                time.sleep(0.02)
                progress_bar.progress(i + 1)
                status_text.text(f"Simulating Sector {1 + (i // 33)}...")
                
        st.plotly_chart(fig_map, width="stretch")

    with col_strat:
        st.subheader("🧠 Strategy Engine")
        
        pit_loss = st.number_input("Pit Loss (sec)", value=22.5)
        
        if st.button("🔮 Calculate Optimal Strategy", type="primary"):
            with st.spinner("Running 1000x Monte Carlo Simulations..."):
                solver = StrategySolver()
                estimator = ParameterEstimator()
                
                # Use Live Data or Manual
                if live_mode and live_data is not None:
                    # Try to extract from CSV if columns exist
                    try:
                        c_lap = int(live_data['lap_number'].max())
                        # Assuming we track Driver 1 or similar. 
                        # For V1, let's just grab the leader's data or manual override fallback
                        if 'tyre_age' in live_data.columns:
                            c_age = int(live_data['tyre_age'].mean()) # Approximated
                        else:
                            c_age = 15
                        c_comp = compound # Use manual compound selector for now as "My Strategy"
                    except:
                        c_lap = 15
                        c_age = 15
                        c_comp = compound
                else:
                    c_lap = current_lap
                    c_age = tyre_age
                    c_comp = compound
                
                # Run Solver
                results = solver.run_simulation(
                    current_lap=c_lap,
                    total_laps=total_laps,
                    current_tyre_age=c_age,
                    current_compound=c_comp,
                    estimator_state=estimator,
                    pit_loss=pit_loss,
                    n_sims=500
                )
                
                if results:
                    # Process results for Gantt / Timeline visualization
                    res_dict = []
                    for strat, time_val in results.items():
                        res_dict.append({"Strategy": strat, "Total Time": time_val})
                    
                    df_Res = pd.DataFrame(res_dict).sort_values("Total Time")
                    best_strat = df_Res.iloc[0]['Strategy']
                    
                    # Metrics
                    st.metric("Recommended Action", best_strat, delta=f"-{(df_Res.iloc[1]['Total Time'] - df_Res.iloc[0]['Total Time']):.2f}s vs alt")
                    
                    # Visualization
                    fig_strat = px.bar(df_Res, x="Total Time", y="Strategy", orientation='h', 
                                       text="Total Time", color="Total Time", color_continuous_scale="RdYlGn_r")
                    fig_strat.update_layout(showlegend=False, xaxis_title="Race Time (s)")
                    st.plotly_chart(fig_strat, width="stretch")
                    
                else:
                    st.error("Simulation Failed.")

    # Telemetry Section
    st.markdown("---")
    st.subheader("📊 Live Telemetry Analysis")

    col_t1, col_t2, col_t3 = st.columns(3)

    # Mock Data for visuals if live data not present
    with col_t1:
        st.markdown("**Tyre Temperature (Surface)**")
        fig_temp = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = 105 if not live_data else 100, # Mock
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Front Left (°C)"},
            gauge = {'axis': {'range': [None, 150]},
                     'bar': {'color': "darkred"},
                     'steps': [
                         {'range': [0, 80], 'color': "lightblue"},
                         {'range': [80, 120], 'color': "lightgreen"},
                         {'range': [120, 150], 'color': "red"}],
                     }))
        st.plotly_chart(fig_temp, width="stretch")

    with col_t2:
        st.markdown("**Tyre Degradation (Life)**")
        # Radial Chart
        fig_life = go.Figure(go.Indicator(
            mode = "number+delta",
            value = 65,
            delta = {'reference': 70, "position": "top", "valueformat": ".0f"},
            title = {"text": "Grip Remaining (%)"},
            domain = {'x': [0, 1], 'y': [0, 1]}
        ))
        st.plotly_chart(fig_life, width="stretch")

    with col_t3:
        st.markdown("**Race Pace Delta**")
        st.metric("Vs Leader", "+12.4s", "-0.2s/lap")
        st.metric("Vs Predicted", "-0.5s", "Faster")

    # Detailed Data Table
    if live_mode and live_data is not None:
        st.subheader("🏎️ Full Grid Status")
        st.dataframe(live_data, width="stretch")

elif mode == "Season Review":
    st.subheader("📅 Season Review (2023)")
    # ... (Keep existing Season logic) ...
    try:
        season_df = pd.read_csv("data/season_results_sample.csv")
        
        # KPIs
        kpi1, kpi2, kpi3 = st.columns(3)
        win_rate = (season_df['success'].sum() / len(season_df)) * 100
        avg_mae = season_df['mae_score'].mean()
        
        kpi1.metric("Model Win Rate", f"{win_rate:.1f}%")
        kpi2.metric("Avg Lap Time Error", f"{avg_mae:.3f}s")
        kpi3.metric("Races Analyzed", len(season_df))
        
        # Charts
        tab1, tab2 = st.tabs(["Accuracy by Track", "Strategy Performance"])
        
        with tab1:
            fig_acc = px.bar(season_df, x='race_name', y='mae_score', color='success',
                            title="Model Error per Race (Lower is Better)",
                            color_discrete_map={True: '#00cc96', False: '#EF553B'})
            st.plotly_chart(fig_acc, width="stretch")
            
        with tab2:
            st.markdown("### Model vs Reality")
            st.dataframe(season_df[['race_name', 'winner', 'predicted_strategy', 'actual_pit_lap', 'success']].style.map(
                lambda x: 'color: #00cc96' if x == True else 'color: #EF553B' if x == False else '', subset=['success']
            ), width="stretch")
            
    except Exception as e:
        st.info("Season data not available yet. Run the benchmark suite to populate.")

elif mode == "History Channel":
    from src.analysis.historical import HistoricalAnalyzer
    
    st.subheader("🕰️ History Channel: The \"What If?\" Machine")
    
    col_sel1, col_sel2, col_sel3 = st.columns(3)
    
    with col_sel1:
        hist_year = st.selectbox("Year", [2023, 2024])
    with col_sel2:
        hist_circuit = st.selectbox("GP", ["Bahrain", "Jeddah", "Melbourne", "Baku", "Miami", "Monaco", "Barcelona", "Montreal", "Spielberg", "Silverstone", "Hungaroring", "Spa", "Zandvoort", "Monza", "Singapore", "Suzuka", "Lusail", "Austin", "Mexico", "Interlagos", "Las Vegas", "Abu Dhabi"])
    with col_sel3:
        # Dynamic driver list would be better, but fixed for now
        hist_driver = st.selectbox("Driver", ["VER", "PER", "LEC", "SAI", "HAM", "RUS", "NOR", "PIA", "ALO", "STR"])

    if st.button("Analyze History", type="primary"):
        analyzer = HistoricalAnalyzer()
        with st.spinner(f"Travelling back to {hist_circuit} {hist_year}..."):
            res = analyzer.analyze_driver_race(hist_year, hist_circuit, hist_driver)
            
        if "error" in res:
            st.error(res['error'])
        else:
            # Display Results
            st.success(f"Analysis Complete for {hist_driver}")
            
            c1, c2 = st.columns(2)
            
            with c1:
                st.markdown("### 🏁 Actual Strategy")
                stints = res['stint_history']
                for i, s in enumerate(stints):
                    st.write(f"**Stint {i+1}**: {s['compound']} ({s['length']} laps)")
                st.info(f"Pitted: {res['actual_pits']}")

            with c2:
                st.markdown("### 🔮 Oracle Prediction")
                st.write(f"Simulation Point: **Lap {res['oracle_decision_lap']}**")
                st.metric("Oracle Advice", res['oracle_recommendation'])
                
                # Comparison Logic
                actual_pit = res['actual_pits'][0] if res['actual_pits'] else -1
                pred_pit = res['oracle_data'].get('Box Now (Soft)', 999) # Proxy check
                
                # Visual
                oracle_df = pd.DataFrame(list(res['oracle_data'].items()), columns=['Strategy', 'Time'])
                fig_comp = px.bar(oracle_df, x='Time', y='Strategy', orientation='h', title="Oracle Options")
                fig_comp.update_layout(xaxis_range=[oracle_df['Time'].min()-10, oracle_df['Time'].max()+10])
                st.plotly_chart(fig_comp, width="stretch")
