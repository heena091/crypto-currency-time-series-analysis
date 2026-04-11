import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os

# Page config
st.set_page_config(
    page_title="Crypto Forecast Dashboard",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for glassmorphism and modern feel
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #0e1117 0%, #1e1e2e 100%);
    }
    .stMetric {
        background: rgba(255, 255, 255, 0.05);
        padding: 20px;
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    .stPlotlyChart {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 15px;
        padding: 10px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    h1, h2, h3 {
        color: #ffffff !important;
        font-family: 'Inter', sans-serif !important;
    }
    .css-1kyx0rg {
        background-color: #161b22 !important;
    }
    </style>
    """, unsafe_allow_html=True)

# Utility to correct messy dates
def fix_forecast_dates(df, last_historical_date):
    df = df.copy()
    # Check if dates are epoch-near
    if not df.empty and df['date'].mean().year < 2000:
        # Many forecasts are just integer steps from the end of training
        # We'll align them to start after the last historical date
        df = df.sort_values(['model', 'date'])
        new_dates = []
        for model in df['model'].unique():
            model_subset = df[df['model'] == model]
            count = len(model_subset)
            dates = [last_historical_date + pd.Timedelta(days=i+1) for i in range(count)]
            new_dates.extend(dates)
        df['date'] = new_dates
    return df

# Cache data loading
@st.cache_data
def load_data():
    base_path = os.path.dirname(os.path.abspath(__file__))
    h_path = os.path.join(base_path, "data", "processed", "crypto_master_data.csv")
    f_path = os.path.join(base_path, "data", "forecasts", "final_crypto_forecast_master.csv")
    
    if not os.path.exists(h_path) or not os.path.exists(f_path):
        st.error("Data files not found. Please ensure data_loading.py and notebooks have been run.")
        return None, None

    historical_df = pd.read_csv(h_path)
    historical_df['Date'] = pd.to_datetime(historical_df['Date'])
    
    forecast_df = pd.read_csv(f_path)
    forecast_df['date'] = pd.to_datetime(forecast_df['date'])
    
    return historical_df, forecast_df

data_load_result = load_data()
if data_load_result[0] is not None:
    historical_df, forecast_df = data_load_result

    # ----------------- SIDEBAR -----------------
    st.sidebar.image("https://cryptologos.cc/logos/bitcoin-btc-logo.png?v=024", width=50)
    st.sidebar.title("CryptoPredict AI")
    st.sidebar.markdown("---")
    
    crypto_list = historical_df['crypto'].unique().tolist()
    selected_crypto = st.sidebar.selectbox("🎯 Target Asset", crypto_list, index=0)

    models = forecast_df['model'].unique().tolist()
    selected_models = st.sidebar.multiselect("🤖 Forecasting Models", models, default=[m for m in models if m != 'LIVE'])

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚙️ Filters")
    date_range = st.sidebar.slider("Historical View (Days)", 30, 730, 365)

    st.sidebar.markdown("---")
    st.sidebar.caption("v1.0.0 | Data source: Kaggle & CoinGecko")

    # ----------------- DATA PREP -----------------
    h_data = historical_df[historical_df['crypto'] == selected_crypto].sort_values('Date')
    last_hist_date = h_data['Date'].max()
    
    # Filter for last N days
    cutoff_date = last_hist_date - pd.Timedelta(days=date_range)
    h_plot_data = h_data[h_data['Date'] >= cutoff_date]
    
    f_data = forecast_df[forecast_df['crypto'] == selected_crypto]
    f_data = fix_forecast_dates(f_data, last_hist_date)
    f_plot_data = f_data[f_data['model'].isin(selected_models)]

    # ----------------- MAIN CONTENT -----------------
    st.title(f"{selected_crypto} Market Intelligence")
    
    # Metrics Header
    latest_close = h_data['Close'].iloc[-1]
    prev_close = h_data['Close'].iloc[-2]
    delta = (latest_close - prev_close) / prev_close * 100
    
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Market Price", f"${latest_close:,.2f}", f"{delta:+.2f}%")
    with m2:
        vol = h_data['Volume'].iloc[-1]
        st.metric("24h Volume", f"${vol/1e9:,.1f}B")
    with m3:
        live_price = f_data[f_data['model'] == 'LIVE']['forecast_price'].mean()
        if pd.isna(live_price):
            st.metric("Live Index", "N/A")
        else:
            st.metric("Live Index", f"${live_price:,.2f}", f"{((live_price-latest_close)/latest_close)*100:+.2f}% (Live)")
    with m4:
        avg_forecast = f_plot_data['forecast_price'].mean()
        st.metric("Avg AI Projection", f"${avg_forecast:,.2f}")

    # Main Chart
    fig = go.Figure()

    # Historical Line
    fig.add_trace(go.Scatter(
        x=h_plot_data['Date'],
        y=h_plot_data['Close'],
        name="Historical Price",
        line=dict(color="#636EFA", width=3),
        fill='tozeroy',
        fillcolor='rgba(99, 110, 250, 0.1)'
    ))

    # Forecast Lines
    model_colors = {"ARIMA": "#EF553B", "SARIMA": "#00CC96", "PROPHET": "#AB63FA", "LSTM": "#FFA15A"}
    
    for model in selected_models:
        model_sub = f_plot_data[f_plot_data['model'] == model].sort_values('date')
        if not model_sub.empty:
            # Connect the gap between historical and forecast
            conn_x = [h_data['Date'].iloc[-1], model_sub['date'].iloc[0]]
            conn_y = [h_data['Close'].iloc[-1], model_sub['forecast_price'].iloc[0]]
            
            fig.add_trace(go.Scatter(
                x=conn_x, y=conn_y,
                showlegend=False,
                line=dict(color=model_colors.get(model, "#ffffff"), width=1, dash='dot')
            ))
            
            fig.add_trace(go.Scatter(
                x=model_sub['date'],
                y=model_sub['forecast_price'],
                name=f"{model} AI Prediction",
                line=dict(color=model_colors.get(model, "#ffffff"), width=2, dash='dash')
            ))

    fig.update_layout(
        template="plotly_dark",
        height=550,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(showgrid=False, title="Timeline"),
        yaxis=dict(showgrid=True, gridcolor='rgba(255, 255, 255, 0.05)', title="Price (USD)"),
        hovermode="x unified",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    st.plotly_chart(fig, use_container_width=True)

    # Bottom Sections
    c1, c2 = st.columns([1, 1])
    
    with c1:
        st.markdown("### 📊 Predicted Volatility")
        model_vol = f_plot_data.groupby('model')['forecast_price'].std().reset_index()
        fig_bar = px.bar(model_vol, x='model', y='forecast_price', 
                         title="Price Dispersion between Models",
                         labels={'forecast_price': 'Standard Deviation', 'model': 'Architecture'},
                         color='model', color_discrete_map=model_colors)
        fig_bar.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        st.markdown("### 🔍 Forecast Sensitivity")
        st.write("This table shows the precise numerical projections generated by our ensemble of deep learning and statistical models.")
        st.dataframe(f_plot_data.sort_values('date').head(15).style.format({"forecast_price": "${:,.2f}"}), use_container_width=True)

    st.markdown("---")
    st.caption("⚠️ Disclaimer: This is for educational and experimental purposes. Not financial advice.")
else:
    st.warning("Please run the data preparation scripts before starting the dashboard.")
