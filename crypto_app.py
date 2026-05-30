import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Time Series Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    @keyframes pulse {
        0% { opacity: 0.6; }
        100% { opacity: 1; }
    }
    
    @keyframes slideIn {
        from { transform: translateX(-100%); }
        to { transform: translateX(0); }
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 1rem;
        color: white;
        margin: 0.5rem 0;
        transition: transform 0.3s;
        animation: slideIn 0.5s ease-out;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
    }
    
    .signal-buy {
        background: linear-gradient(135deg, #00ff88, #00cc66);
        color: black;
        padding: 8px;
        border-radius: 8px;
        animation: pulse 1s infinite;
    }
    
    .signal-sell {
        background: linear-gradient(135deg, #ff3366, #cc0033);
        color: white;
        padding: 8px;
        border-radius: 8px;
        animation: pulse 1s infinite;
    }
    
    .sidebar-section {
        background: rgba(255,255,255,0.05);
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        border-left: 3px solid #667eea;
    }
    
    .sidebar-title {
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 0.8rem;
        color: #667eea;
    }
    
    .custom-divider {
        height: 2px;
        background: linear-gradient(90deg, #667eea, #764ba2, #667eea);
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'crypto_choice' not in st.session_state:
    st.session_state.crypto_choice = 'BTC'
if 'date_range' not in st.session_state:
    st.session_state.date_range = None
if 'indicators' not in st.session_state:
    st.session_state.indicators = {}

# ==================== DATA LOADING ====================

@st.cache_data
def load_data():
    """Load and process the crypto dataset"""
    try:
        # Read the CSV data
        df = pd.read_csv('crypto_time_series_dataset.csv')
        
        # Convert Date column to datetime
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Set Date as index
        df.set_index('Date', inplace=True)
        
        # Sort by date
        df.sort_index(inplace=True)  

 # Create separate dataframes for BTC and ETH
        btc_cols = ['BTC_Open', 'BTC_High', 'BTC_Low', 'BTC_Close', 'BTC_Volume']
        eth_cols = ['ETH_Open', 'ETH_High', 'ETH_Low', 'ETH_Close', 'ETH_Volume']
        
        btc_df = df[btc_cols].copy()
        btc_df.columns = ['open', 'high', 'low', 'close', 'volume']
        
        eth_df = df[eth_cols].copy()
        eth_df.columns = ['open', 'high', 'low', 'close', 'volume']
        
        return {
            'BTC': btc_df,
            'ETH': eth_df,
            'full_data': df
        }
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

def calculate_indicators(df):
    """Calculate technical indicators"""
    df = df.copy()
    
    # Simple Moving Averages
    df['SMA_7'] = df['close'].rolling(window=7).mean()
    df['SMA_20'] = df['close'].rolling(window=20).mean()
    df['SMA_50'] = df['close'].rolling(window=50).mean()
    df['SMA_200'] = df['close'].rolling(window=200).mean()
    
    # Exponential Moving Averages
    df['EMA_12'] = df['close'].ewm(span=12, adjust=False).mean()
    df['EMA_26'] = df['close'].ewm(span=26, adjust=False).mean()
    
    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # MACD
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_histogram'] = df['MACD'] - df['MACD_signal']
    
    # Bollinger Bands
    df['BB_middle'] = df['close'].rolling(window=20).mean()
    bb_std = df['close'].rolling(window=20).std()
    df['BB_upper'] = df['BB_middle'] + (bb_std * 2)
    df['BB_lower'] = df['BB_middle'] - (bb_std * 2)
    
    # Volume indicators
    df['Volume_SMA'] = df['volume'].rolling(window=20).mean()
    df['Volume_Ratio'] = df['volume'] / df['Volume_SMA']
    
    # Price changes
    df['Daily_Return'] = df['close'].pct_change() * 100
    df['Price_Change'] = df['close'] - df['close'].shift(1)
    
    # Volatility
    df['Volatility'] = df['Daily_Return'].rolling(window=20).std() * np.sqrt(365)
    
    # Average True Range (ATR)
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift())
    low_close = abs(df['low'] - df['close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(window=14).mean()
    
    # Support and Resistance (using rolling max/min)
    df['Resistance'] = df['high'].rolling(window=20).max()
    df['Support'] = df['low'].rolling(window=20).min()
    
    return df

def generate_signals(df):
    """Generate trading signals based on indicators"""
    signals = []
    last_row = df.iloc[-1]
    
    # RSI signals
    if not pd.isna(last_row['RSI']):
        if last_row['RSI'] < 30:
            signals.append(("🟢 STRONG BUY", f"RSI Oversold: {last_row['RSI']:.1f}", "buy"))
        elif last_row['RSI'] < 40:
            signals.append(("🟢 BUY", f"RSI Approaching Oversold: {last_row['RSI']:.1f}", "buy"))
        elif last_row['RSI'] > 70:
            signals.append(("🔴 STRONG SELL", f"RSI Overbought: {last_row['RSI']:.1f}", "sell"))
        elif last_row['RSI'] > 60:
            signals.append(("🔴 SELL", f"RSI Approaching Overbought: {last_row['RSI']:.1f}", "sell"))
    
    # MACD signals
    if not pd.isna(last_row['MACD']) and not pd.isna(last_row['MACD_signal']):
        if last_row['MACD'] > last_row['MACD_signal']:
            signals.append(("🟢 BULLISH", "MACD above signal line", "buy"))
        else:
            signals.append(("🔴 BEARISH", "MACD below signal line", "sell"))
    
    # Bollinger Bands signals
    if not pd.isna(last_row['BB_lower']) and not pd.isna(last_row['BB_upper']):
        if last_row['close'] < last_row['BB_lower']:
            signals.append(("🟢 BUY OPPORTUNITY", "Price below lower Bollinger Band", "buy"))
        elif last_row['close'] > last_row['BB_upper']:
            signals.append(("🔴 SELL OPPORTUNITY", "Price above upper Bollinger Band", "sell"))
    
    # Moving Average crossover
    if not pd.isna(last_row['SMA_20']) and not pd.isna(last_row['SMA_50']):
        if last_row['SMA_20'] > last_row['SMA_50']:
            if len(df) > 2 and df['SMA_20'].iloc[-2] <= df['SMA_50'].iloc[-2]:
                signals.append(("🟢 GOLDEN CROSS", "SMA 20 crossed above SMA 50", "buy"))
            else:
                signals.append(("🟢 BULLISH TREND", "SMA 20 above SMA 50", "buy"))
        else:
            if len(df) > 2 and df['SMA_20'].iloc[-2] >= df['SMA_50'].iloc[-2]:
                signals.append(("🔴 DEATH CROSS", "SMA 20 crossed below SMA 50", "sell"))
            else:
                signals.append(("🔴 BEARISH TREND", "SMA 20 below SMA 50", "sell"))
    
    return signals

# ==================== VISUALIZATIONS ====================

def create_candlestick_chart(df, title, show_ma=True, show_bb=True):
    """Create interactive candlestick chart"""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=(title, 'RSI', 'Volume')
    )
    
    # Candlestick chart
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['open'],
        high=df['high'],
        low=df['low'],
        close=df['close'],
        name='OHLC',
        increasing_line_color='#00ff88',
        decreasing_line_color='#ff3366'
    ), row=1, col=1)
    
    # Add moving averages
    if show_ma:
        fig.add_trace(go.Scatter(
            x=df.index, y=df['SMA_20'],
            name='SMA 20', line=dict(color='orange', width=1.5)
        ), row=1, col=1)
        
        fig.add_trace(go.Scatter(
            x=df.index, y=df['SMA_50'],
            name='SMA 50', line=dict(color='#00ff88', width=1.5)
        ), row=1, col=1)
    
    # Add Bollinger Bands
    if show_bb:
        fig.add_trace(go.Scatter(
            x=df.index, y=df['BB_upper'],
            name='BB Upper', line=dict(color='gray', width=1, dash='dash'),
            fill=None
        ), row=1, col=1)
        
        fig.add_trace(go.Scatter(
            x=df.index, y=df['BB_lower'],
            name='BB Lower', line=dict(color='gray', width=1, dash='dash'),
            fill='tonexty', fillcolor='rgba(128, 128, 128, 0.1)'
        ), row=1, col=1)
    
    # RSI
    fig.add_trace(go.Scatter(
        x=df.index, y=df['RSI'],
        name='RSI', line=dict(color='#ff6b6b', width=2)
    ), row=2, col=1)
    
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1,
                 annotation_text="Overbought")
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1,
                 annotation_text="Oversold")
    fig.add_hrect(y0=30, y1=70, fillcolor="gray", opacity=0.1, row=2, col=1)
    
    # Volume
    colors = ['red' if df['close'].iloc[i] < df['close'].iloc[i-1] 
              else 'green' for i in range(1, len(df))]
    colors.insert(0, 'green')
    
    fig.add_trace(go.Bar(
        x=df.index, y=df['volume'],
        name='Volume', marker_color=colors, opacity=0.7
    ), row=3, col=1)
    
    fig.update_layout(
        template='plotly_dark',
        height=800,
        showlegend=True,
        hovermode='x unified',
        xaxis_rangeslider_visible=True
    )
    
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
    fig.update_yaxes(title_text="RSI", row=2, col=1)
    fig.update_yaxes(title_text="Volume", row=3, col=1)
    
    return fig

def create_performance_comparison(btc_df, eth_df):
    """Create comparison chart for BTC and ETH"""
    # Normalize prices to 100 (percentage change from start)
    btc_norm = (btc_df['close'] / btc_df['close'].iloc[0]) * 100
    eth_norm = (eth_df['close'] / eth_df['close'].iloc[0]) * 100
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=btc_df.index, y=btc_norm,
        name='Bitcoin (BTC)',
        line=dict(color='#f7931a', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=eth_df.index, y=eth_norm,
        name='Ethereum (ETH)',
        line=dict(color='#627eea', width=2)
    ))
    
    fig.update_layout(
        title="Bitcoin vs Ethereum Performance Comparison (Normalized to 100)",
        xaxis_title="Date",
        yaxis_title="Performance Index (Start = 100)",
        template='plotly_dark',
        height=500,
        hovermode='x unified'
    )
    
    return fig

def create_rolling_correlation(btc_df, eth_df, window=30):
    """Create rolling correlation chart"""
    # Align data by date
    common_dates = btc_df.index.intersection(eth_df.index)
    btc_returns = btc_df.loc[common_dates, 'close'].pct_change()
    eth_returns = eth_df.loc[common_dates, 'close'].pct_change()
    
    rolling_corr = btc_returns.rolling(window=window).corr(eth_returns)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=rolling_corr.index, y=rolling_corr,
        name=f'{window}-Day Rolling Correlation',
        line=dict(color='#ff6b6b', width=2),
        fill='tozeroy',
        fillcolor='rgba(255, 107, 107, 0.2)'
    ))
    
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.add_hline(y=0.7, line_dash="dash", line_color="green", 
                 annotation_text="Strong Positive")
    fig.add_hline(y=-0.7, line_dash="dash", line_color="red",
                 annotation_text="Strong Negative")
    
    fig.update_layout(
        title=f"Rolling Correlation ({window}-Day Window)",
        xaxis_title="Date",
        yaxis_title="Correlation Coefficient",
        template='plotly_dark',
        height=400
    )
    
    return fig

def create_heatmap(df, crypto_name):
    """Create correlation heatmap for various indicators"""
    # Select relevant columns
    cols = ['close', 'volume', 'Daily_Return', 'RSI', 'MACD', 'Volatility', 'ATR']
    available_cols = [col for col in cols if col in df.columns]
    
    corr_matrix = df[available_cols].corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=corr_matrix.round(2),
        texttemplate='%{text}',
        textfont={"size": 10},
        hoverongaps=False
    ))
    
    fig.update_layout(
        title=f"{crypto_name} - Indicator Correlations",
        template='plotly_dark',
        height=500
    )
    
    return fig

# ==================== SIDEBAR ====================

def render_sidebar():
    with st.sidebar:
        st.markdown("### 📊 CRYPTO DASHBOARD")
        st.markdown("---")
        
        # Crypto selection
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.markdown('<p class="sidebar-title">💰 CRYPTOCURRENCY</p>', unsafe_allow_html=True)
        
        crypto = st.radio(
            "Select Cryptocurrency",
            ["Bitcoin (BTC)", "Ethereum (ETH)"],
            index=0,
            horizontal=True
        )
        
        st.session_state.crypto_choice = "BTC" if "BTC" in crypto else "ETH"
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Date range selector
        if st.session_state.data:
            df = st.session_state.data[st.session_state.crypto_choice]
            min_date = df.index.min().date()
            max_date = df.index.max().date()
            
            st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
            st.markdown('<p class="sidebar-title">📅 DATE RANGE</p>', unsafe_allow_html=True)
            
            start_date = st.date_input(
                "Start Date",
                min_date,
                min_value=min_date,
                max_value=max_date
            )
            
            end_date = st.date_input(
                "End Date",
                max_date,
                min_value=min_date,
                max_value=max_date
            )
            
            if start_date <= end_date:
                mask = (df.index >= pd.Timestamp(start_date)) & (df.index <= pd.Timestamp(end_date))
                filtered_df = df[mask].copy()
                st.session_state.filtered_data = filtered_df
            else:
                st.error("End date must be after start date")
                st.session_state.filtered_data = df
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Chart settings
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.markdown('<p class="sidebar-title">📊 CHART SETTINGS</p>', unsafe_allow_html=True)
        
        show_ma = st.checkbox("Show Moving Averages", value=True)
        show_bb = st.checkbox("Show Bollinger Bands", value=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Analysis options
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.markdown('<p class="sidebar-title">🔧 ANALYSIS</p>', unsafe_allow_html=True)
        
        show_correlation = st.checkbox("Show Rolling Correlation", value=True)
        show_comparison = st.checkbox("Show BTC/ETH Comparison", value=True)
        show_heatmap = st.checkbox("Show Correlation Heatmap", value=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        return {
            'show_ma': show_ma,
            'show_bb': show_bb,
            'show_correlation': show_correlation,
            'show_comparison': show_comparison,
            'show_heatmap': show_heatmap
        }

# ==================== MAIN DASHBOARD ====================

def main():
    # Load data
    if st.session_state.data is None:
        with st.spinner("Loading cryptocurrency data..."):
            st.session_state.data = load_data()
    
    if st.session_state.data is None:
        st.error("Failed to load data. Please check the file.")
        return

 # Get current crypto data
    df = st.session_state.data[st.session_state.crypto_choice]
    
    # Calculate indicators
    if 'filtered_data' not in st.session_state:
        st.session_state.filtered_data = calculate_indicators(df)
    else:
        st.session_state.filtered_data = calculate_indicators(st.session_state.filtered_data)      

# Render sidebar and get settings
    settings = render_sidebar()
    
    # Get filtered data
    df_filtered = st.session_state.filtered_data
    
    # Main content
    crypto_name = "Bitcoin (BTC)" if st.session_state.crypto_choice == "BTC" else "Ethereum (ETH)"
    crypto_color = "#f7931a" if st.session_state.crypto_choice == "BTC" else "#627eea"
    
    st.markdown(f"""
    <div style='display: flex; justify-content: space-between; align-items: center;'>
        <h1>📈 {crypto_name} Time Series Analysis</h1>
        <span style='color: {crypto_color}; font-weight: bold;'>● LIVE DATA</span>
    </div>
    """, unsafe_allow_html=True)
    
    # Display key metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    current_price = df_filtered['close'].iloc[-1]
    price_change_7d = ((df_filtered['close'].iloc[-1] - df_filtered['close'].iloc[-7]) / df_filtered['close'].iloc[-7]) * 100 if len(df_filtered) >= 7 else 0
    price_change_30d = ((df_filtered['close'].iloc[-1] - df_filtered['close'].iloc[-30]) / df_filtered['close'].iloc[-30]) * 100 if len(df_filtered) >= 30 else 0
    volume_avg = df_filtered['volume'].mean()
    high_52w = df_filtered['high'].rolling(window=365).max().iloc[-1] if len(df_filtered) >= 365 else df_filtered['high'].max()
    low_52w = df_filtered['low'].rolling(window=365).min().iloc[-1] if len(df_filtered) >= 365 else df_filtered['low'].min()
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("💰 Current Price", f"${current_price:,.2f}", f"{price_change_7d:+.2f}% (7d)")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.metric("📈 30-Day Change", f"{price_change_30d:+.2f}%")
    
    with col3:
        st.metric("📊 Avg Volume", f"{volume_avg:,.0f}")
    
    with col4:
        st.metric("📈 52-Week High", f"${high_52w:,.2f}")
    
    with col5:
        st.metric("📉 52-Week Low", f"${low_52w:,.2f}")
    
    # Generate and display signals
    signals = generate_signals(df_filtered)
    if signals:
        st.markdown("### 🚦 TRADING SIGNALS")
        cols = st.columns(min(len(signals), 4))
        for idx, (signal, description, signal_type) in enumerate(signals):
            with cols[idx % 4]:
                css_class = "signal-buy" if signal_type == "buy" else "signal-sell"
                st.markdown(f'<div class="{css_class}"><strong>{signal}</strong><br>{description}</div>', 
                           unsafe_allow_html=True)
    
    # Main chart
    st.markdown("### 📊 Price Chart with Technical Indicators")
    fig = create_candlestick_chart(
        df_filtered, 
        f"{crypto_name} - {df_filtered.index[0].strftime('%Y-%m-%d')} to {df_filtered.index[-1].strftime('%Y-%m-%d')}",
        settings['show_ma'],
        settings['show_bb']
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Two-column layout for additional analysis
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📈 RSI Analysis")
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=df_filtered.index, y=df_filtered['RSI'], 
                                     name='RSI', line=dict(color='#ff6b6b', width=2)))
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", 
                         annotation_text="Overbought")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="green",
                         annotation_text="Oversold")
        fig_rsi.add_hrect(y0=30, y1=70, fillcolor="gray", opacity=0.1,
                          annotation_text="Normal Range")
        fig_rsi.update_layout(template='plotly_dark', height=400)
        st.plotly_chart(fig_rsi, use_container_width=True)
        
        # RSI statistics
        st.write(f"**Current RSI:** {df_filtered['RSI'].iloc[-1]:.2f}")
        st.write(f"**RSI Mean:** {df_filtered['RSI'].mean():.2f}")
        st.write(f"**RSI Std Dev:** {df_filtered['RSI'].std():.2f}")
        st.write(f"**Days Oversold (RSI < 30):** {(df_filtered['RSI'] < 30).sum()}")
        st.write(f"**Days Overbought (RSI > 70):** {(df_filtered['RSI'] > 70).sum()}")
    
    with col2:
        st.markdown("### 📊 MACD Analysis")
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Scatter(x=df_filtered.index, y=df_filtered['MACD'], 
                                     name='MACD', line=dict(color='#667eea', width=2)))
        fig_macd.add_trace(go.Scatter(x=df_filtered.index, y=df_filtered['MACD_signal'], 
                                     name='Signal', line=dict(color='#ff6b6b', width=2)))
        fig_macd.add_trace(go.Bar(x=df_filtered.index, y=df_filtered['MACD_histogram'], 
                                  name='Histogram', marker_color='gray', opacity=0.5))
        fig_macd.update_layout(template='plotly_dark', height=400)
        st.plotly_chart(fig_macd, use_container_width=True)
        
        # MACD statistics
        st.write(f"**Current MACD:** {df_filtered['MACD'].iloc[-1]:.2f}")
        st.write(f"**Current Signal:** {df_filtered['MACD_signal'].iloc[-1]:.2f}")
        st.write(f"**Histogram:** {df_filtered['MACD_histogram'].iloc[-1]:.2f}")
        st.write(f"**MACD Crossovers:** {((df_filtered['MACD'] > df_filtered['MACD_signal']) != (df_filtered['MACD'].shift() > df_filtered['MACD_signal'].shift())).sum()}")
    
    # Third row - Volatility and Distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🌊 Volatility Analysis")
        fig_vol = go.Figure()
        fig_vol.add_trace(go.Scatter(x=df_filtered.index, y=df_filtered['Volatility'], 
                                     name='Volatility', fill='tozeroy',
                                     line=dict(color='orange', width=2)))
        fig_vol.update_layout(template='plotly_dark', height=400,
                             title="Rolling 20-day Volatility (Annualized)",
                             yaxis_title="Volatility (%)")
        st.plotly_chart(fig_vol, use_container_width=True)
        
        # Volatility stats
        st.write(f"**Current Volatility:** {df_filtered['Volatility'].iloc[-1]:.2f}%")
        st.write(f"**Average Volatility:** {df_filtered['Volatility'].mean():.2f}%")
        st.write(f"**Max Volatility:** {df_filtered['Volatility'].max():.2f}%")
        st.write(f"**Min Volatility:** {df_filtered['Volatility'].min():.2f}%")
    
    with col2:
        st.markdown("### 📊 Price Distribution")
        fig_dist = go.Figure()
        fig_dist.add_trace(go.Histogram(x=df_filtered['close'], nbinsx=50, 
                                        marker_color=crypto_color, opacity=0.7))
        fig_dist.add_vline(x=df_filtered['close'].mean(), line_dash="dash", 
                          line_color="red", annotation_text="Mean")
        fig_dist.add_vline(x=df_filtered['close'].median(), line_dash="dash", 
                          line_color="green", annotation_text="Median")
        fig_dist.update_layout(template='plotly_dark', height=400,
                              title="Price Distribution Histogram",
                              xaxis_title="Price (USD)",
                              yaxis_title="Frequency")
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Distribution stats
        st.write(f"**Mean Price:** ${df_filtered['close'].mean():,.2f}")
        st.write(f"**Median Price:** ${df_filtered['close'].median():,.2f}")
        st.write(f"**Price Std Dev:** ${df_filtered['close'].std():,.2f}")
        st.write(f"**Price Range:** ${df_filtered['close'].min():,.2f} - ${df_filtered['close'].max():,.2f}")
    
    # BTC/ETH Comparison
    if settings['show_comparison']:
        st.markdown("### 🔄 Bitcoin vs Ethereum Performance")
        fig_comp = create_performance_comparison(
            st.session_state.data['BTC'],
            st.session_state.data['ETH']
        )
        st.plotly_chart(fig_comp, use_container_width=True)
    
    # Rolling Correlation
    if settings['show_correlation']:
        st.markdown("### 📈 BTC-ETH Rolling Correlation")
        fig_corr = create_rolling_correlation(
            st.session_state.data['BTC'],
            st.session_state.data['ETH'],
            window=30
        )
        st.plotly_chart(fig_corr, use_container_width=True)
    
    # Correlation Heatmap
    if settings['show_heatmap']:
        st.markdown("### 🔗 Correlation Heatmap")
        fig_heat = create_heatmap(df_filtered, crypto_name)
        st.plotly_chart(fig_heat, use_container_width=True)
    
    # Support and Resistance Levels
    st.markdown("### 🎯 Support & Resistance Levels")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Current Support", f"${df_filtered['Support'].iloc[-1]:,.2f}")
        st.metric("Current Resistance", f"${df_filtered['Resistance'].iloc[-1]:,.2f}")
    
    with col2:
        st.metric("Strong Support (50-day)", f"${df_filtered['SMA_50'].iloc[-1]:,.2f}")
        st.metric("Strong Support (200-day)", f"${df_filtered['SMA_200'].iloc[-1]:,.2f}")
    
    with col3:
        distance_to_support = ((df_filtered['close'].iloc[-1] - df_filtered['Support'].iloc[-1]) / df_filtered['Support'].iloc[-1]) * 100
        distance_to_resistance = ((df_filtered['Resistance'].iloc[-1] - df_filtered['close'].iloc[-1]) / df_filtered['close'].iloc[-1]) * 100
        st.metric("Distance to Support", f"{distance_to_support:.1f}%")
        st.metric("Distance to Resistance", f"{distance_to_resistance:.1f}%")
    
    # Data table
    with st.expander("📋 View Raw Data", expanded=False):
        st.dataframe(df_filtered.tail(100))
    
    # Summary statistics
    with st.expander("📊 Summary Statistics", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Price Statistics")
            price_stats = df_filtered['close'].describe()
            st.dataframe(price_stats)
        
        with col2:
            st.subheader("Volume Statistics")
            volume_stats = df_filtered['volume'].describe()
            st.dataframe(volume_stats)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray; padding: 1rem;'>
        <p>⚡ <strong>Bitcoin & Ethereum Time Series Analysis Dashboard</strong> - Powered by Streamlit & Plotly</p>
        <p>📊 Data from 2018 to 2024 | Daily OHLCV Data</p>
        <p>⚠️ Disclaimer: This dashboard is for informational and educational purposes only. Not financial advice.</p>
        <p>📈 Technical indicators: RSI, MACD, Bollinger Bands, Moving Averages, Volatility Analysis</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()              