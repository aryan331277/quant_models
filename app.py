import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Quantitative Finance Analysis Suite",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .category-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #ff7f0e;
        margin: 1rem 0;
    }
    .model-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
    .recommendation-box {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #1f77b4;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #ffc107;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Main title
st.markdown('<div class="main-header">📊 Quantitative Finance Analysis Suite</div>', unsafe_allow_html=True)

# Sidebar for uploads and configuration
st.sidebar.header("🔧 Configuration & Uploads")

# API Keys section
st.sidebar.subheader("🔑 API Keys")
api_keys = {}
api_keys['alpha_vantage'] = st.sidebar.text_input("Alpha Vantage API Key", type="password", help="For additional market data")
api_keys['quandl'] = st.sidebar.text_input("Quandl API Key", type="password", help="For economic data")
api_keys['fred'] = st.sidebar.text_input("FRED API Key", type="password", help="For economic indicators")

# File uploads
st.sidebar.subheader("📁 File Uploads")
uploaded_files = {}
uploaded_files['csv'] = st.sidebar.file_uploader("Upload CSV File", type=['csv'], help="Upload your financial data in CSV format")
uploaded_files['xlsx'] = st.sidebar.file_uploader("Upload Excel File", type=['xlsx', 'xls'], help="Upload your financial data in Excel format")

# Live stock data section
st.sidebar.subheader("📈 Live Stock Data")
stock_symbol = st.sidebar.text_input("Stock Symbol", value="AAPL", help="Enter stock ticker (e.g., AAPL, GOOGL, TSLA)")
period = st.sidebar.selectbox("Time Period", ["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y"], index=6)

# Analysis Categories
ANALYSIS_CATEGORIES = {
    "📈 Risk & Portfolio Optimization": {
        "models": [
            "Markowitz Mean-Variance Optimization",
            "Black-Litterman Model", 
            "Kelly Criterion Portfolio Allocation",
            "Conditional Value at Risk (CVaR) Optimization",
            "Hierarchical Risk Parity (HRP)"
        ],
        "data_requirements": ["Historical prices", "Expected returns", "Covariance matrix"],
        "use_cases": ["Portfolio construction", "Risk management", "Asset allocation"]
    },
    "⏳ Time Series & Forecasting": {
        "models": [
            "ARIMA + AutoARIMA",
            "GARCH (Volatility Forecasting)",
            "Kalman Filters",
            "State Space Models (Dynamic Linear Models)",
            "Prophet with Regime Switching or Holiday Effects"
        ],
        "data_requirements": ["Time series data", "Historical prices", "Volume data"],
        "use_cases": ["Price forecasting", "Volatility prediction", "Trend analysis"]
    },
    "🧮 Factor Models": {
        "models": [
            "Fama-French 3-Factor",
            "Fama-French 5-Factor", 
            "Momentum Factor Modeling",
            "Principal Component Analysis (PCA) for Factor Extraction",
            "Rolling Factor Regression / Time-Varying Betas"
        ],
        "data_requirements": ["Stock returns", "Market data", "Factor data (SMB, HML, etc.)"],
        "use_cases": ["Performance attribution", "Risk factor analysis", "Alpha generation"]
    },
    "⚖️ Options & Derivatives": {
        "models": [
            "Black-Scholes Pricing (Analytical & Monte Carlo)",
            "Binomial Tree Pricing (with Greeks)",
            "Implied Volatility Surface Construction",
            "Greeks Sensitivity Plotting + Hedging",
            "Exotic Option (e.g., Asian or Barrier) Pricing"
        ],
        "data_requirements": ["Option prices", "Underlying prices", "Risk-free rates", "Volatility"],
        "use_cases": ["Option pricing", "Risk management", "Hedging strategies"]
    },
    "🔄 Execution & Microstructure": {
        "models": [
            "Almgren-Chriss Optimal Execution Model",
            "VWAP/TWAP Execution Comparison",
            "Market Impact Modeling",
            "Order Book Dynamics (LOB Depth Modeling)",
            "Slippage + Transaction Cost Analysis"
        ],
        "data_requirements": ["High-frequency data", "Order book data", "Trade execution data"],
        "use_cases": ["Trade execution optimization", "Market impact analysis", "Cost analysis"]
    },
    "🤖 Machine Learning in Quant Finance": {
        "models": [
            "XGBoost for Credit Risk Scoring",
            "LSTM for Time-Series Return Prediction",
            "Random Forest for Default Probability",
            "Reinforcement Learning for Portfolio Allocation",
            "Graph Neural Networks for Limit Order Book Prediction"
        ],
        "data_requirements": ["Large datasets", "Feature engineering", "Historical patterns"],
        "use_cases": ["Predictive modeling", "Risk assessment", "Algorithmic trading"]
    }
}

def load_data(file, file_type):
    """Load data from uploaded file"""
    try:
        if file_type == 'csv':
            return pd.read_csv(file)
        elif file_type == 'xlsx':
            return pd.read_excel(file)
    except Exception as e:
        st.error(f"Error loading {file_type} file: {str(e)}")
        return None

def analyze_data_structure(df):
    """Analyze the structure of uploaded data"""
    analysis = {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'datetime_columns': df.select_dtypes(include=['datetime64']).columns.tolist(),
        'sample_data': df.head()
    }
    return analysis

def get_stock_data(symbol, period):
    """Fetch live stock data"""
    try:
        stock = yf.Ticker(symbol)
        data = stock.history(period=period)
        info = stock.info
        return data, info
    except Exception as e:
        st.error(f"Error fetching stock data: {str(e)}")
        return None, None

def recommend_analysis(data_analysis, api_keys, stock_data=None):
    """Recommend appropriate analysis based on available data"""
    recommendations = []
    
    if data_analysis:
        numeric_cols = data_analysis['numeric_columns']
        datetime_cols = data_analysis['datetime_columns']
        
        # Time series analysis
        if datetime_cols and len(numeric_cols) > 0:
            recommendations.append({
                'category': '⏳ Time Series & Forecasting',
                'confidence': 'High',
                'reason': f'Found datetime columns ({datetime_cols}) and numeric data suitable for time series analysis',
                'suggested_models': ['ARIMA + AutoARIMA', 'Prophet with Regime Switching']
            })
        
        # Portfolio optimization
        if len(numeric_cols) >= 3:
            recommendations.append({
                'category': '📈 Risk & Portfolio Optimization',
                'confidence': 'Medium',
                'reason': f'Multiple numeric columns ({len(numeric_cols)}) suggest portfolio data',
                'suggested_models': ['Markowitz Mean-Variance Optimization', 'CVaR Optimization']
            })
        
        # Factor models
        if 'return' in str(data_analysis['columns']).lower() or 'price' in str(data_analysis['columns']).lower():
            recommendations.append({
                'category': '🧮 Factor Models',
                'confidence': 'High',
                'reason': 'Return or price data detected, suitable for factor analysis',
                'suggested_models': ['Fama-French 3-Factor', 'PCA for Factor Extraction']
            })
        
        # ML models
        if data_analysis['shape'][0] > 1000:  # Large dataset
            recommendations.append({
                'category': '🤖 Machine Learning in Quant Finance',
                'confidence': 'High',
                'reason': f'Large dataset ({data_analysis["shape"][0]} rows) suitable for ML approaches',
                'suggested_models': ['XGBoost for Credit Risk', 'Random Forest for Default Probability']
            })
    
    # Stock-specific recommendations
    if stock_data is not None:
        recommendations.append({
            'category': '⏳ Time Series & Forecasting',
            'confidence': 'High',
            'reason': 'Live stock data available for forecasting analysis',
            'suggested_models': ['GARCH (Volatility Forecasting)', 'ARIMA + AutoARIMA']
        })
        
        recommendations.append({
            'category': '⚖️ Options & Derivatives',
            'confidence': 'Medium',
            'reason': 'Stock data can be used for option pricing models',
            'suggested_models': ['Black-Scholes Pricing', 'Implied Volatility Surface']
        })
    
    return recommendations

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.header("🔍 Data Analysis & Recommendations")
    
    # Process uploaded files
    data_analysis = None
    uploaded_data = None
    
    for file_type, file in uploaded_files.items():
        if file is not None:
            st.subheader(f"📊 {file_type.upper()} File Analysis")
            uploaded_data = load_data(file, file_type)
            
            if uploaded_data is not None:
                data_analysis = analyze_data_structure(uploaded_data)
                
                # Display data info
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Rows", data_analysis['shape'][0])
                with col_b:
                    st.metric("Columns", data_analysis['shape'][1])
                with col_c:
                    st.metric("Numeric Columns", len(data_analysis['numeric_columns']))
                
                # Show sample data
                st.subheader("Sample Data")
                st.dataframe(data_analysis['sample_data'])
                
                # Column information
                with st.expander("Column Details"):
                    col_info_df = pd.DataFrame({
                        'Column': data_analysis['columns'],
                        'Data Type': [data_analysis['dtypes'][col] for col in data_analysis['columns']],
                        'Missing Values': [data_analysis['missing_values'][col] for col in data_analysis['columns']]
                    })
                    st.dataframe(col_info_df)
    
    # Live stock data
    if stock_symbol:
        st.subheader(f"📈 Live Stock Data: {stock_symbol}")
        stock_data, stock_info = get_stock_data(stock_symbol, period)
        
        if stock_data is not None:
            # Display stock metrics
            col_a, col_b, col_c, col_d = st.columns(4)
            with col_a:
                st.metric("Current Price", f"${stock_data['Close'][-1]:.2f}")
            with col_b:
                change = stock_data['Close'][-1] - stock_data['Close'][-2]
                st.metric("Daily Change", f"${change:.2f}", f"{change:.2f}")
            with col_c:
                st.metric("Volume", f"{stock_data['Volume'][-1]:,.0f}")
            with col_d:
                volatility = stock_data['Close'].pct_change().std() * np.sqrt(252) * 100
                st.metric("Annualized Volatility", f"{volatility:.1f}%")
            
            # Stock price chart
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=stock_data.index,
                y=stock_data['Close'],
                mode='lines',
                name='Close Price',
                line=dict(color='#1f77b4', width=2)
            ))
            fig.update_layout(
                title=f"{stock_symbol} Stock Price ({period})",
                xaxis_title="Date",
                yaxis_title="Price ($)",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

with col2:
    st.header("🎯 Analysis Recommendations")
    
    # Generate recommendations
    recommendations = recommend_analysis(data_analysis, api_keys, stock_data)
    
    if recommendations:
        for rec in recommendations:
            st.markdown(f"""
            <div class="recommendation-box">
                <h4>{rec['category']}</h4>
                <p><strong>Confidence:</strong> {rec['confidence']}</p>
                <p><strong>Reason:</strong> {rec['reason']}</p>
                <p><strong>Suggested Models:</strong></p>
                <ul>
                    {''.join([f'<li>{model}</li>' for model in rec['suggested_models']])}
                </ul>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="warning-box">
            <p>📤 Upload data files or enter a stock symbol to get personalized analysis recommendations!</p>
        </div>
        """, unsafe_allow_html=True)

# Analysis Categories Section
st.header("📚 Available Analysis Models")

for category, details in ANALYSIS_CATEGORIES.items():
    with st.expander(f"{category} ({len(details['models'])} Models)"):
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Models")
            for i, model in enumerate(details['models'], 1):
                st.markdown(f"""
                <div class="model-card">
                    <strong>{i}. {model}</strong>
                </div>
                """, unsafe_allow_html=True)
        
        with col2:
            st.subheader("Requirements & Use Cases")
            st.write("**Data Requirements:**")
            for req in details['data_requirements']:
                st.write(f"• {req}")
            
            st.write("**Use Cases:**")
            for use_case in details['use_cases']:
                st.write(f"• {use_case}")

# API Status
st.header("🔗 API Integration Status")
col1, col2, col3 = st.columns(3)

with col1:
    alpha_status = "✅ Connected" if api_keys['alpha_vantage'] else "❌ Not Connected"
    st.metric("Alpha Vantage", alpha_status)

with col2:
    quandl_status = "✅ Connected" if api_keys['quandl'] else "❌ Not Connected"
    st.metric("Quandl", quandl_status)

with col3:
    fred_status = "✅ Connected" if api_keys['fred'] else "❌ Not Connected"
    st.metric("FRED", fred_status)

# Footer
st.markdown("---")
st.markdown("""
### 🚀 Next Steps
1. **Upload your data** using the sidebar file uploaders
2. **Add API keys** for enhanced data access
3. **Review recommendations** based on your data structure
4. **Select appropriate models** from the categories above
5. **Implement analysis** using the suggested quantitative models

*This app provides guidance on model selection. Implementation requires additional libraries and coding.*
""")

# Instructions for running the app
st.markdown("""
---
### 📋 Installation Requirements
```bash
pip install streamlit pandas numpy yfinance plotly
```

### 🏃‍♂️ Run the App
```bash
streamlit run app.py
```
""")
