import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
import numpy as np

# Load Excel file
@st.cache_data
def load_data():
    df = pd.read_excel("BD-Oppty report_Q3Q4-2025.xlsx", sheet_name="Report")
    return df

df = load_data()

# Sidebar filters
st.sidebar.header("Filters")
owners = st.sidebar.multiselect("Select Owner(s)", df["Opportunity Owner"].unique())

if "Fiscal Period" in df.columns:
    quarters = st.sidebar.multiselect("Select Fiscal Quarter", df["Fiscal Period"].unique())
else:
    quarters = []
    st.sidebar.write("Fiscal Period column not found")

if "Stage" in df.columns:
    stages = st.sidebar.multiselect("Select Stage", df["Stage"].unique())
else:
    stages = []
    st.sidebar.write("Stage column not found")

# Apply filters
filtered_df = df.copy()
if owners:
    filtered_df = filtered_df[filtered_df["Opportunity Owner"].isin(owners)]
if quarters:
    filtered_df = filtered_df[filtered_df["Fiscal Period"].isin(quarters)]
if stages:
    filtered_df = filtered_df[filtered_df["Stage"].isin(stages)]

# Dashboard
st.title("📊 BD Opportunity Dashboard (Q3 & Q4 2025)")

# KPI metrics
col1, col2, col3 = st.columns(3)
col1.metric("Total Pipeline", f"${filtered_df['Amount'].sum():,.0f}")
col2.metric("Opportunities", len(filtered_df))
col3.metric("Win Rate", f"{(len(filtered_df[filtered_df['Stage']=='Closed Won']) / max(1,len(filtered_df[filtered_df['Stage'].isin(['Closed Won','Closed Lost'])]))) * 100:.1f}%")

# Charts
st.subheader("Pipeline by Stage")
stage_chart = px.bar(filtered_df.groupby("Stage")["Amount"].sum().reset_index(),
                     x="Stage", y="Amount", text="Amount")
st.plotly_chart(stage_chart, use_container_width=True)

st.subheader("Revenue by Quarter")
quarter_chart = px.bar(filtered_df.groupby("Fiscal Period")["Amount"].sum().reset_index(),
                       x="Fiscal Period", y="Amount", text="Amount")
st.plotly_chart(quarter_chart, use_container_width=True)

st.subheader("Top 5 Owners by Pipeline")
owner_chart = px.bar(filtered_df.groupby("Opportunity Owner")["Amount"].sum().nlargest(5).reset_index(),
                     x="Opportunity Owner", y="Amount", text="Amount")
st.plotly_chart(owner_chart, use_container_width=True)

st.subheader("Top 5 Accounts by Expected Revenue")
account_chart = px.bar(filtered_df.groupby("Account Name")["Amount"].sum().nlargest(5).reset_index(),
                       x="Account Name", y="Amount", text="Amount")
st.plotly_chart(account_chart, use_container_width=True)

# Forecasted Revenue
st.subheader("📈 Forecasted Revenue")

try:
    # Prepare data for Prophet
    quarterly_data = filtered_df.groupby("Fiscal Period")["Amount"].sum().reset_index()
    
    # Get unique quarters and create dynamic date mapping
    unique_quarters = quarterly_data["Fiscal Period"].unique()
    quarter_dates = {}
    
    # Create date mapping based on actual quarter names
    for i, quarter in enumerate(sorted(unique_quarters)):
        quarter_dates[quarter] = f"2025-{(i*3)+1:02d}-01"
    
    # Map quarters to dates
    quarterly_data["ds"] = quarterly_data["Fiscal Period"].map(quarter_dates)
    quarterly_data = quarterly_data.dropna()
    quarterly_data["ds"] = pd.to_datetime(quarterly_data["ds"])
    quarterly_data = quarterly_data.rename(columns={"Amount": "y"})
    
    if len(quarterly_data) >= 2:
        # Fit Prophet model
        model = Prophet()
        model.fit(quarterly_data)
        
        # Create future dataframe for next 4 quarters
        future = model.make_future_dataframe(periods=4, freq='QS')
        forecast = model.predict(future)
        
        # Create professional forecast chart
        fig = go.Figure()
        
        # Confidence interval (background)
        fig.add_trace(go.Scatter(
            x=forecast["ds"],
            y=forecast["yhat_upper"],
            fill=None,
            mode='lines',
            line_color='rgba(0,0,0,0)',
            showlegend=False,
            hoverinfo='skip'
        ))
        
        fig.add_trace(go.Scatter(
            x=forecast["ds"],
            y=forecast["yhat_lower"],
            fill='tonexty',
            mode='lines',
            line_color='rgba(0,0,0,0)',
            name='95% Confidence Interval',
            fillcolor='rgba(99, 110, 250, 0.2)',
            hoverinfo='skip'
        ))
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=quarterly_data["ds"],
            y=quarterly_data["y"],
            mode='markers+lines',
            name='Historical Revenue',
            line=dict(color='#636EFA', width=3),
            marker=dict(size=8, color='#636EFA'),
            hovertemplate='<b>Historical</b><br>Date: %{x}<br>Revenue: $%{y:,.0f}<extra></extra>'
        ))
        
        # Forecast line
        future_data = forecast[forecast["ds"] > quarterly_data["ds"].max()]
        fig.add_trace(go.Scatter(
            x=future_data["ds"],
            y=future_data["yhat"],
            mode='markers+lines',
            name='Forecasted Revenue',
            line=dict(color='#EF553B', width=3, dash='dash'),
            marker=dict(size=8, color='#EF553B'),
            hovertemplate='<b>Forecast</b><br>Date: %{x}<br>Revenue: $%{y:,.0f}<extra></extra>'
        ))
        
        fig.update_layout(
            title={
                'text': '<b>Revenue Forecast Analysis</b><br><sub>Prophet Model - Next 4 Quarters Projection</sub>',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 20, 'color': 'white'}
            },
            xaxis={
                'title': {'text': '<b>Time Period</b>', 'font': {'size': 14, 'color': 'white'}},
                'showgrid': True,
                'gridcolor': 'rgba(128,128,128,0.3)',
                'tickformat': '%Y Q%q',
                'tickfont': {'color': 'white'}
            },
            yaxis={
                'title': {'text': '<b>Revenue (USD)</b>', 'font': {'size': 14, 'color': 'white'}},
                'showgrid': True,
                'gridcolor': 'rgba(128,128,128,0.3)',
                'tickformat': '$,.0f',
                'tickfont': {'color': 'white'}
            },
            plot_bgcolor='#0E1117',
            paper_bgcolor='#0E1117',
            font={'family': 'Arial, sans-serif', 'size': 12, 'color': 'white'},
            legend={
                'orientation': 'h',
                'yanchor': 'top',
                'y': -0.15,
                'xanchor': 'center',
                'x': 0.5,
                'font': {'color': 'white'}
            },
            hovermode='x unified',
            margin=dict(t=80, b=100, l=60, r=60)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Professional forecast summary
        future_forecast = forecast[forecast["ds"] > quarterly_data["ds"].max()]
        
        st.markdown("### 📊 Forecast Summary")
        
        # Create columns for forecast metrics
        cols = st.columns(len(future_forecast))
        
        for i, (_, row) in enumerate(future_forecast.iterrows()):
            quarter = row["ds"].strftime("%Y Q%q")
            predicted = row['yhat']
            margin = (row['yhat_upper'] - row['yhat_lower']) / 2
            
            with cols[i]:
                st.metric(
                    label=quarter,
                    value=f"${predicted:,.0f}",
                    delta=f"±${margin:,.0f}"
                )
    
    else:
        st.warning(f"Insufficient data for forecasting. Found {len(quarterly_data)} quarters, minimum 2 required.")
        
except Exception as e:
    st.error(f"Forecasting error: {str(e)}")
    st.info("Install Prophet with: pip install prophet")

# Show raw data
with st.expander("📂 Show Raw Data"):
    st.dataframe(filtered_df)
