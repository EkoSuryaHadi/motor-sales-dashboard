import pandas as pd
import numpy as np
import re
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import LabelEncoder
from scipy import stats

# ============================================================== #
#                     SETUP & CLEANING                          #
# ============================================================== #
st.set_page_config(
    page_title="📊 Dashboard Penjualan Motor",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
    .main { padding: 1.5rem; }
    .stMetric { background-color: #f8f9fa; padding: 1rem; border-radius: 0.8rem; box-shadow: 0 2px 6px rgba(0,0,0,0.1); }
    </style>
""", unsafe_allow_html=True)


@st.cache_data
def load_and_clean():
    if not os.path.exists("cleaned_bike_data.csv"):
        df = pd.read_csv("Databasebike.csv", on_bad_lines="skip")
        df = df.iloc[:, :22]
        cols = [
            'No', 'NoPol', 'Category', 'UnitType', 'Status', 'TypeSold', 'PurchaseDate',
            'Aging1', 'Aging2', 'SalesDate', 'Month', 'MAct', 'AgingSales',
            'UnitBeli', 'BeginningInv', 'PriceExcVAT', 'PriceIncVAT',
            'EndingInv', 'GrossProfit', 'TradingProfit', 'NetTradingProfit', 'Extra'
        ]
        df.columns = cols[:len(df.columns)]
        df = df.drop(columns=[
            'Aging1', 'Aging2', 'BeginningInv', 'EndingInv',
            'TradingProfit', 'Extra', 'No', 'Status', 'TypeSold', 'MAct'
        ], errors='ignore')
        df['PurchaseDate'] = pd.to_datetime(df['PurchaseDate'], format='%d-%b-%y', errors='coerce')
        df['SalesDate'] = pd.to_datetime(df['SalesDate'], format='%d-%b-%y', errors='coerce')
        df['Brand'] = df['UnitType'].str.split().str[0].str.upper()
        df['Brand'] = df['Brand'].replace({
            'HONDA': 'Honda', 'YAMAHA': 'Yamaha', 'SUZUKI': 'Suzuki',
            'KAWASAKI': 'Kawasaki', 'VESPA': 'Vespa', 'PIAGGIO': 'Piaggio'
        })
        def clean_currency(x):
            if pd.isna(x) or x in ['-', '', ' -   ']:
                return 0.0
            if isinstance(x, str):
                cleaned = re.sub(r'[^\d\-]', '', x)
                return float(cleaned) if cleaned else 0.0
            return float(x)
        for col in ['UnitBeli', 'PriceExcVAT', 'PriceIncVAT', 'GrossProfit', 'NetTradingProfit']:
            df[col] = df[col].apply(clean_currency)
        df['ProfitMargin'] = np.where(df['UnitBeli'] != 0, (df['NetTradingProfit'] / df['UnitBeli']) * 100, 0)
        df['SalesMonth'] = df['SalesDate'].dt.to_period('M')
        df['SalesMonthStr'] = df['SalesDate'].dt.strftime('%Y-%m')
        df['AgingDays'] = (df['SalesDate'] - df['PurchaseDate']).dt.days.fillna(0).astype(int)
        df.to_csv("cleaned_bike_data.csv", index=False)
    else:
        df = pd.read_csv("cleaned_bike_data.csv")
        df['SalesDate'] = pd.to_datetime(df['SalesDate'])
        df['PurchaseDate'] = pd.to_datetime(df['PurchaseDate'])
        df['SalesMonth'] = df['SalesDate'].dt.to_period('M')
        df['SalesMonthStr'] = df['SalesDate'].dt.strftime('%Y-%m')
        df['AgingDays'] = (df['SalesDate'] - df['PurchaseDate']).dt.days.fillna(0).astype(int)
    return df

df = load_and_clean()

# ============================================================== #
#                     MACHINE LEARNING MODELS                   #
# ============================================================== #
@st.cache_resource
def train_ml_models(df):
    models = {}
    encoders = {}
    # --- AgingDays Regressor ---
    df_aging = df.dropna(subset=['AgingDays', 'Brand', 'Category', 'UnitBeli'])
    if len(df_aging) > 10:
        le_brand = LabelEncoder()
        le_cat = LabelEncoder()
        X = df_aging[['UnitBeli']].copy()
        X['Brand_enc'] = le_brand.fit_transform(df_aging['Brand'])
        X['Category_enc'] = le_cat.fit_transform(df_aging['Category'])
        y = df_aging['AgingDays']
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)
        models['aging'] = model
        encoders['aging'] = {'brand': le_brand, 'category': le_cat}
    # --- NetTradingProfit Regressor ---
    df_profit = df.dropna(subset=['NetTradingProfit', 'Brand', 'Category', 'UnitBeli', 'AgingDays'])
    if len(df_profit) > 10:
        le_brand2 = LabelEncoder()
        le_cat2 = LabelEncoder()
        X2 = df_profit[['UnitBeli', 'AgingDays']].copy()
        X2['Brand_enc'] = le_brand2.fit_transform(df_profit['Brand'])
        X2['Category_enc'] = le_cat2.fit_transform(df_profit['Category'])
        y2 = df_profit['NetTradingProfit']
        model2 = RandomForestRegressor(n_estimators=100, random_state=42)
        model2.fit(X2, y2)
        models['profit'] = model2
        encoders['profit'] = {'brand': le_brand2, 'category': le_cat2}
    # --- Anomaly Detection ---
    df_anomaly = df[['NetTradingProfit', 'UnitBeli', 'AgingDays']].dropna()
    if len(df_anomaly) > 10:
        iso = IsolationForest(contamination=0.1, random_state=42)
        iso.fit(df_anomaly)
        models['anomaly'] = iso
    return models, encoders

models, encoders = train_ml_models(df)

# ============================================================== #
#                     SIDEBAR NAVIGATION                        #
# ============================================================== #
st.sidebar.title("🧭 Navigasi")
page = st.sidebar.selectbox(
    "Pilih Halaman",
    [
        "🏠 Dashboard",
        "📦 Aging Inventory",
        "📈 ROI per Merek",
        "📊 Analisis Unit Type",
        "⚠️ Profit Negatif",
        "🔍 Prediksi Penjualan",
        "⏱️ Prediksi Waktu Penjualan",
        "💰 Prediksi Laba Bersih",
        "🚨 Deteksi Anomali",
        "📥 Unduh Data"
    ]
)

st.sidebar.markdown("---")
st.sidebar.header("FilterWhere")
min_date = df['SalesDate'].min().date()
max_date = df['SalesDate'].max().date()
date_range = st.sidebar.date_input("Rentang Tanggal", [min_date, max_date], min_value=min_date, max_value=max_date)
brands = st.sidebar.multiselect("Merek", sorted(df['Brand'].dropna().unique()), default=sorted(df['Brand'].dropna().unique()))
categories = st.sidebar.multiselect("Sumber", sorted(df['Category'].dropna().unique()), default=sorted(df['Category'].dropna().unique()))

filtered_df = df[
    (df['SalesDate'].dt.date >= date_range[0]) &
    (df['SalesDate'].dt.date <= date_range[1]) &
    (df['Brand'].isin(brands)) &
    (df['Category'].isin(categories))
]

# ============================================================== #
#                       HALAMAN-HALAMAN                         #
# ============================================================== #

if page == "🏠 Dashboard":
    st.title("📊 Dashboard Utama Penjualan Motor")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Unit Terjual", f"{filtered_df.shape[0]:,}")
    col2.metric("Total Revenue", f"Rp{filtered_df['PriceIncVAT'].sum():,.0f}")
    col3.metric("Net Profit", f"Rp{filtered_df['NetTradingProfit'].sum():,.0f}")
    col4.metric("Rata-rata Margin", f"{filtered_df['ProfitMargin'].mean():.1f}%")
    monthly = filtered_df.groupby('SalesMonthStr')[['PriceIncVAT', 'NetTradingProfit']].sum().reset_index()
    if not monthly.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=monthly['SalesMonthStr'], y=monthly['PriceIncVAT'], mode='lines+markers', name='Revenue'))
        fig.add_trace(go.Scatter(x=monthly['SalesMonthStr'], y=monthly['NetTradingProfit'], mode='lines+markers', name='Profit'))
        fig.update_layout(height=400, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

elif page == "📦 Aging Inventory":
    st.title("⏳ Analisis Aging Inventory")
    if not filtered_df.empty:
        fig = px.histogram(filtered_df, x='AgingDays', nbins=30, title="Distribusi Aging Inventory")
        st.plotly_chart(fig, use_container_width=True)
        col1, col2, col3 = st.columns(3)
        col1.metric("Rata-rata", f"{filtered_df['AgingDays'].mean():.1f} hari")
        col2.metric("Median", f"{filtered_df['AgingDays'].median():.0f} hari")
        col3.metric("Maksimum", f"{filtered_df['AgingDays'].max():.0f} hari")
        slow_moving = filtered_df[filtered_df['AgingDays'] > 30].sort_values('AgingDays', ascending=False)
        if not slow_moving.empty:
            st.subheader("Unit dengan Aging > 30 Hari")
            st.dataframe(slow_moving[['NoPol', 'Brand', 'UnitType', 'AgingDays', 'NetTradingProfit']].head(10), use_container_width=True)

elif page == "📈 ROI per Merek":
    st.title("📊 ROI per Merek")
    roi_brand = filtered_df.groupby('Brand').agg(
        total_profit=('NetTradingProfit', 'sum'),
        total_cost=('UnitBeli', 'sum')
    ).reset_index()
    roi_brand['ROI (%)'] = np.where(roi_brand['total_cost'] > 0, (roi_brand['total_profit'] / roi_brand['total_cost']) * 100, 0)
    if not roi_brand.empty:
        fig = px.bar(roi_brand, x='Brand', y='ROI (%)', color='ROI (%)', color_continuous_scale='RdYlGn')
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(roi_brand[['Brand', 'total_cost', 'total_profit', 'ROI (%)']].style.format({
            'total_cost': 'Rp{:.0f}',
            'total_profit': 'Rp{:.0f}',
            'ROI (%)': '{:.2f}%'
        }), use_container_width=True)

elif page == "📊 Analisis Unit Type":
    st.title("🔍 Analisis per Jenis Motor")
    unit_perf = filtered_df.groupby('UnitType').agg(
        unit_sold=('NetTradingProfit', 'count'),
        total_profit=('NetTradingProfit', 'sum'),
        avg_profit=('NetTradingProfit', 'mean')
    ).sort_values('total_profit', ascending=False)
    st.subheader("Top 10 Unit: Total Profit")
    st.bar_chart(unit_perf['total_profit'].head(10))
    st.subheader("Detail")
    st.dataframe(unit_perf.style.format({
        'avg_profit': 'Rp{:.0f}',
        'total_profit': 'Rp{:.0f}'
    }), use_container_width=True)

elif page == "⚠️ Profit Negatif":
    st.title("🚨 Transaksi dengan Profit Negatif")
    loss_df = filtered_df[filtered_df['NetTradingProfit'] < 0].sort_values('NetTradingProfit')
    if not loss_df.empty:
        st.metric("Jumlah Rugi", f"{loss_df.shape[0]} unit")
        st.metric("Total Kerugian", f"Rp{loss_df['NetTradingProfit'].sum():,.0f}")
        st.dataframe(loss_df[[
            'SalesDate', 'NoPol', 'Brand', 'UnitType', 'Category',
            'UnitBeli', 'PriceIncVAT', 'NetTradingProfit', 'AgingDays'
        ]].style.format({
            'UnitBeli': 'Rp{:.0f}',
            'PriceIncVAT': 'Rp{:.0f}',
            'NetTradingProfit': 'Rp{:.0f}'
        }), use_container_width=True)
    else:
        st.success("Tidak ada transaksi dengan profit negatif pada filter saat ini.")

elif page == "🔍 Prediksi Penjualan":
    st.title("🔮 Prediksi Penjualan Bulanan")
    monthly_sales = filtered_df.groupby('SalesMonthStr').size().reset_index(name='Units')
    monthly_sales['SalesMonthStr'] = pd.to_datetime(monthly_sales['SalesMonthStr'])
    if len(monthly_sales) < 3:
        st.warning("Data tidak cukup untuk prediksi (minimal 3 bulan)")
    else:
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            model = ExponentialSmoothing(monthly_sales['Units'], trend='add').fit()
            forecast = model.forecast(3)
            last_date = monthly_sales['SalesMonthStr'].max()
            future_dates = [(last_date + pd.DateOffset(months=i)).strftime('%Y-%m') for i in range(1, 4)]
            forecast_df = pd.DataFrame({'Bulan': future_dates, 'Prediksi Unit': forecast})
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=monthly_sales['SalesMonthStr'], y=monthly_sales['Units'], mode='lines+markers', name='Aktual'))
            fig.add_trace(go.Scatter(x=forecast_df['Bulan'], y=forecast_df['Prediksi Unit'], mode='lines+markers', name='Prediksi', line=dict(dash='dash')))
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(forecast_df.style.format({'Prediksi Unit': '{:.0f}'}), use_container_width=True)
        except Exception as e:
            st.error(f"Tidak bisa memprediksi: {e}")

elif page == "⏱️ Prediksi Waktu Penjualan":
    st.title("⏱️ Prediksi Lama Penjualan (Aging Days) — ML")
    if 'aging' not in models:
        st.warning("Model tidak bisa dilatih: data tidak cukup")
    else:
        pred_df = filtered_df[['Brand', 'Category', 'UnitBeli']].dropna().drop_duplicates().reset_index(drop=True)
        if pred_df.empty:
            st.warning("Tidak ada data untuk diprediksi")
        else:
            le_brand = encoders['aging']['brand']
            le_cat = encoders['aging']['category']
            def safe_transform(series, encoder):
                known = pd.Series(encoder.classes_)
                mask = series.isin(known)
                transformed = pd.Series(index=series.index, dtype=int)
                transformed[mask] = encoder.transform(series[mask])
                transformed[~mask] = -1
                return transformed
            X_pred = pred_df[['UnitBeli']].copy()
            X_pred['Brand_enc'] = safe_transform(pred_df['Brand'], le_brand)
            X_pred['Category_enc'] = safe_transform(pred_df['Category'], le_cat)
            valid_mask = (X_pred['Brand_enc'] != -1) & (X_pred['Category_enc'] != -1)
            aging_pred = [None] * len(X_pred)
            if valid_mask.any():
                pred_values = models['aging'].predict(X_pred[valid_mask])
                # Gunakan posisi integer (urutan baris)
                valid_positions = valid_mask[valid_mask].index.tolist()
                for i, pos in enumerate(valid_positions):
                    aging_pred[pos] = round(pred_values[i], 1)
            result = pred_df.copy()
            result['Prediksi Aging (Hari)'] = aging_pred
            result = result.sort_values('Prediksi Aging (Hari)', ascending=False)
            st.dataframe(result, use_container_width=True)

elif page == "💰 Prediksi Laba Bersih":
    st.title("💰 Prediksi Laba Bersih per Unit — ML")
    if 'profit' not in models:
        st.warning("Model tidak bisa dilatih")
    else:
        pred_df = filtered_df[['Brand', 'Category', 'UnitBeli', 'AgingDays']].dropna().drop_duplicates().reset_index(drop=True)
        if pred_df.empty:
            st.warning("Tidak ada data")
        else:
            le_brand = encoders['profit']['brand']
            le_cat = encoders['profit']['category']
            def safe_transform(series, encoder):
                known = pd.Series(encoder.classes_)
                mask = series.isin(known)
                transformed = pd.Series(index=series.index, dtype=int)
                transformed[mask] = encoder.transform(series[mask])
                transformed[~mask] = -1
                return transformed
            X_pred = pred_df[['UnitBeli', 'AgingDays']].copy()
            X_pred['Brand_enc'] = safe_transform(pred_df['Brand'], le_brand)
            X_pred['Category_enc'] = safe_transform(pred_df['Category'], le_cat)
            valid_mask = (X_pred['Brand_enc'] != -1) & (X_pred['Category_enc'] != -1)
            profit_pred = [None] * len(X_pred)
            if valid_mask.any():
                pred_values = models['profit'].predict(X_pred[valid_mask])
                valid_positions = valid_mask[valid_mask].index.tolist()
                for i, pos in enumerate(valid_positions):
                    profit_pred[pos] = round(pred_values[i], 0)
            result = pred_df.copy()
            result['Prediksi Laba Bersih'] = profit_pred
            st.dataframe(result.style.format({'Prediksi Laba Bersih': 'Rp{:.0f}'}), use_container_width=True)

elif page == "🚨 Deteksi Anomali":
    st.title("🚨 Deteksi Anomali Transaksi — Isolation Forest")
    if 'anomaly' not in models:
        st.warning("Model tidak bisa dilatih")
    else:
        df_anom = filtered_df[['SalesDate', 'NoPol', 'Brand', 'UnitType', 'NetTradingProfit', 'UnitBeli', 'AgingDays']].dropna()
        if len(df_anom) < 10:
            st.warning("Data tidak cukup")
        else:
            X = df_anom[['NetTradingProfit', 'UnitBeli', 'AgingDays']]
            preds = models['anomaly'].predict(X)
            anomalies = df_anom[preds == -1]
            st.metric("Anomali Terdeteksi", f"{len(anomalies)} dari {len(df_anom)} transaksi")
            if not anomalies.empty:
                st.dataframe(anomalies[[
                    'SalesDate', 'NoPol', 'Brand', 'UnitType', 'NetTradingProfit', 'UnitBeli', 'AgingDays'
                ]].style.format({
                    'NetTradingProfit': 'Rp{:.0f}',
                    'UnitBeli': 'Rp{:.0f}'
                }), use_container_width=True)
            else:
                st.success("Tidak ada anomali terdeteksi")

elif page == "📥 Unduh Data":
    st.title("💾 Unduh Data")
    st.subheader("Data Mentah yang Difilter")
    st.dataframe(filtered_df, use_container_width=True)
    csv = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Unduh sebagai CSV",
        data=csv,
        file_name="penjualan_motor_filtered.csv",
        mime="text/csv"
    )
    st.subheader("Statistik Ringkasan")
    summary = pd.DataFrame({
        'Metric': ['Total Unit', 'Total Revenue', 'Total Profit', 'Rata-rata Margin', 'Rata-rata Aging'],
        'Nilai': [
            filtered_df.shape[0],
            f"Rp{filtered_df['PriceIncVAT'].sum():,.0f}",
            f"Rp{filtered_df['NetTradingProfit'].sum():,.0f}",
            f"{filtered_df['ProfitMargin'].mean():.2f}%",
            f"{filtered_df['AgingDays'].mean():.1f} hari"
        ]
    })
    st.table(summary)

# ============================================================== #
#                          FOOTER                               #
# ============================================================== #
st.sidebar.markdown("---")
st.sidebar.caption("© 2025 Dashboard Penjualan Motor")