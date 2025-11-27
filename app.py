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
        # Coba cari file data mentah dengan berbagai nama kemungkinan
        data_files = ["Databasebike.csv", "databasebike.csv", "bike_data.csv", "data.csv"]
        raw_data_path = None
        
        for file in data_files:
            if os.path.exists(file):
                raw_data_path = file
                break
        
        if raw_data_path is None:
            st.error("❌ File data mentah tidak ditemukan! Harap tempatkan file CSV di direktori yang sama dengan app.py")
            st.info("📁 File yang dicari: Databasebike.csv, databasebike.csv, bike_data.csv, atau data.csv")
            st.stop()
        
        try:
            df = pd.read_csv(raw_data_path, on_bad_lines="skip")
            df = df.iloc[:, :22]
        except Exception as e:
            st.error(f"❌ Error membaca file {raw_data_path}: {str(e)}")
            st.stop()
            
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
        try:
            df['PurchaseDate'] = pd.to_datetime(df['PurchaseDate'], format='%d-%b-%y', errors='coerce')
            df['SalesDate'] = pd.to_datetime(df['SalesDate'], format='%d-%b-%y', errors='coerce')
            
            # Validasi bahwa tanggal tidak kosong
            if df['PurchaseDate'].isna().all() or df['SalesDate'].isna().all():
                st.error("❌ Format tanggal tidak valid! Pastikan kolom tanggal menggunakan format DD-MMM-YY (contoh: 01-Jan-23)")
                st.stop()
                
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
            
            # Bersihkan kolom AgingSales yang mungkin mengandung spasi dan non-numeric
            if 'AgingSales' in df.columns:
                def clean_aging(x):
                    if pd.isna(x):
                        return 0
                    if isinstance(x, str):
                        cleaned = re.sub(r'[^\d]', '', x)
                        return int(cleaned) if cleaned else 0
                    return int(x)
                df['AgingSales'] = df['AgingSales'].apply(clean_aging)
                
            df['ProfitMargin'] = np.where(df['UnitBeli'] != 0, (df['NetTradingProfit'] / df['UnitBeli']) * 100, 0)
            df['SalesMonth'] = df['SalesDate'].dt.to_period('M')
            df['SalesMonthStr'] = df['SalesDate'].dt.strftime('%Y-%m')
            df['AgingDays'] = (df['SalesDate'] - df['PurchaseDate']).dt.days.fillna(0).astype(int)
            
            # Validasi data
            if df.empty:
                st.error("❌ Data kosong setelah proses pembersihan!")
                st.stop()
                
            df.to_csv("cleaned_bike_data.csv", index=False)
            st.success(f"✅ Berhasil memproses {len(df)} baris data dari {raw_data_path}")
            
        except Exception as e:
            st.error(f"❌ Error saat memproses data: {str(e)}")
            st.stop()
    else:
        try:
            df = pd.read_csv("cleaned_bike_data.csv")
            
            # Validasi struktur kolom
            required_columns = ['NoPol', 'Category', 'UnitType', 'PurchaseDate', 'SalesDate', 
                              'UnitBeli', 'PriceIncVAT', 'NetTradingProfit', 'Brand']
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                st.error(f"❌ Kolom yang diperlukan tidak ditemukan: {missing_columns}")
                st.info("💡 File cleaned_bike_data.csv mungkin dari versi lama. Coba hapus untuk memproses ulang data mentah")
                st.stop()
            
            df['SalesDate'] = pd.to_datetime(df['SalesDate'])
            df['PurchaseDate'] = pd.to_datetime(df['PurchaseDate'])
            df['SalesMonth'] = df['SalesDate'].dt.to_period('M')
            df['SalesMonthStr'] = df['SalesDate'].dt.strftime('%Y-%m')
            df['AgingDays'] = (df['SalesDate'] - df['PurchaseDate']).dt.days.fillna(0).astype(int)
            
            # Validasi data yang sudah ada
            if df.empty:
                st.error("❌ File cleaned_bike_data.csv kosong atau tidak valid!")
                st.stop()
                
            # Validasi bahwa ada data yang valid
            if df['SalesDate'].isna().all() or df['PurchaseDate'].isna().all():
                st.error("❌ Data tanggal tidak valid di file cleaned_bike_data.csv!")
                st.info("💡 Coba hapus file cleaned_bike_data.csv untuk memproses ulang data mentah")
                st.stop()
                
        except Exception as e:
            st.error(f"❌ Error membaca file cleaned_bike_data.csv: {str(e)}")
            st.info("💡 Coba hapus file cleaned_bike_data.csv untuk memproses ulang data mentah")
            st.stop()
    return df

df = load_and_clean()

# ============================================================== #
#                     MACHINE LEARNING MODELS                   #
# ============================================================== #
@st.cache_resource
def train_ml_models(df):
    models = {}
    encoders = {}
    
    if df.empty:
        st.warning("⚠️ Data kosong, tidak bisa melatih model ML")
        return models, encoders
    
    try:
        # --- AgingDays Regressor ---
        required_cols_aging = ['AgingDays', 'Brand', 'Category', 'UnitBeli']
        if all(col in df.columns for col in required_cols_aging):
            df_aging = df.dropna(subset=required_cols_aging)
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
                st.success("✅ Model Aging Days berhasil dilatih")
            else:
                st.warning("⚠️ Data tidak cukup untuk model Aging Days (minimal 11 baris)")
        else:
            missing_cols = [col for col in required_cols_aging if col not in df.columns]
            st.warning(f"⚠️ Kolom untuk model Aging Days tidak lengkap: {missing_cols}")
            
        # --- NetTradingProfit Regressor ---
        required_cols_profit = ['NetTradingProfit', 'Brand', 'Category', 'UnitBeli', 'AgingDays']
        if all(col in df.columns for col in required_cols_profit):
            df_profit = df.dropna(subset=required_cols_profit)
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
                st.success("✅ Model Profit berhasil dilatih")
            else:
                st.warning("⚠️ Data tidak cukup untuk model Profit (minimal 11 baris)")
        else:
            missing_cols = [col for col in required_cols_profit if col not in df.columns]
            st.warning(f"⚠️ Kolom untuk model Profit tidak lengkap: {missing_cols}")
            
        # --- Anomaly Detection ---
        required_cols_anomaly = ['NetTradingProfit', 'UnitBeli', 'AgingDays']
        if all(col in df.columns for col in required_cols_anomaly):
            df_anomaly = df[required_cols_anomaly].dropna()
            if len(df_anomaly) > 10:
                iso = IsolationForest(contamination=0.1, random_state=42)
                iso.fit(df_anomaly)
                models['anomaly'] = iso
                st.success("✅ Model Anomaly Detection berhasil dilatih")
            else:
                st.warning("⚠️ Data tidak cukup untuk model Anomaly Detection (minimal 11 baris)")
        else:
            missing_cols = [col for col in required_cols_anomaly if col not in df.columns]
            st.warning(f"⚠️ Kolom untuk model Anomaly Detection tidak lengkap: {missing_cols}")
            
    except Exception as e:
        st.error(f"❌ Error saat melatih model ML: {str(e)}")
        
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
st.sidebar.header("📊 Model Status")

# Tampilkan status model
model_status = []
if 'aging' in models:
    model_status.append("✅ Aging Days")
else:
    model_status.append("❌ Aging Days")
    
if 'profit' in models:
    model_status.append("✅ Profit")
else:
    model_status.append("❌ Profit")
    
if 'anomaly' in models:
    model_status.append("✅ Anomaly")
else:
    model_status.append("❌ Anomaly")

for status in model_status:
    st.sidebar.write(status)

st.sidebar.markdown("---")
st.sidebar.header("🔍 FilterWhere")

# Validasi bahwa df tidak kosong sebelum membuat filter
if df.empty:
    st.error("❌ Tidak ada data yang tersedia untuk difilter!")
    st.stop()

try:
    min_date = df['SalesDate'].min().date()
    max_date = df['SalesDate'].max().date()
    
    # Validasi rentang tanggal yang valid
    if min_date > max_date:
        st.error("❌ Rentang tanggal tidak valid!")
        st.stop()
    
    date_range = st.sidebar.date_input("Rentang Tanggal", [min_date, max_date], min_value=min_date, max_value=max_date)
    
    # Validasi bahwa date_range memiliki 2 nilai
    if len(date_range) != 2:
        st.error("❌ Pilih rentang tanggal yang valid!")
        st.stop()
    
    brands = st.sidebar.multiselect("Merek", sorted(df['Brand'].dropna().unique()), default=sorted(df['Brand'].dropna().unique()))
    categories = st.sidebar.multiselect("Sumber", sorted(df['Category'].dropna().unique()), default=sorted(df['Category'].dropna().unique()))

    filtered_df = df[
        (df['SalesDate'].dt.date >= date_range[0]) &
        (df['SalesDate'].dt.date <= date_range[1]) &
        (df['Brand'].isin(brands)) &
        (df['Category'].isin(categories))
    ]
    
    # Validasi hasil filter
    if filtered_df.empty:
        st.warning("⚠️ Tidak ada data yang cocok dengan filter yang dipilih.")
        
except Exception as e:
    st.error(f"❌ Error saat membuat filter: {str(e)}")
    st.stop()

# ============================================================== #
#                       HALAMAN-HALAMAN                         #
# ============================================================== #

if page == "🏠 Dashboard":
    st.title("📊 Dashboard Utama Penjualan Motor")
    
    if filtered_df.empty:
        st.warning("⚠️ Tidak ada data untuk ditampilkan di dashboard.")
    else:
        try:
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
                st.plotly_chart(fig, width='stretch')
            else:
                st.info("📊 Tidak ada data bulanan untuk ditampilkan.")
        except Exception as e:
            st.error(f"❌ Error menampilkan dashboard: {str(e)}")

elif page == "📦 Aging Inventory":
    st.title("⏳ Analisis Aging Inventory")
    if filtered_df.empty:
        st.warning("⚠️ Tidak ada data untuk analisis aging inventory.")
    else:
        try:
            if 'AgingDays' not in filtered_df.columns:
                st.error("❌ Kolom AgingDays tidak ditemukan!")
                st.stop()
                
            fig = px.histogram(filtered_df, x='AgingDays', nbins=30, title="Distribusi Aging Inventory")
            st.plotly_chart(fig, width='stretch')
            col1, col2, col3 = st.columns(3)
            col1.metric("Rata-rata", f"{filtered_df['AgingDays'].mean():.1f} hari")
            col2.metric("Median", f"{filtered_df['AgingDays'].median():.0f} hari")
            col3.metric("Maksimum", f"{filtered_df['AgingDays'].max():.0f} hari")
            slow_moving = filtered_df[filtered_df['AgingDays'] > 30].sort_values('AgingDays', ascending=False)
            if not slow_moving.empty:
                st.subheader("Unit dengan Aging > 30 Hari")
                st.dataframe(slow_moving[['NoPol', 'Brand', 'UnitType', 'AgingDays', 'NetTradingProfit']].head(10), width='stretch')
            else:
                st.info("✅ Tidak ada unit dengan aging > 30 hari.")
        except Exception as e:
            st.error(f"❌ Error menampilkan analisis aging: {str(e)}")

elif page == "📈 ROI per Merek":
    st.title("📊 ROI per Merek")
    if filtered_df.empty:
        st.warning("⚠️ Tidak ada data untuk analisis ROI per merek.")
    else:
        try:
            # Validasi kolom yang diperlukan
            required_cols = ['Brand', 'NetTradingProfit', 'UnitBeli']
            missing_cols = [col for col in required_cols if col not in filtered_df.columns]
            if missing_cols:
                st.error(f"❌ Kolom yang diperlukan tidak ditemukan: {missing_cols}")
                st.stop()
                
            roi_brand = filtered_df.groupby('Brand').agg(
                total_profit=('NetTradingProfit', 'sum'),
                total_cost=('UnitBeli', 'sum')
            ).reset_index()
            roi_brand['ROI (%)'] = np.where(roi_brand['total_cost'] > 0, (roi_brand['total_profit'] / roi_brand['total_cost']) * 100, 0)
            if not roi_brand.empty:
                fig = px.bar(roi_brand, x='Brand', y='ROI (%)', color='ROI (%)', color_continuous_scale='RdYlGn')
                st.plotly_chart(fig, width='stretch')
                st.dataframe(roi_brand[['Brand', 'total_cost', 'total_profit', 'ROI (%)']].style.format({
                    'total_cost': 'Rp{:.0f}',
                    'total_profit': 'Rp{:.0f}',
                    'ROI (%)': '{:.2f}%'
                }), width='stretch')
            else:
                st.info("📊 Tidak ada data ROI untuk ditampilkan.")
        except Exception as e:
            st.error(f"❌ Error menampilkan analisis ROI: {str(e)}")

elif page == "📊 Analisis Unit Type":
    st.title("🔍 Analisis per Jenis Motor")
    if filtered_df.empty:
        st.warning("⚠️ Tidak ada data untuk analisis unit type.")
    else:
        try:
            # Validasi kolom yang diperlukan
            required_cols = ['UnitType', 'NetTradingProfit']
            missing_cols = [col for col in required_cols if col not in filtered_df.columns]
            if missing_cols:
                st.error(f"❌ Kolom yang diperlukan tidak ditemukan: {missing_cols}")
                st.stop()
                
            unit_perf = filtered_df.groupby('UnitType').agg(
                unit_sold=('NetTradingProfit', 'count'),
                total_profit=('NetTradingProfit', 'sum'),
                avg_profit=('NetTradingProfit', 'mean')
            ).sort_values('total_profit', ascending=False)
            
            if not unit_perf.empty:
                st.subheader("Top 10 Unit: Total Profit")
                st.bar_chart(unit_perf['total_profit'].head(10))
                st.subheader("Detail")
                st.dataframe(unit_perf.style.format({
                    'avg_profit': 'Rp{:.0f}',
                    'total_profit': 'Rp{:.0f}'
                }), width='stretch')
            else:
                st.info("📊 Tidak ada data unit type untuk ditampilkan.")
        except Exception as e:
            st.error(f"❌ Error menampilkan analisis unit type: {str(e)}")

elif page == "⚠️ Profit Negatif":
    st.title("🚨 Transaksi dengan Profit Negatif")
    if filtered_df.empty:
        st.warning("⚠️ Tidak ada data untuk analisis profit negatif.")
    else:
        try:
            # Validasi kolom yang diperlukan
            required_cols = ['NetTradingProfit']
            missing_cols = [col for col in required_cols if col not in filtered_df.columns]
            if missing_cols:
                st.error(f"❌ Kolom yang diperlukan tidak ditemukan: {missing_cols}")
                st.stop()
                
            loss_df = filtered_df[filtered_df['NetTradingProfit'] < 0].sort_values('NetTradingProfit')
            if not loss_df.empty:
                st.metric("Jumlah Rugi", f"{loss_df.shape[0]} unit")
                st.metric("Total Kerugian", f"Rp{loss_df['NetTradingProfit'].sum():,.0f}")
                
                # Pilih kolom yang ada
                display_cols = []
                available_cols = ['SalesDate', 'NoPol', 'Brand', 'UnitType', 'Category',
                                'UnitBeli', 'PriceIncVAT', 'NetTradingProfit', 'AgingDays']
                for col in available_cols:
                    if col in loss_df.columns:
                        display_cols.append(col)
                
                st.dataframe(loss_df[display_cols].style.format({
                    'UnitBeli': 'Rp{:.0f}',
                    'PriceIncVAT': 'Rp{:.0f}',
                    'NetTradingProfit': 'Rp{:.0f}'
                }), width='stretch')
            else:
                st.success("✅ Tidak ada transaksi dengan profit negatif pada filter saat ini.")
        except Exception as e:
            st.error(f"❌ Error menampilkan analisis profit negatif: {str(e)}")

elif page == "🔍 Prediksi Penjualan":
    st.title("🔮 Prediksi Penjualan Bulanan")
    if filtered_df.empty:
        st.warning("⚠️ Tidak ada data untuk prediksi penjualan.")
    else:
        try:
            # Validasi kolom yang diperlukan
            if 'SalesMonthStr' not in filtered_df.columns:
                st.error("❌ Kolom SalesMonthStr tidak ditemukan!")
                st.stop()
                
            monthly_sales = filtered_df.groupby('SalesMonthStr').size().reset_index(name='Units')
            monthly_sales['SalesMonthStr'] = pd.to_datetime(monthly_sales['SalesMonthStr'])
            
            if len(monthly_sales) < 3:
                st.warning("⚠️ Data tidak cukup untuk prediksi (minimal 3 bulan)")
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
                    st.plotly_chart(fig, width='stretch')
                    st.dataframe(forecast_df.style.format({'Prediksi Unit': '{:.0f}'}), width='stretch')
                except Exception as e:
                    st.error(f"❌ Tidak bisa memprediksi: {str(e)}")
        except Exception as e:
            st.error(f"❌ Error memproses data prediksi: {str(e)}")

elif page == "⏱️ Prediksi Waktu Penjualan":
    st.title("⏱️ Prediksi Lama Penjualan (Aging Days) — ML")
    if filtered_df.empty:
        st.warning("⚠️ Tidak ada data untuk prediksi waktu penjualan.")
    elif 'aging' not in models:
        st.warning("⚠️ Model tidak bisa dilatih: data tidak cukup")
    else:
        try:
            # Validasi kolom yang diperlukan
            required_cols = ['Brand', 'Category', 'UnitBeli']
            missing_cols = [col for col in required_cols if col not in filtered_df.columns]
            if missing_cols:
                st.error(f"❌ Kolom yang diperlukan tidak ditemukan: {missing_cols}")
                st.stop()
                
            pred_df = filtered_df[['Brand', 'Category', 'UnitBeli']].dropna().drop_duplicates().reset_index(drop=True)
            if pred_df.empty:
                st.warning("⚠️ Tidak ada data untuk diprediksi")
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
                st.dataframe(result, width='stretch')
        except Exception as e:
            st.error(f"❌ Error dalam prediksi aging: {str(e)}")

elif page == "💰 Prediksi Laba Bersih":
    st.title("💰 Prediksi Laba Bersih per Unit — ML")
    if filtered_df.empty:
        st.warning("⚠️ Tidak ada data untuk prediksi laba bersih.")
    elif 'profit' not in models:
        st.warning("⚠️ Model tidak bisa dilatih")
    else:
        try:
            # Validasi kolom yang diperlukan
            required_cols = ['Brand', 'Category', 'UnitBeli', 'AgingDays']
            missing_cols = [col for col in required_cols if col not in filtered_df.columns]
            if missing_cols:
                st.error(f"❌ Kolom yang diperlukan tidak ditemukan: {missing_cols}")
                st.stop()
                
            pred_df = filtered_df[['Brand', 'Category', 'UnitBeli', 'AgingDays']].dropna().drop_duplicates().reset_index(drop=True)
            if pred_df.empty:
                st.warning("⚠️ Tidak ada data")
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
                st.dataframe(result.style.format({'Prediksi Laba Bersih': 'Rp{:.0f}'}), width='stretch')
        except Exception as e:
            st.error(f"❌ Error dalam prediksi laba bersih: {str(e)}")

elif page == "🚨 Deteksi Anomali":
    st.title("🚨 Deteksi Anomali Transaksi — Isolation Forest")
    if filtered_df.empty:
        st.warning("⚠️ Tidak ada data untuk deteksi anomali.")
    elif 'anomaly' not in models:
        st.warning("⚠️ Model tidak bisa dilatih")
    else:
        try:
            # Validasi kolom yang diperlukan
            required_cols = ['SalesDate', 'NoPol', 'Brand', 'UnitType', 'NetTradingProfit', 'UnitBeli', 'AgingDays']
            missing_cols = [col for col in required_cols if col not in filtered_df.columns]
            if missing_cols:
                st.error(f"❌ Kolom yang diperlukan tidak ditemukan: {missing_cols}")
                st.stop()
                
            df_anom = filtered_df[required_cols].dropna()
            if len(df_anom) < 10:
                st.warning("⚠️ Data tidak cukup untuk deteksi anomali (minimal 10 transaksi)")
            else:
                X = df_anom[['NetTradingProfit', 'UnitBeli', 'AgingDays']]
                preds = models['anomaly'].predict(X)
                anomalies = df_anom[preds == -1]
                st.metric("Anomali Terdeteksi", f"{len(anomalies)} dari {len(df_anom)} transaksi")
                if not anomalies.empty:
                    st.dataframe(anomalies[required_cols].style.format({
                        'NetTradingProfit': 'Rp{:.0f}',
                        'UnitBeli': 'Rp{:.0f}'
                    }), width='stretch')
                else:
                    st.success("✅ Tidak ada anomali terdeteksi")
        except Exception as e:
            st.error(f"❌ Error dalam deteksi anomali: {str(e)}")

elif page == "📥 Unduh Data":
    st.title("💾 Unduh Data")
    if filtered_df.empty:
        st.warning("⚠️ Tidak ada data untuk diunduh.")
    else:
        try:
            st.subheader("Data Mentah yang Difilter")
            st.dataframe(filtered_df, width='stretch')
            
            csv = filtered_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Unduh sebagai CSV",
                data=csv,
                file_name="penjualan_motor_filtered.csv",
                mime="text/csv"
            )
            
            st.subheader("Statistik Ringkasan")
            
            # Validasi kolom untuk statistik
            stats_data = []
            stats_data.append(['Total Unit', filtered_df.shape[0]])
            
            if 'PriceIncVAT' in filtered_df.columns:
                stats_data.append(['Total Revenue', f"Rp{filtered_df['PriceIncVAT'].sum():,.0f}"])
            else:
                stats_data.append(['Total Revenue', "N/A"])
                
            if 'NetTradingProfit' in filtered_df.columns:
                stats_data.append(['Total Profit', f"Rp{filtered_df['NetTradingProfit'].sum():,.0f}"])
            else:
                stats_data.append(['Total Profit', "N/A"])
                
            if 'ProfitMargin' in filtered_df.columns:
                stats_data.append(['Rata-rata Margin', f"{filtered_df['ProfitMargin'].mean():.2f}%"])
            else:
                stats_data.append(['Rata-rata Margin', "N/A"])
                
            if 'AgingDays' in filtered_df.columns:
                stats_data.append(['Rata-rata Aging', f"{filtered_df['AgingDays'].mean():.1f} hari"])
            else:
                stats_data.append(['Rata-rata Aging', "N/A"])
            
            summary = pd.DataFrame(stats_data, columns=['Metric', 'Nilai'])
            st.table(summary)
            
        except Exception as e:
            st.error(f"❌ Error menyiapkan data unduhan: {str(e)}")

# ============================================================== #
#                          FOOTER                               #
# ============================================================== #
st.sidebar.markdown("---")
st.sidebar.caption("© 2025 Dashboard Penjualan Motor")