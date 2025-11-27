# 📊 Dashboard Penjualan Motor

Dashboard analytics untuk data penjualan motor dengan fitur Machine Learning prediksi dan deteksi anomali.

## 🚀 Fitur Utama

### 📈 Analisis Bisnis
- **Dashboard Utama**: KPI overview dengan revenue, profit, dan margin trends
- **Aging Inventory**: Analisis waktu penjualan dan identifikasi slow-moving units
- **ROI per Merek**: Perbandingan return on investment antar brand
- **Analisis Unit Type**: Performa penjualan per tipe motor
- **Profit Negatif**: Identifikasi transaksi yang merugikan

### 🤖 Machine Learning
- **Prediksi Penjualan**: Forecasting 3 bulan ke depan dengan Holt-Winters
- **Prediksi Waktu Penjualan**: ML model untuk estimasi aging days
- **Prediksi Laba Bersih**: ML model untuk estimasi profit per unit
- **Deteksi Anomali**: Isolation Forest untuk identifikasi transaksi tidak normal

### 💾 Data Management
- **Filter Dinamis**: Filter berdasarkan tanggal, merek, dan kategori
- **Export Data**: Download data yang sudah difilter dalam format CSV
- **Auto-cleaning**: Proses ETL otomatis dari data mentah

## 🛠️ Tech Stack

- **Frontend**: Streamlit dengan tema kustom
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly (interactive charts)
- **Machine Learning**: 
  - scikit-learn (RandomForest, IsolationForest, LabelEncoder)
  - Statsmodels (Holt-Winters forecasting)
- **Analytics**: SciPy

## 📁 Struktur File

```
├── app.py                 # Aplikasi utama Streamlit
├── config.toml            # Konfigurasi tema
├── requirements.txt        # Dependencies Python
├── cleaned_bike_data.csv   # Data yang sudah diproses
└── README.md             # Dokumentasi proyek
```

## 🚀 Instalasi & Running

### Prerequisites
- Python 3.8+
- pip

### Setup
1. Clone repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running
```bash
streamlit run app.py
```

## 📊 Data Requirements

### Input Data
Aplikasi mencari file data mentah dengan nama:
- `Databasebike.csv` (prioritas)
- `databasebike.csv`
- `bike_data.csv`
- `data.csv`

### Format Data
File CSV harus memiliki kolom:
- `NoPol`: Nomor polisi kendaraan
- `Category`: Kategori sumber
- `UnitType`: Tipe motor
- `PurchaseDate`: Tanggal pembelian (format DD-MMM-YY)
- `SalesDate`: Tanggal penjualan (format DD-MMM-YY)
- `UnitBeli`: Harga beli
- `PriceIncVAT`: Harga jual termasuk PPN
- `GrossProfit`: Profit kotor
- `NetTradingProfit`: Profit bersih

### Data Processing
Aplikasi akan otomatis:
1. Membersihkan data mentah
2. Mengkonversi format tanggal
2. Normalisasi nama brand
3. Menghitung profit margin dan aging days
4. Menyimpan hasil ke `cleaned_bike_data.csv`

## 🎯 Penggunaan

### Navigation
Gunakan sidebar untuk navigasi antar halaman:
- 🏠 Dashboard: Overview KPI dan trends
- 📦 Aging Inventory: Analisis waktu penjualan
- 📈 ROI per Merek: Perbandingan ROI
- 📊 Analisis Unit Type: Performa per tipe
- ⚠️ Profit Negatif: Transaksi rugi
- 🔍 Prediksi Penjualan: Forecasting
- ⏱️ Prediksi Waktu Penjualan: Estimasi aging
- 💰 Prediksi Laba Bersih: Estimasi profit
- 🚨 Deteksi Anomali: Identifikasi outlier
- 📥 Unduh Data: Export data

### Filters
Di sidebar tersedia filter:
- **Rentang Tanggal**: Pilih periode analisis
- **Merek**: Filter berdasarkan brand motor
- **Sumber**: Filter berdasarkan kategori

## 🤖 Model Machine Learning

### Training Requirements
- **Aging Days Model**: Minimal 11 baris data
- **Profit Model**: Minimal 11 baris data  
- **Anomaly Detection**: Minimal 11 baris data

### Model Status
Status model ditampilkan di sidebar:
- ✅ Hijau: Model berhasil dilatih
- ❌ Merah: Model tidak bisa dilatih (data tidak cukup)

## 🔧 Troubleshooting

### Common Issues
1. **File data tidak ditemukan**: Pastikan file CSV ada di direktori yang sama
2. **Format tanggal salah**: Gunakan format DD-MMM-YY (contoh: 01-Jan-23)
3. **Model tidak bisa dilatih**: Pastikan ada minimal 11 baris data yang valid
4. **Data kosong setelah filter**: Coba perluas rentang tanggal atau kurangi filter

### Error Messages
- **❌ Error**: Ada masalah teknis yang perlu diperbaiki
- **⚠️ Warning**: Informasi penting tapi aplikasi tetap bisa jalan
- **✅ Success**: Operasi berhasil

## 📝 Changelog

### v2.0 (Current)
- ✅ Enhanced error handling dan validation
- ✅ Fixed deprecated `use_container_width` parameter
- ✅ Improved data cleaning process
- ✅ Added model status indicator
- ✅ Better user feedback and warnings
- ✅ Robust ML model training with validation

### v1.0 (Original)
- Dashboard analytics basic
- Machine learning models
- Data filtering and export

## 🤝 Contributing

1. Fork repository
2. Create feature branch
3. Commit changes
4. Push to branch
5. Create Pull Request

## 📄 License

This project is licensed under the MIT License.

## 📞 Support

Untuk pertanyaan atau issue:
- Check troubleshooting section
- Verify data format requirements
- Ensure all dependencies are installed