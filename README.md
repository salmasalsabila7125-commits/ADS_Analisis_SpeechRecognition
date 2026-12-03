# Acoustic Predictive Maintenance — Streamlit Dashboard

## Struktur repository
```text
repository/
├── app.py
├── requirements.txt
└── results/
    ├── testing_anomaly_results.csv
    ├── dashboard_summary.csv
    ├── automatic_insights.csv
    ├── section00_manifest.csv
    └── (file CSV tambahan dari notebook, jika ada)
```

## Langkah pemasangan
1. Jalankan notebook `Kelompok10_Acoustic_Predictive_Maintenance_Final_Insights.ipynb` di Google Colab sampai cell terakhir.
2. Unduh ZIP `acoustic_dashboard_results.zip` yang dibuat notebook.
3. Ekstrak ZIP di komputer.
4. Di GitHub, buka repository yang digunakan oleh Streamlit.
5. Upload `app.py`, `requirements.txt`, dan folder `results/` beserta file CSV hasil ekstraksi.
6. Commit perubahan.
7. Di Streamlit Community Cloud, pilih **New app** (atau buka app yang sudah ada), hubungkan repository tersebut, pilih branch yang digunakan, dan isi Main file path dengan `app.py`.
8. Deploy. Jika aplikasi lama sudah terhubung ke repository yang sama, cukup commit file yang diperbarui; Streamlit biasanya akan melakukan redeploy otomatis.

## Catatan
- Dashboard membaca file hasil analisis yang sudah tersedia di repository; pengunjung tidak perlu mengunggah dataset atau menjalankan analisis.
- Saat hasil analisis diperbarui, ganti isi folder `results/` dengan hasil ZIP terbaru dan commit perubahan.
- Jangan unggah dataset audio mentah berukuran besar ke repository GitHub. Unggah hanya file hasil CSV yang dibutuhkan dashboard.
