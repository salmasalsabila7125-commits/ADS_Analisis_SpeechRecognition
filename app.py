import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="Acoustic Predictive Maintenance",
    page_icon="🔊",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).parent
DATA = ROOT / "results"

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {
    background: #f5f8fc; border: 1px solid #e5ebf2;
    padding: 14px 16px; border-radius: 12px;
}
div[data-testid="stMetric"] label {color: #52657a;}
h1, h2, h3 {letter-spacing: -0.02em;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def read_csv(filename):
    return pd.read_csv(DATA / filename)

def fmt_metric(value, digits=3):
    try:
        if pd.isna(value):
            return "—"
        return f"{float(value):.{digits}f}"
    except Exception:
        return "—"

st.title("🔊 Acoustic Predictive Maintenance")
st.caption("MIMII DG · Fan · Section 00 · Isolation Forest · Source-to-Target Evaluation")

required_files = [
    "testing_anomaly_results.csv",
    "dashboard_summary.csv",
    "automatic_insights.csv",
    "section00_manifest.csv",
]
missing_files = [f for f in required_files if not (DATA / f).exists()]

if missing_files:
    st.warning("Hasil analisis belum lengkap. Dashboard belum dapat menampilkan hasil.")
    st.markdown("**File yang belum ditemukan di folder `results/`:**")
    for f in missing_files:
        st.write(f"- `{f}`")
    st.info(
        "Jalankan notebook Final Insights sampai cell terakhir di Google Colab. "
        "Ekstrak `acoustic_dashboard_results.zip`, lalu unggah seluruh file hasilnya "
        "ke folder `results/` pada repository GitHub ini."
    )
    st.stop()

df = read_csv("testing_anomaly_results.csv")
summary = read_csv("dashboard_summary.csv").iloc[0]
insights = read_csv("automatic_insights.csv")
manifest = read_csv("section00_manifest.csv")

# Standardisasi tipe kolom yang digunakan dashboard
for col in ["label", "prediction"]:
    df[col] = df[col].astype(str).str.lower().str.strip()
df["anomaly_score"] = pd.to_numeric(df["anomaly_score"], errors="coerce")
df = df.dropna(subset=["anomaly_score"]).copy()

if not {"label", "prediction", "anomaly_score"}.issubset(df.columns):
    st.error("Struktur testing_anomaly_results.csv tidak sesuai dengan output notebook.")
    st.stop()

# Sidebar: hanya filter tampilan
st.sidebar.header("Dashboard filters")
available_labels = sorted(df["label"].dropna().unique().tolist())
selected_labels = st.sidebar.multiselect(
    "Kondisi aktual", available_labels, default=available_labels
)
view = df[df["label"].isin(selected_labels)].copy()
st.sidebar.divider()
st.sidebar.caption("Dataset: MIMII DG")
st.sidebar.caption("Mesin: Fan")
st.sidebar.caption("Bagian: section_00")
st.sidebar.caption("Evaluasi: source_train → target_test")

st.subheader("01 · Machine overview")
n_total = len(view)
n_normal = int((view["label"] == "normal").sum())
n_abnormal = int((view["label"] == "abnormal").sum())
n_pred_abnormal = int((view["prediction"] == "abnormal").sum())
alarm_rate = 100 * n_pred_abnormal / n_total if n_total else 0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total rekaman", f"{n_total:,}")
k2.metric("Aktual normal", f"{n_normal:,}")
k3.metric("Aktual abnormal", f"{n_abnormal:,}")
k4.metric("Prediksi abnormal", f"{n_pred_abnormal:,}", f"{alarm_rate:.1f}% dari tampilan")

st.caption("Proporsi prediksi abnormal bukan persentase kerusakan mesin.")

st.divider()
st.subheader("02 · Model performance")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Accuracy", fmt_metric(summary.get("accuracy")))
m2.metric("Precision", fmt_metric(summary.get("precision")))
m3.metric("Recall", fmt_metric(summary.get("recall")))
m4.metric("F1-score", fmt_metric(summary.get("f1")))
m5.metric("ROC-AUC", fmt_metric(summary.get("roc_auc")))

left, right = st.columns([1, 1.25])
with left:
    st.markdown("**Confusion matrix**")
    cm = pd.DataFrame(
        [[int(summary.get("true_normal", 0)), int(summary.get("false_alarm", 0))],
         [int(summary.get("missed_anomaly", 0)), int(summary.get("detected_anomaly", 0))]],
        index=["Aktual normal", "Aktual abnormal"],
        columns=["Prediksi normal", "Prediksi abnormal"]
    )
    fig_cm = px.imshow(
        cm, text_auto=True, aspect="auto", color_continuous_scale="Blues",
        labels={"x": "Prediksi model", "y": "Kondisi aktual", "color": "Jumlah"}
    )
    fig_cm.update_layout(margin=dict(l=10, r=10, t=20, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig_cm, use_container_width=True)
with right:
    st.markdown("**Distribusi anomaly score**")
    fig_hist = px.histogram(
        view, x="anomaly_score", color="label", nbins=35, barmode="overlay",
        opacity=0.68, color_discrete_map={"normal": "#2586b8", "abnormal": "#e8793e"},
        labels={"anomaly_score": "Anomaly score", "label": "Kondisi aktual"}
    )
    fig_hist.update_layout(legend_title_text="Kondisi aktual", margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_hist, use_container_width=True)

st.divider()
st.subheader("03 · Automatic insight")
st.caption("Interpretasi berikut dihitung oleh notebook dari hasil pengujian, bukan diisi manual di dashboard.")
for _, row in insights.iterrows():
    with st.container(border=True):
        st.markdown(f"**{row['pertanyaan']}**")
        st.write(row["hasil"])

st.divider()
st.subheader("04 · Acoustic feature analysis")
candidate_features = [
    c for c in df.columns
    if c in ["RMS_mean", "ZCR_mean", "Centroid_mean", "Bandwidth_mean",
             "Rolloff_mean", "Flatness_mean"]
    or c.startswith("MFCC") or c.startswith("Mel_")
]
if candidate_features:
    selected_feature = st.selectbox("Pilih fitur akustik", candidate_features)
    fig_box = px.box(
        view, x="label", y=selected_feature, color="label", points="outliers",
        color_discrete_map={"normal": "#2586b8", "abnormal": "#e8793e"},
        labels={"label": "Kondisi aktual", selected_feature: selected_feature}
    )
    st.plotly_chart(fig_box, use_container_width=True)
else:
    st.info("Kolom fitur akustik tidak ditemukan pada file hasil uji. Bagian ini dilewati.")

# Tampilkan tabel Cohen's d jika kolom feature hasil ekspor tersedia di summary.
top_feature = summary.get("top_differentiating_feature", "Tidak tersedia")
top_effect = summary.get("top_feature_cohens_d", np.nan)
if pd.notna(top_feature) and str(top_feature) != "Tidak tersedia":
    st.info(
        f"Fitur dengan perbedaan terstandarisasi terbesar: **{top_feature}** "
        f"(Cohen's d = {fmt_metric(top_effect)}). Ini menunjukkan besarnya perbedaan "
        "rata-rata fitur antar kelas, bukan penyebab kerusakan."
    )

st.divider()
st.subheader("05 · Anomaly ranking")
top_n = st.slider("Jumlah rekaman yang ditampilkan", 5, 30, 10)
file_col = "file" if "file" in view.columns else None
sort_cols = ["anomaly_score"]
top = view.sort_values(sort_cols, ascending=False).head(top_n).copy()
if file_col is None:
    top.insert(0, "Rekaman", [f"Rekaman {i+1}" for i in range(len(top))])
    file_col = "Rekaman"
display_cols = [file_col, "label", "prediction", "anomaly_score"]
st.dataframe(
    top[display_cols].rename(columns={
        file_col: "Nama rekaman", "label": "Kondisi aktual",
        "prediction": "Prediksi model", "anomaly_score": "Anomaly score"
    }).reset_index(drop=True),
    use_container_width=True, hide_index=True
)

with st.expander("Lihat komposisi dataset"):
    if {"split", "label", "domain"}.issubset(manifest.columns):
        composition = (
            manifest.groupby(["split", "label", "domain"])
            .size().reset_index(name="Jumlah rekaman")
        )
        st.dataframe(composition, use_container_width=True, hide_index=True)
    else:
        st.dataframe(manifest.head(30), use_container_width=True, hide_index=True)

with st.expander("Metodologi dan batasan"):
    st.markdown("""
    - Data yang ditampilkan adalah subset **MIMII DG Fan, section_00**.
    - Model Isolation Forest dilatih pada rekaman normal domain **source_train** dan diuji pada **target_test**.
    - Label aktual digunakan untuk evaluasi, bukan sebagai target pelatihan model.
    - Anomaly score menunjukkan tingkat penyimpangan dari pola normal yang dipelajari model.
    - Anomaly score bukan persentase kerusakan, diagnosis komponen yang rusak, atau estimasi remaining useful life.
    - Hasil metrik berlaku pada data uji dan sampel yang diproses dalam notebook.
    """)

st.caption("Acoustic Predictive Maintenance · Group 10 · ADS Week 13")
