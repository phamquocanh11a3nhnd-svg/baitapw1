import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from io import BytesIO

sns.set(style="whitegrid")

DATA_PATH = Path("DuLieuChoKeToan.csv")

st.set_page_config(page_title="Fraud Detection Demo", layout="wide")

st.title("Fraud Detection Demo — Doanh thu / Chi phí / Lợi nhuận / Khách hàng")

@st.cache_data
def read_data(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, skiprows=2, encoding="utf-8", dtype=str)
    except Exception:
        df = pd.read_csv(path, skiprows=2, encoding="cp1258", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    expected = ["Tháng", "Năm", "Doanh thu (VNĐ)", "Chi phí hoạt động (VNĐ)", "Chi phí lương (VNĐ)", "Lợi nhuận (VNĐ)", "Khách hàng mới"]
    if len(df.columns) >= len(expected):
        df = df.iloc[:, :len(expected)]
        df.columns = expected

    numeric_cols = ["Doanh thu (VNĐ)", "Chi phí hoạt động (VNĐ)", "Chi phí lương (VNĐ)", "Lợi nhuận (VNĐ)", "Khách hàng mới"]
    for col in numeric_cols:
        df[col] = (
            df[col].astype(str).str.replace(r"[^\d-]", "", regex=True).replace("", "0").astype(float)
        )
    df = df[df["Tháng"].str.contains("Tháng", na=False)].copy()
    df["Tháng số"] = df["Tháng"].str.extract(r"(\d+)").astype(int)
    df = df.sort_values("Tháng số").reset_index(drop=True)

    if "Chi phí Marketing (VNĐ)" not in df.columns:
        df["Chi phí Marketing (VNĐ)"] = df["Chi phí hoạt động (VNĐ)"] * 0.35 + np.random.normal(0, 20000000, size=len(df))
        df["Chi phí Marketing (VNĐ)"] = df["Chi phí Marketing (VNĐ)"].clip(lower=0)

    return df


def run_isolation_forest(df: pd.DataFrame, contamination: float = 0.1):
    features = ["Doanh thu (VNĐ)", "Chi phí Marketing (VNĐ)", "Chi phí lương (VNĐ)", "Lợi nhuận (VNĐ)"]
    X = df[features].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    iso = IsolationForest(n_estimators=100, contamination=contamination, random_state=42)
    iso.fit(Xs)
    scores = iso.decision_function(Xs)
    preds = iso.predict(Xs)  # -1 anomaly, 1 normal

    df_out = df.copy()
    df_out["anomaly_score"] = -scores  # higher -> more anomalous
    df_out["anomaly"] = (preds == -1).astype(int)
    return df_out


# Load data
if not DATA_PATH.exists():
    st.error(f"File not found: {DATA_PATH}. Hãy đặt file dữ liệu vào cùng thư mục.")
    st.stop()

with st.spinner("Đang đọc dữ liệu..."):
    df = read_data(DATA_PATH)

# Simulate gender split from "Khách hàng mới" (if not already present)
if "Khách hàng nam" not in df.columns or "Khách hàng nữ" not in df.columns:
    # Create a reproducible split
    rng = np.random.default_rng(42)
    male_share = st.sidebar.slider("Tỉ lệ nam trong khách hàng mới", 0.0, 1.0, 0.5, 0.01)
    df["Khách hàng nam"] = (df["Khách hàng mới"] * male_share).round().astype(int)
    df["Khách hàng nữ"] = (df["Khách hàng mới"] - df["Khách hàng nam"]).astype(int)

st.sidebar.header("Phát hiện gian lận")
contamination = st.sidebar.slider("Contamination (tỉ lệ bất thường)", 0.01, 0.5, 0.15, 0.01)
run_button = st.sidebar.button("Chạy phát hiện")

st.subheader("Dữ liệu (một vài dòng)")
st.dataframe(df.head(20))

st.subheader("Thống kê tổng quát")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Tổng doanh thu (VNĐ)", f"{int(df['Doanh thu (VNĐ)'].sum()):,}")
col2.metric("Tổng lợi nhuận (VNĐ)", f"{int(df['Lợi nhuận (VNĐ)'].sum()):,}")
col3.metric("Tổng chi phí marketing (VNĐ)", f"{int(df['Chi phí Marketing (VNĐ)'].sum()):,}")
col4.metric("Tổng khách hàng mới", f"{int(df['Khách hàng mới'].sum()):,}")

# Basic charts
st.subheader("Biểu đồ thời gian")
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df['Tháng số'], df['Doanh thu (VNĐ)'], marker='o', label='Doanh thu')
ax.plot(df['Tháng số'], df['Lợi nhuận (VNĐ)'], marker='o', label='Lợi nhuận')
ax.set_xlabel('Tháng')
ax.set_ylabel('VNĐ')
ax.legend()
st.pyplot(fig)

fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.bar(df['Tháng số'] - 0.2, df['Khách hàng nam'], width=0.4, label='Nam')
ax2.bar(df['Tháng số'] + 0.2, df['Khách hàng nữ'], width=0.4, label='Nữ')
ax2.set_xlabel('Tháng')
ax2.set_ylabel('Số lượng')
ax2.legend()
st.pyplot(fig2)

# Run detection when requested
if run_button:
    with st.spinner("Đang chạy Isolation Forest..."):
        df_out = run_isolation_forest(df, contamination=contamination)

    n_anom = int(df_out['anomaly'].sum())
    st.success(f"Hoàn thành — phát hiện {n_anom} bản ghi bất thường.")

    st.subheader("Các bản ghi được đánh dấu là bất thường")
    st.dataframe(df_out[df_out['anomaly'] == 1])

    st.subheader("Phân bố điểm bất thường")
    fig3, ax3 = plt.subplots(figsize=(8, 4))
    sns.histplot(df_out['anomaly_score'], bins=20, kde=True, ax=ax3)
    st.pyplot(fig3)

    st.subheader("Doanh thu vs Chi phí Marketing (màu đỏ = bất thường)")
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=df_out, x='Doanh thu (VNĐ)', y='Chi phí Marketing (VNĐ)', hue='anomaly', palette={0:'#2a9d8f',1:'#e63946'}, ax=ax4, s=100)
    st.pyplot(fig4)

    # Download results
    csv_bytes = df_out.to_csv(index=False).encode('utf-8')
    st.download_button(label='Tải kết quả (CSV)', data=csv_bytes, file_name='fraud_detection_results_streamlit.csv', mime='text/csv')

    # Quick textual analysis
    st.subheader('Nhận xét nhanh')
    st.write('- Mô hình Isolation Forest phát hiện các điểm bất thường dựa trên doanh thu, chi phí marketing, chi phí lương và lợi nhuận.')
    st.write('- Kiểm tra chi tiết các bản ghi bất thường để xác nhận có phải gian lận hay do lỗi dữ liệu.')
    st.write('- Gợi ý tiếp theo: bổ sung biến như nguồn giao dịch, ID khách hàng, hoặc kiểm toán thủ công những bản ghi đó.')

else:
    st.info('Nhấn "Chạy phát hiện" trong thanh bên để bắt đầu phân tích gian lận.')
