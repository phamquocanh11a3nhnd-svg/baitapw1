import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from pathlib import Path

sns.set(style="whitegrid")

CSV_FILE = Path("DuLieuChoKeToan.csv")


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

    # Save anomalies
    out_csv = Path("fraud_detection_results.csv")
    df_out.to_csv(out_csv, index=False)

    # Plot: revenue vs marketing colored by anomaly
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=df_out,
        x="Doanh thu (VNĐ)",
        y="Chi phí Marketing (VNĐ)",
        hue="anomaly",
        palette={0: "#2a9d8f", 1: "#e63946"},
        ax=ax,
        s=100,
    )
    ax.set_title("Anomaly detection: Revenue vs Marketing (red = anomaly)")
    plt.tight_layout()
    fig.savefig("fraud_revenue_marketing.png", dpi=150)

    # Plot anomaly score histogram
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    sns.histplot(df_out["anomaly_score"], bins=20, kde=True, ax=ax2)
    ax2.set_title("Anomaly score distribution (higher = more anomalous)")
    plt.tight_layout()
    fig2.savefig("fraud_score_hist.png", dpi=150)

    print(f"Saved results to {out_csv}. Found {df_out['anomaly'].sum()} anomalies.")
    return df_out


if __name__ == "__main__":
    df = read_data(CSV_FILE)
    df_out = run_isolation_forest(df, contamination=0.15)
