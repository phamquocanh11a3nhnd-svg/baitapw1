import re

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

sns.set(style="whitegrid", palette="muted", font_scale=1.1)

CSV_FILE = "DuLieuChoKeToan.csv"


def read_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, skiprows=2, encoding="utf-8", dtype=str)
    except UnicodeDecodeError:
        df = pd.read_csv(path, skiprows=2, encoding="cp1258", dtype=str)
    df.columns = [col.strip() for col in df.columns]
    expected = ["Tháng", "Năm", "Doanh thu (VNĐ)", "Chi phí hoạt động (VNĐ)", "Chi phí lương (VNĐ)", "Lợi nhuận (VNĐ)", "Khách hàng mới"]
    if len(df.columns) >= len(expected):
        df = df.iloc[:, : len(expected)]
        df.columns = expected

    numeric_cols = ["Doanh thu (VNĐ)", "Chi phí hoạt động (VNĐ)", "Chi phí lương (VNĐ)", "Lợi nhuận (VNĐ)", "Khách hàng mới"]
    for col in numeric_cols:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(r"[^\d-]", "", regex=True)
            .replace("", "0")
            .astype(float)
        )

    df = df[df["Tháng"].str.contains(r"Tháng", na=False)].copy()
    df["Tháng số"] = df["Tháng"].str.extract(r"(\d+)").astype(int)
    df["Tỷ lệ lợi nhuận"] = df["Lợi nhuận (VNĐ)"] / df["Doanh thu (VNĐ)"]
    return df


def plot_trends(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    df = df.sort_values("Tháng số")

    ax.plot(df["Tháng số"], df["Doanh thu (VNĐ)"], marker="o", label="Doanh thu")
    ax.plot(df["Tháng số"], df["Chi phí hoạt động (VNĐ)"], marker="o", label="Chi phí hoạt động")
    ax.plot(df["Tháng số"], df["Chi phí lương (VNĐ)"], marker="o", label="Chi phí lương")
    ax.plot(df["Tháng số"], df["Lợi nhuận (VNĐ)"], marker="o", label="Lợi nhuận")

    ax.set_title("Xu hướng doanh thu, chi phí và lợi nhuận theo tháng")
    ax.set_xlabel("Tháng")
    ax.set_ylabel("Giá trị (VNĐ)")
    ax.set_xticks(df["Tháng số"])
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig("trend_plot.png", dpi=150)


def plot_customers(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x="Tháng số", y="Khách hàng mới", data=df, ax=ax, color="#4c72b0")
    ax.set_title("Số khách hàng mới theo tháng")
    ax.set_xlabel("Tháng")
    ax.set_ylabel("Khách hàng mới")
    plt.tight_layout()
    plt.savefig("customers_plot.png", dpi=150)


def plot_profit_margin(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(x="Tháng số", y="Tỷ lệ lợi nhuận", data=df, marker="o", ax=ax)
    ax.set_title("Tỷ lệ lợi nhuận so với doanh thu theo tháng")
    ax.set_xlabel("Tháng")
    ax.set_ylabel("Tỷ lệ lợi nhuận")
    ax.set_ylim(0, df["Tỷ lệ lợi nhuận"].max() * 1.2)
    plt.tight_layout()
    plt.savefig("profit_margin_plot.png", dpi=150)


def plot_totals(df: pd.DataFrame) -> None:
    totals = {
        "Doanh thu": df["Doanh thu (VNĐ)"].sum(),
        "Chi phí hoạt động": df["Chi phí hoạt động (VNĐ)"].sum(),
        "Chi phí lương": df["Chi phí lương (VNĐ)"].sum(),
        "Lợi nhuận": df["Lợi nhuận (VNĐ)"].sum(),
    }
    fig, ax = plt.subplots(figsize=(10, 5))
    keys = list(totals.keys())
    values = list(totals.values())
    sns.barplot(x=keys, y=values, ax=ax)
    ax.set_title("Tổng giá trị năm 2025")
    ax.set_ylabel("Giá trị (VNĐ)")
    ax.set_xticklabels(keys, rotation=15)
    plt.tight_layout()
    plt.savefig("annual_totals_plot.png", dpi=150)


def main() -> None:
    df = read_data(CSV_FILE)
    print("Loaded data successfully.")
    plot_trends(df)
    plot_customers(df)
    plot_profit_margin(df)
    plot_totals(df)
    print("Saved charts: trend_plot.png, customers_plot.png, profit_margin_plot.png, annual_totals_plot.png")


if __name__ == "__main__":
    main()
