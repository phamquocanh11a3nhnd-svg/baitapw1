import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import PolynomialFeatures

sns.set(style="whitegrid", palette="muted", font_scale=1.0)

CSV_FILE = Path("DuLieuChoKeToan.csv")


def read_data(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, skiprows=2, encoding="utf-8", dtype=str)
    except UnicodeDecodeError:
        df = pd.read_csv(path, skiprows=2, encoding="cp1258", dtype=str)

    df.columns = [col.strip() for col in df.columns]
    expected = [
        "Tháng",
        "Năm",
        "Doanh thu (VNĐ)",
        "Chi phí hoạt động (VNĐ)",
        "Chi phí lương (VNĐ)",
        "Lợi nhuận (VNĐ)",
        "Khách hàng mới",
    ]

    if len(df.columns) >= len(expected):
        df = df.iloc[:, : len(expected)]
        df.columns = expected

    numeric_cols = [
        "Doanh thu (VNĐ)",
        "Chi phí hoạt động (VNĐ)",
        "Chi phí lương (VNĐ)",
        "Lợi nhuận (VNĐ)",
        "Khách hàng mới",
    ]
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
    df = df.sort_values("Tháng số").reset_index(drop=True)

    # Tạo cột Chi phí Marketing giả lập từ Chi phí hoạt động nếu dữ liệu gốc không có.
    if "Chi phí Marketing (VNĐ)" not in df.columns:
        df["Chi phí Marketing (VNĐ)"] = df["Chi phí hoạt động (VNĐ)"] * 0.35
        df["Chi phí Marketing (VNĐ)"] += np.random.normal(0, 20000000, size=len(df))
        df["Chi phí Marketing (VNĐ)"] = df["Chi phí Marketing (VNĐ)"].clip(lower=0)

    return df


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return math.sqrt(mean_squared_error(y_true, y_pred))


def fit_linear_1d(x: np.ndarray, y: np.ndarray):
    model = LinearRegression()
    model.fit(x.reshape(-1, 1), y)
    y_pred = model.predict(x.reshape(-1, 1))
    return model, y_pred


def fit_linear_multi(x: np.ndarray, y: np.ndarray):
    model = LinearRegression()
    model.fit(x, y)
    return model, model.predict(x)


def fit_polynomial(x: np.ndarray, y: np.ndarray, degree: int):
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    x_poly = poly.fit_transform(x)
    model = LinearRegression()
    model.fit(x_poly, y)
    return model, poly, model.predict(x_poly)


def plot_1d_fit(x, y, y_pred, xlabel: str, title: str, filename: str):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(x, y, label="Actual", color="#2a9d8f")
    ax.plot(x, y_pred, label="Fit", color="#e76f51", linewidth=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Lợi nhuận (VNĐ)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(filename, dpi=150)


def plot_3d_scatter(x1, x2, y, model, filename: str):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(x1, x2, y, color="#2a9d8f", label="Actual")

    X_grid = np.linspace(x1.min(), x1.max(), 20)
    Y_grid = np.linspace(x2.min(), x2.max(), 20)
    X_grid, Y_grid = np.meshgrid(X_grid, Y_grid)
    Z_grid = model.predict(np.column_stack([X_grid.ravel(), Y_grid.ravel()])).reshape(X_grid.shape)

    ax.plot_surface(X_grid, Y_grid, Z_grid, alpha=0.4, cmap="viridis")
    ax.set_title("Lợi nhuận theo Doanh thu và Chi phí Marketing")
    ax.set_xlabel("Doanh thu (VNĐ)")
    ax.set_ylabel("Chi phí Marketing (VNĐ)")
    ax.set_zlabel("Lợi nhuận (VNĐ)")
    plt.tight_layout()
    fig.savefig(filename, dpi=150)


def compare_degrees(x: np.ndarray, y: np.ndarray):
    results = {}
    for degree in [1, 2]:
        model, poly, y_pred = fit_polynomial(x, y, degree=degree)
        results[degree] = {
            "model": model,
            "poly": poly,
            "y_pred": y_pred,
            "rmse": rmse(y, y_pred),
        }
    return results


def synthetic_data_timing(n_features: int, n_rows: int = 10000):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(n_rows, n_features))
    true_w = rng.uniform(-2, 2, size=n_features)
    y = X.dot(true_w) + rng.normal(scale=0.5, size=n_rows)

    start = time.perf_counter()
    model = LinearRegression()
    model.fit(X, y)
    end = time.perf_counter()
    return end - start


def newton_method(X: np.ndarray, y: np.ndarray, iterations: int = 5):
    """Newton's method for least-squares regression.

    For the squared error loss J(w) = 1/2 ||Xw - y||^2,
    the gradient is grad = X^T (Xw - y),
    and the Hessian is H = X^T X.

    Newton update:
      w := w - H^{-1} grad

    For linear least squares, a single Newton update solves the normal equations
    when H is constant. Here we iterate to demonstrate the update path.
    """
    n, d = X.shape
    w = np.zeros(d)
    XTX = X.T.dot(X)
    XTy = X.T.dot(y)
    costs = []
    weights = []

    for i in range(iterations):
        y_pred = X.dot(w)
        cost = mean_squared_error(y, y_pred) / 2
        grad = XTX.dot(w) - XTy
        try:
            w -= np.linalg.solve(XTX, grad)
        except np.linalg.LinAlgError:
            w -= np.linalg.pinv(XTX).dot(grad)
        costs.append(cost)
        weights.append(w.copy())

    return np.array(weights), np.array(costs)


def gradient_descent(X: np.ndarray, y: np.ndarray, lr: float = 1e-7, iterations: int = 1000):
    """Gradient Descent for least-squares regression.

    For the same loss J(w) = 1/(2n) ||Xw - y||^2,
    the gradient is grad = (1/n) X^T (Xw - y).
    The update rule is:
      w := w - alpha * grad

    With a suitable learning rate alpha, this iteratively reduces the cost.
    """
    n, d = X.shape
    w = np.zeros(d)
    costs = []
    weights = []

    for i in range(iterations):
        y_pred = X.dot(w)
        error = y_pred - y
        grad = X.T.dot(error) / n
        w -= lr * grad
        cost = mean_squared_error(y, y_pred) / 2
        costs.append(cost)
        weights.append(w.copy())

    return np.array(weights), np.array(costs)


def plot_newton_path(weights, costs, filename: str):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].plot(costs, marker="o")
    ax[0].set_title("Cost per Newton iteration")
    ax[0].set_xlabel("Iteration")
    ax[0].set_ylabel("MSE/2")

    ax[1].plot(weights[:, 0], label="w0")
    if weights.shape[1] > 1:
        ax[1].plot(weights[:, 1], label="w1")
    ax[1].set_title("Weights path")
    ax[1].set_xlabel("Iteration")
    ax[1].legend()
    plt.tight_layout()
    fig.savefig(filename, dpi=150)


def main():
    df = read_data(CSV_FILE)
    y = df["Lợi nhuận (VNĐ)"].values
    x_revenue = df["Doanh thu (VNĐ)"].values
    x_marketing = df["Chi phí Marketing (VNĐ)"].values
    x_salary = df["Chi phí lương (VNĐ)"].values

    print("1. RMSE for y = a*x + b with Profit ~ Revenue")
    model_rev, y_pred_rev = fit_linear_1d(x_revenue, y)
    rmse_rev = rmse(y, y_pred_rev)
    print("  a =", model_rev.coef_[0])
    print("  b =", model_rev.intercept_)
    print("  RMSE =", rmse_rev)
    plot_1d_fit(
        x_revenue,
        y,
        y_pred_rev,
        xlabel="Doanh thu (VNĐ)",
        title="Profit ~ Revenue (Degree 1)",
        filename="profit_vs_revenue_linear.png",
    )

    print("\n2. Multivariate linear regression: Profit ~ Revenue + Marketing cost")
    X_multi = np.column_stack([x_revenue, x_marketing])
    model_multi, y_pred_multi = fit_linear_multi(X_multi, y)
    print("  Coefficients:", model_multi.coef_)
    print("  Intercept:", model_multi.intercept_)
    print("  RMSE:", rmse(y, y_pred_multi))
    plot_3d_scatter(x_revenue, x_marketing, y, model_multi, "profit_vs_revenue_marketing_3d.png")

    print("\n3. Compare polynomial degree 1 and 2 for Revenue + Marketing cost")
    X_degree = X_multi
    degree_results = compare_degrees(X_degree, y)
    for degree, result in degree_results.items():
        print(f"  Degree {degree} RMSE = {result['rmse']}")

    print("\n4. Large synthetic dataset timing")
    for n_features in [10, 100, 1000]:
        elapsed = synthetic_data_timing(n_features)
        print(f"  {n_features} features, 10000 rows: {elapsed:.4f} seconds")

    print("\n5. Newton method demonstration for Revenue -> Profit")
    revenue_billion = x_revenue / 1e9
    profit_billion = y / 1e9
    X_newton = np.column_stack([np.ones(len(revenue_billion)), revenue_billion])
    w_path, cost_path = newton_method(X_newton, profit_billion, iterations=5)
    plot_newton_path(w_path, cost_path, "newton_path.png")
    print("  Newton path saved to newton_path.png")

    print("\n5b. Gradient Descent demonstration for Revenue -> Profit")
    gd_weights, gd_costs = gradient_descent(X_newton, profit_billion, lr=1e-3, iterations=1000)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(gd_costs)
    ax.set_title("Gradient Descent cost path")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("MSE/2")
    plt.tight_layout()
    fig.savefig("gd_cost_path.png", dpi=150)
    print("  Gradient descent cost path saved to gd_cost_path.png")

    print("\nSaved charts and finished calculations.")


if __name__ == "__main__":
    main()
