# Khoa Học Dữ Liệu và AI cho Kế Toán

Đây là đồ án bài tập năm nhất ngành kế toán, bao gồm:

- `analyze_ke_toan.py`: phân tích dữ liệu CSV, vẽ biểu đồ
- `regression_analysis.py`: hồi quy tuyến tính, RMSE, Newton, Gradient Descent, dữ liệu giả lập lớn
- `environment.yml`: cấu hình môi trường Anaconda
- `.gitignore`: loại trừ `.venv`, ảnh, và file tạm

## Tạo môi trường conda

Mở Anaconda Prompt hoặc terminal, chạy:

```powershell
conda env create -f environment.yml
conda activate khoa_hoc_du_lieu_va_ai
```

Nếu cần cập nhật môi trường:

```powershell
conda env update -f environment.yml --prune
```

## Chạy mã

```powershell
python regression_analysis.py
```

Kết quả sẽ tạo các file ảnh:
- `profit_vs_revenue_linear.png`
- `profit_vs_revenue_marketing_3d.png`
- `newton_path.png`
- `gd_cost_path.png`

## Git & GitHub

Nếu bạn đã cài Git, trong thư mục này:

```powershell
git init
git add .
git commit -m "Add data analysis and regression code"
```

Để đẩy lên GitHub, tạo repo mới trên GitHub và sau đó:

```powershell
git remote add origin https://github.com/<username>/<repo>.git
git branch -M main
git push -u origin main
```

Nếu có GitHub CLI (`gh`):

```powershell
gh auth login
gh repo create <repo> --public --source . --remote origin
git push -u origin main
```

## Lưu ý

- Hiện tại terminal trong workspace chưa có `conda`, `git`, hoặc `gh` nên tôi chưa thể tự động tạo môi trường hoặc đẩy code lên GitHub.
- Bạn có thể cài Anaconda và Git rồi chạy các lệnh trên.
