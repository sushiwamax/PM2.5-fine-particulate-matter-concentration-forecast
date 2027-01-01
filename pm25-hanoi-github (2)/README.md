# Dự báo PM2.5 tại Hà Nội

Demo Streamlit dự báo PM2.5 trước 1, 6, 24 giờ bằng Ridge, Random Forest và XGBoost.

## Cấu trúc
- `app.py`: giao diện Streamlit
- `features.py`: tạo đặc trưng
- `evaluate.py`: đánh giá 3 seed (42, 123, 2026), ghi `results.csv` và lưu mô hình vào `models/`
- `hanoi_air_quality_weather_hourly.csv`: dữ liệu theo giờ, 08/2025 - 07/2026

## Cài đặt và chạy
```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
python evaluate.py
```

## Dữ liệu trực tiếp (tùy chọn)
Sao chép `.streamlit/secrets.toml.example` thành `.streamlit/secrets.toml` rồi điền API key OpenAQ và mã cảm biến. Không đưa file này lên GitHub.

## Nguồn dữ liệu
- Chất lượng không khí: [OpenAQ](https://openaq.org) (TODO: tên và mã trạm)
- Thời tiết: [Open-Meteo](https://open-meteo.com)

## Cách chia dữ liệu
Theo thời gian: 70% huấn luyện, 15% validation, 15% test.

## Giới hạn
Dữ liệu một năm của một trạm. Các mức cảnh báo dựa trên thang EPA cho trung bình 24 giờ, ở đây chỉ để tham khảo. Không dùng để cảnh báo sức khỏe.

## Kết quả và trọng số
Xem `results.csv`. Thư mục `models/` (khoảng 100 MB) được tạo khi chạy `python evaluate.py` và không nằm trong repo.
