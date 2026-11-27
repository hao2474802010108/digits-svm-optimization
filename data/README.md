# Nguồn dữ liệu

Chương trình gọi `sklearn.datasets.load_digits()`. Bộ dữ liệu đi kèm scikit-learn nên lệnh chạy thực nghiệm không cần tải thêm dữ liệu. Có 1.797 ảnh chữ số từ 0 đến 9, mỗi ảnh 8 × 8 pixel với các mức cường độ nguyên từ 0 đến 16.

Theo tài liệu scikit-learn, đây là bản sao phân vùng kiểm thử của bộ Optical Recognition of Handwritten Digits gốc tại UCI. Dự án chia lại **nội bộ** 1.797 ảnh thành 1.437 ảnh phát triển và 360 ảnh giữ lại để đánh giá. Tập kiểm thử nội bộ của dự án là một phần của bộ dữ liệu nạp được.

- E. Alpaydin và C. Kaynak (1998), *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository, giấy phép CC BY 4.0. [Dữ liệu gốc và trích dẫn](https://doi.org/10.24432/C50P49)
- [Tài liệu hàm load_digits của scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

Ảnh được biểu diễn bằng 64 đặc trưng. `StandardScaler` học thống kê riêng từ phần huấn luyện của mỗi fold. Khi huấn luyện lại, scaler học từ 1.437 ảnh phát triển. Repo chỉ lưu mã nạp dữ liệu, kết quả thực nghiệm và hình do chương trình tạo.
