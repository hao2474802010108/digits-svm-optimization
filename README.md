# Tối ưu siêu tham số SVM RBF trên bộ dữ liệu Digits

So sánh Grid Search và Random Search khi chọn siêu tham số cho SVM RBF trên Digits, với giới hạn về tỷ lệ vector hỗ trợ.

## Problem

Chọn cấu hình phân loại chữ số từ 0 đến 9 cho ảnh 8 × 8. Câu hỏi thực nghiệm là phương pháp nào tìm được cấu hình có độ chính xác kiểm định chéo cao hơn trong 40 lượt thử khi giới hạn số vector hỗ trợ.

## Optimization Formulation

| Thành phần | Định nghĩa |
| --- | --- |
| Biến quyết định | `x = (C, gamma, class_weight)`. `C` trong [0,1; 100], `gamma` trong [0,0001; 0,1], `class_weight` là `None` hoặc `balanced`. |
| Hàm mục tiêu | `f(x) = (acc₁(x) + … + acc₅(x)) / 5`. Tối đa hóa `f(x)` trên 5 fold của tập phát triển. |
| Ràng buộc | Trong mỗi fold, số vector hỗ trợ chia cho số mẫu huấn luyện của fold phải ≤ 65%. Kiểm tra lại ngưỡng này khi fit trên toàn bộ tập phát triển. |
| Ngân sách | 40 cấu hình mỗi phương pháp tìm kiếm chính; 5 fold cố định, dùng chung tất cả cấu hình. |
| Phá hòa | Ưu tiên tỷ lệ vector hỗ trợ trung bình thấp hơn, rồi đến cấu hình được đánh giá sớm hơn. |

Ngưỡng 65% là giả định của bài thực nghiệm để kiểm soát độ phức tạp biểu diễn của mô hình. Tỷ lệ vector hỗ trợ đo được trực tiếp từ SVC và là một chỉ dấu cho lượng tính toán dự đoán của kernel RBF.

## Dataset

Digits có 1.797 mẫu và 10 lớp. Chia phân tầng thành 1.437 mẫu phát triển và 360 mẫu kiểm thử nội bộ với seed 42. Tập phát triển dùng kiểm định chéo 5 fold phân tầng. [Nguồn dữ liệu, giấy phép và cách nạp](data/README.md)

![Luồng phát triển và nhánh kiểm thử giữ riêng đến khi chọn cấu hình](figures/pipeline_svm.png)

## Method

- **Baseline mặc định** dùng `C=1`, `gamma="scale"`, `class_weight=None`. Fit và tính điểm trên cùng 5 fold.
- **Grid Search** duyệt 5 giá trị `C` × 4 giá trị `gamma` × 2 chế độ trọng số lớp. Hai trục số được trải đều theo thang log.
- **Random Search** lấy mẫu trên cùng miền, dùng phân phối đều trong không gian log cho `C`, `gamma` và chọn đồng xác suất chế độ trọng số lớp. Seed 42 là lần chạy chính. Seed 7 và 2026 dùng để kiểm tra độ ổn định.

Mỗi lần fit dùng một `Pipeline(StandardScaler, SVC)`. Chọn cấu hình bằng kết quả CV và kiểm tra ràng buộc khi fit lại trên tập phát triển. Mở tập kiểm thử nội bộ sau khi chốt lựa chọn, rồi báo accuracy và macro F1. [Tài liệu SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html) · [Tài liệu về pipeline và rò rỉ dữ liệu](https://scikit-learn.org/stable/common_pitfalls.html)

## Key Results

| Phương pháp | Khả thi qua CV | Accuracy CV | Accuracy kiểm thử | Macro F1 kiểm thử | Vector hỗ trợ khi fit lại | Thời gian đánh giá CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline mặc định | 1/1 | 98,12% | 97,50% | 97,48% | 746 / 1.437 (51,91%) | 0,53 s |
| Grid Search | 16/40 | 98,19% | 98,06% | 98,04% | 665 / 1.437 (46,28%) | 32,32 s |
| Random Search, seed 42 | 20/40 | **98,33%** | **98,06%** | **98,04%** | **580 / 1.437 (40,36%)** | 29,94 s |

**Chọn Random Search, lượt 27** với `C=4.578658`, `gamma=0.004760159` và `class_weight="balanced"`. Cấu hình đạt accuracy CV cao nhất trong các phương pháp chính và có tỷ lệ vector hỗ trợ tối đa qua 5 fold là **45,65%**, dưới ngưỡng 65%.

Sau khi chốt cấu hình, Random Search phân loại đúng **353/360** mẫu giữ lại, tăng **0,56 điểm phần trăm** so với baseline và giảm **166 vector hỗ trợ**. Grid Search cũng đúng 353/360 mẫu. Điểm CV tốt nhất của Random Search qua ba seed là **98,24% ± 0,09 điểm phần trăm** (trung bình ± độ lệch chuẩn quần thể).

![Độ chính xác CV tốt nhất trong các lượt khả thi theo ngân sách tìm kiếm](figures/convergence.png)

![Accuracy CV và tỷ lệ vector hỗ trợ lớn nhất qua các fold](figures/tradeoff.png)

[Ma trận nhầm lẫn kiểm thử](figures/confusion_matrix.png) · [Tóm tắt thực nghiệm JSON](results/summary.json) · [Lịch sử 161 lượt thử CSV](results/trials.csv) · [Dự đoán trên 360 mẫu giữ lại](results/test_predictions.csv)

## How to Run

Mở terminal trong thư mục repo. Thực nghiệm đã chạy với Python 3.13.15. Đọc [notebook chạy và phân tích thực nghiệm](notebooks/Toi_uu_SVM_Digits.ipynb) để xem giao thức, kết quả, biểu đồ và cách kiểm chứng.

### Chạy từ Python

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/run_experiment.py
```

Trên macOS/Linux, dùng `.venv/bin/python` cho hai lệnh cuối. Các lệnh trên cài thư viện vào môi trường riêng và chạy lại toàn bộ thí nghiệm.

### Mở notebook

Sau khi tạo môi trường `.venv`, cài thêm môi trường notebook và mở đúng tệp.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv\Scripts\jupyter-lab.exe notebooks/Toi_uu_SVM_Digits.ipynb
```

Trên macOS/Linux, dùng `.venv/bin/python` và `.venv/bin/jupyter-lab`. Chọn kernel Python của `.venv`. Notebook có thể đọc log đi kèm và chạy lại thực nghiệm từ source; xem biến cấu hình ở đầu notebook. Thời gian đo thay đổi theo máy và tải hệ thống.

### Đối chiếu ba ảnh minh chứng

```powershell
.\.venv\Scripts\python.exe -X utf8 tools/check_experiment.py baseline
.\.venv\Scripts\python.exe -X utf8 tools/check_experiment.py search
.\.venv\Scripts\python.exe -X utf8 tools/check_experiment.py test
```

Kiểm tra baseline và cấu hình cuối bằng cách fit lại. Lệnh `search` tính lại thứ hạng từ log từng fold. Xem [phụ lục ảnh và giải thích](report/Phu_luc_minh_chung_SVM.pdf).

## Repository Structure

| Mục | Nội dung |
| --- | --- |
| `notebooks/` | Notebook cho thực nghiệm, kiểm tra kết quả và demo. |
| `src/` | Pipeline, hai phương pháp tìm kiếm và chương trình chạy thực nghiệm. |
| `tools/` | Các lệnh kiểm chứng baseline, tìm kiếm và kiểm thử. |
| `data/README.md` | Nguồn, giấy phép và cách nạp Digits. |
| `results/` | Lịch sử từng lượt thử, kết quả tổng hợp và dự đoán kiểm thử. |
| `figures/` | Diễn biến tìm kiếm, đánh đổi và ma trận nhầm lẫn. |
| `report/` | Báo cáo, phiếu đăng ký đề tài và tài liệu tóm tắt bảo vệ. |
| `requirements*.txt` | Phiên bản thư viện thực nghiệm và môi trường notebook. |

## Limitations

- Thực nghiệm dùng một cách chia cố định trên bộ ảnh 8 × 8. Kết quả chỉ mô tả tập dữ liệu này và giao thức đã chọn.
- Tỷ lệ vector hỗ trợ là chỉ dấu độ phức tạp. Độ trễ triển khai còn phụ thuộc thiết bị, kích thước lô và phần mềm.
- Accuracy CV của cấu hình chiến thắng đã tham gia vào việc chọn cấu hình. Dùng kết quả holdout để mô tả khả năng khái quát trong lần chia này. Thời gian đo có thể thay đổi theo máy và tải hệ thống.

## Kế hoạch checkpoint

| Tuần | Nội dung theo đề bài |
| --- | --- |
| 1 | Đăng ký đề, mô hình hóa, chọn dữ liệu, tạo repo và thiết kế thực nghiệm. |
| 2 | Hoàn thiện tiền xử lý, chạy baseline và chốt môi trường. |
| 3 | Cài hai cách tìm kiếm, lưu log và kiểm tra nghiệm khả thi. |
| 4 | Phân tích độ ổn định, thời gian, bảng và đồ thị. |
| 5 | Chốt cấu hình, rà soát báo cáo, chuẩn bị demo và bảo vệ. |

Quy trình bắt đầu bằng nạp Digits và chia tập phân tầng, sau đó chạy CV, kiểm tra ràng buộc, chọn cấu hình, fit lại và đánh giá holdout.

## Nộp và bảo vệ

- Khi đưa repo lên GitHub, có thể dùng tên `digits-svm-optimization`, mô tả tiếng Anh `Constrained hyperparameter search for an RBF SVM on handwritten digits` và 5 topics `optimization`, `svm`, `hyperparameter-tuning`, `scikit-learn`, `digits-classification`.
- Bổ sung URL GitHub công khai vào báo cáo và tài liệu bảo vệ trước khi nộp trên LMS. Git trong bản nguồn ghi các mốc tạo sản phẩm trong phiên làm việc này. Đối chiếu yêu cầu checkpoint với lịch lớp.
- Demo trong 5–7 phút. Dành khoảng 1 phút giới thiệu `x`, mục tiêu và giới hạn 65%; 1 phút giải thích chia dữ liệu và cách chạy; 2 phút đọc đồ thị best-so-far và đồ thị đánh đổi; 1–2 phút trình bày cấu hình được chọn, điểm giữ lại và giới hạn của kết luận. Dùng kết quả đã lưu để minh họa khi chương trình đang chạy.

## AI assistance / Công cụ hỗ trợ

OpenAI Codex hỗ trợ thiết kế thí nghiệm, viết mã và notebook, chạy thực nghiệm, đối chiếu log và soạn tài liệu. Số liệu được lấy từ lần chạy Python và kiểm tra lại bằng lệnh đối chiếu. Khi tự kiểm chứng trước lúc nộp, sinh viên có thể chạy notebook, giải thích cách giữ tập test riêng và đối chiếu vì sao cấu hình lượt 27 được chọn. Ghi lại những bước sinh viên thực sự thực hiện vào báo cáo trước khi nộp.
