# CS232 - HT2: Tìm ảnh phương tiện cùng loại trong điều kiện thiếu sáng

Thành viên: Nguyễn Đức Minh - 24521063, Nguyễn Anh Nguyên - 24521185

Video demo: demo_video.mp4 (2 phút 45 giây, có phụ đề)


## Bài toán

Cho một ảnh phương tiện chụp trong điều kiện thiếu sáng, hệ thống tìm 5 ảnh cùng loại
phương tiện trong một kho 50 ảnh.

Nhu cầu thực tế: tra cứu kho ảnh chụp ban đêm theo loại phương tiện (ví dụ tìm các ảnh có
xe máy giống ảnh mẫu), khi màu sắc trong ảnh bị ánh đèn làm sai lệch.

Tiêu chí tương tự: cùng loại phương tiện (xe đạp, thuyền, xe buýt, ô tô, xe máy),
không xét màu sắc, góc chụp hay ánh sáng.

Câu hỏi so sánh: trong ảnh tối, màu chủ yếu đến từ ánh đèn chứ không phải từ đối tượng.
Histogram màu hay embedding CLIP tìm đúng loại phương tiện tốt hơn?


## Dữ liệu

Nguồn: ExDark - Loh, Y. P., & Chan, C. S. (2019). Getting to know low-light images with
the Exclusively Dark dataset. Computer Vision and Image Understanding, 178, 30-42.
Link tải: https://www.kaggle.com/datasets/washingtongold/exdark-dataset

    images/            50 ảnh tìm kiếm, 5 lớp x 10 ảnh, ID dạng bus_03
    queries/           10 ảnh truy vấn, 5 lớp x 2 ảnh, nằm ngoài tập tìm kiếm
    sources.csv        tên file gốc của từng ảnh
    ground_truth.csv   ảnh đúng của từng truy vấn (các ảnh cùng lớp), ghi trước khi chạy


## Phương pháp

Histogram màu: tỉ lệ pixel theo ô màu HSV 8x4x4 (128 chiều), so khớp bằng histogram intersection.

CLIP embedding: vector nội dung ảnh 512 chiều (CLIP ViT-B/32), so khớp bằng cosine similarity.

Nếu ảnh truy vấn trùng một ảnh trong tập tìm kiếm (cùng mã MD5 của file), ảnh đó bị loại
khỏi kết quả. 10 truy vấn của bộ đánh giá nằm ngoài tập tìm kiếm; phần loại trừ này dùng
khi demo bằng một ảnh lấy từ images/.


## Cách chạy

    pip install -r requirements.txt     # torch, transformers, pillow, numpy

Ảnh và truy vấn đã có sẵn (đã đặt ID), nên chỉ cần:

    python core.py            # chạy 10 truy vấn với 2 phương pháp, ghi results.md
    python app.py             # demo web tại http://localhost:8000

Lần chạy đầu tải mô hình openai/clip-vit-base-patch32 từ HuggingFace (khoảng 600 MB).

Tạo lại dữ liệu từ ExDark (chỉ làm một lần): chép ảnh đã chọn vào images/<Lớp>/ và
queries/<Lớp>/ rồi chạy `python core.py prepare` để đặt ID, tạo sources.csv và
ground_truth.csv. Nếu dữ liệu đã prepare rồi, lệnh này dừng và không ghi đè hai file CSV.

Đóng gói bài nộp: `python core.py zip` tạo CS232_HT2.zip gồm mã nguồn, 50 ảnh, 10 truy vấn,
bảng kết quả và video demo.


## Kết quả

Hit@5 là số truy vấn có ít nhất một ảnh đúng trong 5 kết quả đầu, trên 10 truy vấn.
Bảng chi tiết: results.md

                     Hit@5    Số ảnh đúng trong top 5
    Histogram màu:   8/10     16/50
    CLIP embedding:  10/10    41/50
    Chọn ngẫu nhiên: ~6.9/10  ~10/50  (kỳ vọng)

Mỗi truy vấn có 10/50 ảnh đúng, nên chọn ngẫu nhiên 5 ảnh đã có khoảng 69% khả năng
trúng ít nhất một ảnh (1 - C(40,5)/C(50,5)) và trung bình đúng 1 ảnh mỗi truy vấn.
Vì vậy bảng ghi thêm số ảnh đúng trong top 5: histogram (16/50) chỉ nhỉnh hơn ngẫu nhiên
(10/50), còn CLIP (41/50) vượt xa.


## Nhận xét - trường hợp xử lý chưa tốt

**Histogram màu - q01 (xe đạp) và q03 (thuyền): 0/5 ảnh đúng.**
Top 5 của q01 là motorbike_07, bus_10, motorbike_09, car_07, bus_08, không có xe đạp nào.
Ảnh ExDark rất tối, màu nhìn thấy chủ yếu đến từ đèn đường, đèn xe, biển hiệu. Histogram chỉ
so phân bố màu nên chọn các cảnh có tông màu và độ tối gần giống, bất kể trong ảnh là vật gì.
Trên cả bộ truy vấn, histogram đúng 16/50 ảnh, nhỉnh hơn chọn ngẫu nhiên (10/50) không nhiều.

**CLIP - q08 (ô tô): 3/5 ảnh đúng, motorbike_06 và motorbike_02 (xe máy) đứng thứ 2 và 3.**
q08 là một chiếc ô tô cổ chụp cận; hai ảnh xe máy cũng là xe chụp cận, nhiều chi tiết kim loại
sáng trên nền tối, giống bố cục ảnh truy vấn. Có thể do CLIP mã hoá cả phong cách và bố cục
ảnh, nên gom các ảnh xe chụp cận lại với nhau dù khác loại xe. Tương tự, q07 (ô tô in bóng
trên nền trời chạng vạng) ra motorbike_04 (xe máy in bóng trên nền trời chạng vạng). Riêng
q10 (xe máy) ra car_10 vì ảnh truy vấn có cả ô tô, mà ExDark chỉ ghi một lớp cho mỗi ảnh.

Hướng cải thiện: cắt vùng phương tiện bằng bộ phát hiện đối tượng trước khi tính embedding,
hoặc dùng nhãn bounding box của ExDark để chỉ chọn ảnh có một loại xe.
