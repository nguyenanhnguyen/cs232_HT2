# Kết quả 10 truy vấn

Ảnh đúng của mỗi truy vấn là 10 ảnh cùng lớp, ghi trong ground_truth.csv trước khi chạy. ID in đậm là kết quả đúng. Hit = có ít nhất một ảnh đúng trong top 5.

| Truy vấn | Lớp | Ảnh đúng | Histogram màu: top 5 | Hit (số ảnh đúng) | CLIP embedding: top 5 | Hit (số ảnh đúng) |
|---|---|---|---|---|---|---|
| q01.jpg | bicycle | bicycle_01 … bicycle_10 (10 ảnh) | motorbike_07, bus_10, motorbike_09, car_07, bus_08 | ✗ (0/5) | **bicycle_03**, **bicycle_09**, **bicycle_05**, bus_01, **bicycle_02** | ✓ (4/5) |
| q02.jpg | bicycle | bicycle_01 … bicycle_10 (10 ảnh) | car_05, motorbike_05, **bicycle_03**, bus_08, boat_01 | ✓ (1/5) | **bicycle_04**, **bicycle_09**, **bicycle_10**, **bicycle_06**, **bicycle_08** | ✓ (5/5) |
| q03.jpeg | boat | boat_01 … boat_10 (10 ảnh) | bicycle_10, car_01, bus_04, bus_02, bicycle_09 | ✗ (0/5) | **boat_03**, **boat_09**, **boat_02**, **boat_10**, **boat_01** | ✓ (5/5) |
| q04.jpg | boat | boat_01 … boat_10 (10 ảnh) | **boat_01**, bus_08, bus_10, car_03, bicycle_01 | ✓ (1/5) | **boat_10**, **boat_04**, bicycle_09, **boat_03**, car_05 | ✓ (3/5) |
| q05.jpg | bus | bus_01 … bus_10 (10 ảnh) | car_03, **bus_09**, **bus_06**, bicycle_04, bicycle_03 | ✓ (2/5) | **bus_07**, **bus_10**, **bus_09**, **bus_02**, **bus_03** | ✓ (5/5) |
| q06.jpg | bus | bus_01 … bus_10 (10 ảnh) | **bus_09**, **bus_03**, **bus_01**, car_03, **bus_02** | ✓ (4/5) | **bus_09**, **bus_03**, **bus_07**, **bus_10**, **bus_08** | ✓ (5/5) |
| q07.jpg | car | car_01 … car_10 (10 ảnh) | motorbike_04, motorbike_05, motorbike_02, **car_10**, boat_01 | ✓ (1/5) | **car_10**, **car_08**, **car_01**, motorbike_04, bicycle_05 | ✓ (3/5) |
| q08.jpg | car | car_01 … car_10 (10 ảnh) | bus_01, bus_07, **car_06**, bus_09, **car_10** | ✓ (2/5) | **car_01**, motorbike_06, motorbike_02, **car_10**, **car_08** | ✓ (3/5) |
| q09.jpg | motorbike | motorbike_01 … motorbike_10 (10 ảnh) | bicycle_09, **motorbike_06**, bicycle_10, bicycle_06, car_08 | ✓ (1/5) | **motorbike_03**, **motorbike_04**, **motorbike_06**, **motorbike_02**, **motorbike_07** | ✓ (5/5) |
| q10.jpg | motorbike | motorbike_01 … motorbike_10 (10 ảnh) | **motorbike_02**, **motorbike_05**, **motorbike_03**, bicycle_08, **motorbike_09** | ✓ (4/5) | **motorbike_08**, **motorbike_01**, bicycle_05, car_10, **motorbike_10** | ✓ (3/5) |

| Phương pháp | Hit@5 | Số ảnh đúng trong top 5 |
|---|---|---|
| Histogram màu | 8/10 | 16/50 |
| CLIP embedding | 10/10 | 41/50 |
