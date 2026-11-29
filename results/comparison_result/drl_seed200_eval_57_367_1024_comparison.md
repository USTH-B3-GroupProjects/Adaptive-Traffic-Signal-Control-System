# PPO V2 Seed 200 và Seed 100 — Đối chiếu [57, 367, 1024]

## 1. Mục đích và giao thức

Cố định cùng ba traffic seeds [57,367,1024] cho bốn phương pháp để tách khác biệt training seed khỏi thay đổi tập test: 12 episode/phương pháp qua Low/Medium/High/Imbalance. Min/max green 15/75 s, yellow/all-red 3/3 s; PPO deterministic với best đã chọn từ validation, không chọn lại theo test.

Nguồn đối chiếu: [summary](../seed200_eval_57_367_1024/summary_final.csv), [improvement](../seed200_eval_57_367_1024/improvement.csv), [episodes](../../evaluation/seed200_eval_57_367_1024/episodes.csv), [metadata và nguồn tái sử dụng](../seed200_eval_57_367_1024/run_metadata.json). Kết quả PPO seed100 và baseline lấy từ kho seed100; PPO seed200 được đánh giá mới trong bộ này. Không tính các kết quả baseline tái sử dụng như các lượt chạy độc lập mới.

## 2. Bảng bốn phương pháp và chênh lệch

Các ô là trung bình ± độ lệch chuẩn mẫu (ddof=1) qua ba traffic seeds, làm tròn sáu chữ số thập phân. Queue, waiting, speed và network là trung bình 720 snapshot sau bước tại 5–3600 s; arrivals là tổng toàn episode. Waiting là tổng thời gian chờ trên các làn vào tại snapshot, không phải delay trung bình mỗi chuyến. Network là số xe trung bình trong mạng, không phải lượng xe tồn đọng cuối kỳ. Đơn vị: queue/network là xe; waiting là s; speed là m/s; arrivals là xe/episode.

| Kịch bản | Chỉ số | Fixed-Time | Rule-Based | PPO Seed 100 | PPO Seed 200 |
| --- | --- | --- | --- | --- | --- |
| low | queue_length | 4.963426 ± 0.046592 | 2.576852 ± 0.073524 | 2.664352 ± 0.084086 | 2.677778 ± 0.084197 |
| low | waiting_time | 97.892639 ± 1.082200 | 24.263981 ± 0.170608 | 25.635046 ± 1.137117 | 25.642685 ± 1.130221 |
| low | average_speed | 6.609051 ± 0.070891 | 8.132315 ± 0.031724 | 8.019519 ± 0.152761 | 8.021028 ± 0.152386 |
| low | arrived_count | 1192.333333 ± 27.061658 | 1198.666667 ± 24.440404 | 1199.000000 ± 24.879711 | 1199.333333 ± 24.986663 |
| low | vehicles_in_network | 20.278704 ± 0.273665 | 17.456481 ± 0.390350 | 17.556481 ± 0.195663 | 17.559259 ± 0.198083 |
| medium | queue_length | 12.939352 ± 0.387060 | 7.058796 ± 0.249325 | 6.962500 ± 0.079434 | 6.962500 ± 0.079434 |
| medium | waiting_time | 238.878333 ± 8.043524 | 68.476759 ± 2.932450 | 67.211019 ± 1.347887 | 67.211019 ± 1.347887 |
| medium | average_speed | 6.023025 ± 0.077788 | 7.510455 ± 0.102917 | 7.554743 ± 0.015656 | 7.554743 ± 0.015656 |
| medium | arrived_count | 2951.000000 ± 61.506097 | 2957.333333 ± 62.228075 | 2961.000000 ± 58.129167 | 2961.000000 ± 58.129167 |
| medium | vehicles_in_network | 53.402778 ± 1.320360 | 45.870370 ± 1.223669 | 45.724537 ± 0.801415 | 45.724537 ± 0.801415 |
| high | queue_length | 45.629630 ± 2.859215 | 33.485185 ± 0.908272 | 33.249074 ± 1.292734 | 31.496296 ± 2.169636 |
| high | waiting_time | 939.661713 ± 75.381490 | 401.980278 ± 12.695573 | 392.615880 ± 17.328119 | 375.832130 ± 32.303278 |
| high | average_speed | 3.843322 ± 0.136998 | 4.459157 ± 0.136015 | 4.456669 ± 0.123420 | 4.602912 ± 0.195866 |
| high | arrived_count | 5304.333333 ± 56.571489 | 5314.333333 ± 37.819748 | 5319.000000 ± 49.507575 | 5333.333333 ± 64.500646 |
| high | vehicles_in_network | 135.045833 ± 4.598682 | 121.367593 ± 2.762906 | 121.167593 ± 2.940572 | 118.373611 ± 4.056896 |
| imbalance | queue_length | 82.909722 ± 6.982146 | 24.559259 ± 1.768458 | 19.606019 ± 0.435051 | 18.291667 ± 1.741532 |
| imbalance | waiting_time | 1851.894537 ± 112.696974 | 333.737361 ± 9.596070 | 311.851944 ± 13.395462 | 305.671667 ± 31.010655 |
| imbalance | average_speed | 2.123738 ± 0.079933 | 4.428855 ± 0.213498 | 5.222944 ± 0.033861 | 5.461494 ± 0.175284 |
| imbalance | arrived_count | 3931.666667 ± 33.291641 | 4111.666667 ± 53.050291 | 4123.000000 ± 65.642974 | 4125.666667 ± 60.467622 |
| imbalance | vehicles_in_network | 188.637963 ± 17.549400 | 94.475463 ± 4.036181 | 84.681019 ± 0.841126 | 81.741204 ± 1.958834 |

% dương là cải thiện: 100×(baseline−PPO)/baseline cho queue, waiting, network; 100×(PPO−baseline)/baseline cho speed, arrivals. % âm là suy giảm. Tính từ số gốc chưa làm tròn, hiển thị hai chữ số.

| Kịch bản | Chỉ số | Seed200 vs Fixed-Time (%) | Seed200 vs Rule-Based (%) | Seed200 vs Seed100 (%) |
| --- | --- | --- | --- | --- |
| low | queue_length | 46.05 | -3.92 | -0.50 |
| low | waiting_time | 73.81 | -5.68 | -0.03 |
| low | average_speed | 21.36 | -1.37 | 0.02 |
| low | arrived_count | 0.59 | 0.06 | 0.03 |
| low | vehicles_in_network | 13.41 | -0.59 | -0.02 |
| medium | queue_length | 46.19 | 1.36 | 0.00 |
| medium | waiting_time | 71.86 | 1.85 | 0.00 |
| medium | average_speed | 25.43 | 0.59 | 0.00 |
| medium | arrived_count | 0.34 | 0.12 | 0.00 |
| medium | vehicles_in_network | 14.38 | 0.32 | 0.00 |
| high | queue_length | 30.97 | 5.94 | 5.27 |
| high | waiting_time | 60.00 | 6.50 | 4.27 |
| high | average_speed | 19.76 | 3.22 | 3.28 |
| high | arrived_count | 0.55 | 0.36 | 0.27 |
| high | vehicles_in_network | 12.35 | 2.47 | 2.31 |
| imbalance | queue_length | 77.94 | 25.52 | 6.70 |
| imbalance | waiting_time | 83.49 | 8.41 | 1.98 |
| imbalance | average_speed | 157.16 | 23.32 | 4.57 |
| imbalance | arrived_count | 4.93 | 0.34 | 0.06 |
| imbalance | vehicles_in_network | 56.67 | 13.48 | 3.47 |

![01_summary_comparison.png](../seed200_eval_57_367_1024/plots/01_summary_comparison.png)

![02_per_seed_breakdown.png](../seed200_eval_57_367_1024/plots/02_per_seed_breakdown.png)

![03_timeseries_all_scenarios.png](../seed200_eval_57_367_1024/plots/03_timeseries_all_scenarios.png)

## 3. Kết luận tái lập

Medium trùng mean cả năm chỉ số (**0.00%**); Low waiting seed200 cao hơn seed100 **0.03%**. High giảm queue **5.27%**, waiting **4.27%**; Imbalance giảm queue **6.70%**, waiting **1.98%**. V2 seed200 tái lập mức hiệu năng của seed100 và nhỉnh hơn ở tải nặng, hỗ trợ kết luận kết quả không chỉ do may mắn của một seed khởi tạo. Tính ổn định được xác nhận trong hai training seeds đã đo, chưa phải bất biến với mọi khởi tạo.

Đủ cơ sở chốt V2 làm chuẩn Map H4 để bắt đầu mở rộng có đánh giá riêng. Bảng gộp bất định hai model có trong [tổng kết H4](drl_h4_v1_v2_comprehensive_report_vi.md).
