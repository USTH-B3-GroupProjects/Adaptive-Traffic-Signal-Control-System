# PPO V2 Seed 200 — Tóm tắt thực nghiệm Map H4

## 1. Cấu hình huấn luyện và đánh giá

Map H4: SUMO/Map_Nga_tu; PPO V2 seed **200**, **601,920 bước thực tế / 600,000 bước yêu cầu**, **209 rollouts × 2,880**, 836 episode train. CUDA: Quadro RTX 3000; quan sát 12D, KEEP/SWITCH. Simulation step 0.1 s; decision 5 s; min/max green 15/75 s; yellow/all-red 3/3 s. Fixed-Time giữ chương trình SUMO tĩnh; PPO/Rule-Based dùng controller giới hạn xanh.

Validation riêng seed 999 chọn best mean reward **-196.504125** (≈ -196.5041), đạt lần đầu tại **374,400 steps**. Test chính **[201, 202, 203]** không chọn checkpoint; bộ **[57, 367, 1024]** đối chiếu best cố định. Nhật ký train seed200 không chứa các seed test trên hoặc seed999.

## 2. Kết quả trên [201, 202, 203]

Các ô là trung bình ± độ lệch chuẩn mẫu (ddof=1) qua ba traffic seeds, làm tròn sáu chữ số thập phân. Queue, waiting, speed và network là trung bình 720 snapshot sau bước tại 5–3600 s; arrivals là tổng toàn episode. Waiting là tổng thời gian chờ trên các làn vào tại snapshot, không phải delay trung bình mỗi chuyến. Network là số xe trung bình trong mạng, không phải lượng xe tồn đọng cuối kỳ. Đơn vị: queue/network là xe; waiting là s; speed là m/s; arrivals là xe/episode.

| Kịch bản | Chỉ số | Fixed-Time | Rule-Based | PPO best | PPO final |
| --- | --- | --- | --- | --- | --- |
| low | queue_length | 4.664815 ± 0.037637 | 2.549537 ± 0.058040 | 2.560185 ± 0.080200 | 2.554630 ± 0.089261 |
| low | waiting_time | 92.257778 ± 1.236133 | 23.996620 ± 0.650204 | 24.397407 ± 0.739734 | 24.341898 ± 0.835731 |
| low | average_speed | 6.761292 ± 0.103879 | 8.124697 ± 0.126962 | 8.101613 ± 0.011836 | 8.111833 ± 0.022719 |
| low | arrived_count | 1187.333333 ± 23.115651 | 1189.000000 ± 24.000000 | 1190.333333 ± 25.006666 | 1191.333333 ± 23.501773 |
| low | vehicles_in_network | 19.822685 ± 0.236133 | 17.305093 ± 0.265435 | 17.313889 ± 0.331430 | 17.314352 ± 0.330708 |
| medium | queue_length | 12.555093 ± 0.070140 | 6.856019 ± 0.156176 | 7.000463 ± 0.161257 | 7.000463 ± 0.161257 |
| medium | waiting_time | 234.567778 ± 2.266090 | 66.258565 ± 2.358360 | 67.811898 ± 2.889761 | 67.811898 ± 2.889761 |
| medium | average_speed | 6.133938 ± 0.084005 | 7.578542 ± 0.018863 | 7.531673 ± 0.036090 | 7.531673 ± 0.036090 |
| medium | arrived_count | 2955.000000 ± 34.828150 | 2963.666667 ± 27.736859 | 2964.666667 ± 32.316147 | 2964.666667 ± 32.316147 |
| medium | vehicles_in_network | 52.662037 ± 0.384154 | 45.562500 ± 0.591541 | 45.790278 ± 0.532307 | 45.790278 ± 0.532307 |
| high | queue_length | 43.343519 ± 2.462466 | 29.744444 ± 1.312622 | 28.885648 ± 0.648890 | 28.382870 ± 1.124452 |
| high | waiting_time | 898.509491 ± 55.761665 | 355.061806 ± 18.651668 | 342.612454 ± 9.224897 | 334.213935 ± 15.802156 |
| high | average_speed | 3.956459 ± 0.184916 | 4.755690 ± 0.149409 | 4.819699 ± 0.059275 | 4.842127 ± 0.136209 |
| high | arrived_count | 5256.333333 ± 22.546249 | 5267.000000 ± 29.206164 | 5273.333333 ± 23.797759 | 5280.333333 ± 43.154760 |
| high | vehicles_in_network | 131.018981 ± 4.952361 | 114.007870 ± 2.798070 | 112.699074 ± 2.060853 | 112.037037 ± 2.245713 |
| imbalance | queue_length | 77.333333 ± 2.487774 | 22.231944 ± 0.676509 | 18.076389 ± 1.991766 | 17.918981 ± 1.999872 |
| imbalance | waiting_time | 1722.019907 ± 94.350977 | 293.062963 ± 32.727293 | 311.656898 ± 24.603959 | 313.677917 ± 25.279471 |
| imbalance | average_speed | 2.233610 ± 0.094701 | 4.685751 ± 0.072202 | 5.516693 ± 0.313185 | 5.535679 ± 0.316453 |
| imbalance | arrived_count | 3947.666667 ± 25.501634 | 4109.000000 ± 11.789826 | 4119.666667 ± 12.858201 | 4125.333333 ± 3.511885 |
| imbalance | vehicles_in_network | 177.895833 ± 3.085648 | 90.321296 ± 1.293127 | 80.988426 ± 3.320096 | 80.683333 ± 3.372206 |

### Cải thiện PPO best so với baseline

% dương là cải thiện: 100×(baseline−PPO)/baseline cho queue, waiting, network; 100×(PPO−baseline)/baseline cho speed, arrivals. % âm là suy giảm. Tính từ số gốc chưa làm tròn, hiển thị hai chữ số.

| Kịch bản | Chỉ số | Best vs Fixed-Time (%) | Best vs Rule-Based (%) |
| --- | --- | --- | --- |
| low | queue_length | 45.12 | -0.42 |
| low | waiting_time | 73.56 | -1.67 |
| low | average_speed | 19.82 | -0.28 |
| low | arrived_count | 0.25 | 0.11 |
| low | vehicles_in_network | 12.66 | -0.05 |
| medium | queue_length | 44.24 | -2.11 |
| medium | waiting_time | 71.09 | -2.34 |
| medium | average_speed | 22.79 | -0.62 |
| medium | arrived_count | 0.33 | 0.03 |
| medium | vehicles_in_network | 13.05 | -0.50 |
| high | queue_length | 33.36 | 2.89 |
| high | waiting_time | 61.87 | 3.51 |
| high | average_speed | 21.82 | 1.35 |
| high | arrived_count | 0.32 | 0.12 |
| high | vehicles_in_network | 13.98 | 1.15 |
| imbalance | queue_length | 76.63 | 18.69 |
| imbalance | waiting_time | 81.90 | -6.34 |
| imbalance | average_speed | 146.99 | 17.73 |
| imbalance | arrived_count | 4.36 | 0.26 |
| imbalance | vehicles_in_network | 54.47 | 10.33 |

![seed200_baseline_comparison.png](../seed200/plots/seed200_baseline_comparison.png)

## 3. Đánh giá và độ tin cậy

Best giảm waiting **61.9–81.9%** so với Fixed-Time. High cải thiện cả năm mean metric so với Rule-Based. Imbalance giảm queue **18.69%**, tăng speed **17.73%** nhưng waiting **tăng 6.34%**; không vượt Rule-Based trên mọi chỉ số. Low/Medium có waiting nhỉnh hơn Rule-Based.

Mô hình tốt nhất và mô hình cuối cho kết quả gần nhau; Medium có cùng giá trị trung bình ở cả năm chỉ số. Thời gian chờ của mô hình cuối thấp hơn mô hình tốt nhất **2.45%** ở High và cao hơn **0.65%** ở Imbalance. Không thấy suy sụp chính sách cuối kỳ trong tập đã đo; đây là tương đương thực dụng, chưa phải kiểm định tương đương thống kê.

Action audit: **reproducibility = exact, 12/12 episode**, 8,640 quyết định, 51,840 kiểm tra metric/thời gian từng bước khớp bản evaluation.

**PPO V2 đủ tin cậy làm chuẩn thực nghiệm cho Map H4.** [Đối chiếu seed100/200](drl_seed200_eval_57_367_1024_comparison.md) xác nhận xu hướng tái lập trong hai training seeds đã đo; chưa suy rộng thành bảo đảm mọi seed/map.

Nguồn: [metadata train](../../models/seed200/training_metadata.json), [cấu hình](../seed200/run_config.json), [summary](../seed200/summary_final.csv), [episodes](../seed200/episodes.csv), [validation NPZ](../../evaluation/seed200/validation/evaluations.npz), [audit episodes](../../evaluation/seed200/action_audit/action_episodes.csv), [audit switches](../../evaluation/seed200/action_audit/action_switches.csv), [replay proof](../../evaluation/seed200/action_audit/reproducibility_check.json). Không có models/seed200/best_model/best_info.json trong repo; mốc best/reward được đọc từ NPZ.
