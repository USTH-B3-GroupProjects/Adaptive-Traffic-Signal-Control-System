# PPO V2 Seed 200 — Phân tích kỹ thuật Map H4

## 1. Tổng quan và động lực huấn luyện

Map H4: SUMO/Map_Nga_tu; PPO V2 seed **200**, **601,920 bước thực tế / 600,000 bước yêu cầu**, **209 rollouts × 2,880**, 836 episode train. CUDA: Quadro RTX 3000; quan sát 12D, KEEP/SWITCH. Simulation step 0.1 s; decision 5 s; min/max green 15/75 s; yellow/all-red 3/3 s. Fixed-Time giữ chương trình SUMO tĩnh; PPO/Rule-Based dùng controller giới hạn xanh.

Validation riêng seed 999 chọn best mean reward **-196.504125** (≈ -196.5041), đạt lần đầu tại **374,400 steps**. Test chính **[201, 202, 203]** không chọn checkpoint; bộ **[57, 367, 1024]** đối chiếu best cố định. Nhật ký train seed200 không chứa các seed test trên hoặc seed999.

| Scalar | Đầu chuỗi | Cuối chuỗi | Min | Max |
| --- | --- | --- | --- | --- |
| rollout/ep_rew_mean | -480.409424 | -225.726303 | -543.906555 | -203.782532 |
| train/explained_variance | 0.008664 | 0.978136 | 0.008664 | 0.982991 |
| train/approx_kl | 0.003419 | 0.000270 | 0.000008 | 0.009022 |
| train/entropy_loss | -0.691875 | -0.090089 | -0.692369 | -0.060161 |
| train/value_loss | 188.715149 | 11.856716 | 7.624896 | 526.209351 |

Reward tăng rõ sau giai đoạn đầu; EMA chỉ làm mượt hiển thị. Validation dao động, nhiều lần trở lại best; mean của lần validation cuối là -196.504125, không nhầm lần validation cuối với checkpoint final sau toàn bộ steps. Explained variance chủ yếu quanh 0.97–0.98 sau giai đoạn đầu nhưng có đáy cục bộ; cuối chuỗi 0.978136. Approx KL cực đại 0.009022 < 0.02 ở mọi điểm đã log. Entropy loss giảm độ lớn rồi dao động nhỏ: policy bớt ngẫu nhiên, không chứng minh tối ưu toàn cục. Value loss vẫn có spike; không mô tả quá trình hoàn toàn phẳng.

![01_learning_curves_reward_and_val.png](../seed200/plots/detailed_analysis/01_learning_curves_reward_and_val.png)

![02_tensorboard_losses_and_diagnostics.png](../seed200/plots/detailed_analysis/02_tensorboard_losses_and_diagnostics.png)

## 2. Hiệu năng test và phân tích từng seed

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

### Episode theo seed

| Traffic seed | Kịch bản | Method | queue_length | waiting_time | average_speed | arrived_count | vehicles_in_network |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 201 | low | Fixed-Time | 4.629167 | 90.830417 | 6.845495 | 1209.000000 | 20.056944 |
| 201 | low | Rule-Based | 2.562500 | 24.285139 | 8.210252 | 1213.000000 | 17.602778 |
| 201 | low | PPO best | 2.631944 | 24.867361 | 8.112294 | 1215.000000 | 17.630556 |
| 201 | low | PPO final | 2.631944 | 24.867361 | 8.112294 | 1215.000000 | 17.630556 |
| 201 | medium | Fixed-Time | 12.475000 | 231.956111 | 6.180760 | 2966.000000 | 52.701389 |
| 201 | medium | Rule-Based | 6.913889 | 67.478194 | 7.597173 | 2971.000000 | 45.680556 |
| 201 | medium | PPO best | 6.951389 | 66.121667 | 7.567135 | 2973.000000 | 45.723611 |
| 201 | medium | PPO final | 6.951389 | 66.121667 | 7.567135 | 2973.000000 | 45.723611 |
| 201 | high | Fixed-Time | 44.418056 | 930.626667 | 3.916987 | 5278.000000 | 133.551389 |
| 201 | high | Rule-Based | 30.675000 | 364.540556 | 4.725421 | 5298.000000 | 115.972222 |
| 201 | high | PPO best | 29.358333 | 343.213333 | 4.805101 | 5299.000000 | 114.279167 |
| 201 | high | PPO final | 27.395833 | 318.997222 | 4.951809 | 5330.000000 | 111.152778 |
| 201 | imbalance | Fixed-Time | 77.752778 | 1666.565694 | 2.162008 | 3973.000000 | 181.436111 |
| 201 | imbalance | Rule-Based | 22.159722 | 302.834444 | 4.731396 | 4112.000000 | 89.262500 |
| 201 | imbalance | PPO best | 16.041667 | 285.475972 | 5.820958 | 4125.000000 | 77.706944 |
| 201 | imbalance | PPO final | 16.041667 | 285.475972 | 5.820958 | 4125.000000 | 77.706944 |
| 202 | low | Fixed-Time | 4.661111 | 92.969444 | 6.793172 | 1190.000000 | 19.826389 |
| 202 | low | Rule-Based | 2.486111 | 23.252083 | 8.185018 | 1189.000000 | 17.219444 |
| 202 | low | PPO best | 2.575000 | 24.780139 | 8.088888 | 1191.000000 | 17.341667 |
| 202 | low | PPO final | 2.575000 | 24.780139 | 8.088888 | 1191.000000 | 17.341667 |
| 202 | medium | Fixed-Time | 12.605556 | 235.733750 | 6.184098 | 2983.000000 | 53.025000 |
| 202 | medium | Rule-Based | 6.975000 | 67.757361 | 7.578999 | 2987.000000 | 46.086111 |
| 202 | medium | PPO best | 7.180556 | 71.148611 | 7.532898 | 2992.000000 | 46.352778 |
| 202 | medium | PPO final | 7.180556 | 71.148611 | 7.532898 | 2992.000000 | 46.352778 |
| 202 | high | Fixed-Time | 40.526389 | 834.121528 | 4.157923 | 5233.000000 | 125.312500 |
| 202 | high | Rule-Based | 28.243056 | 333.574306 | 4.917917 | 5240.000000 | 110.804167 |
| 202 | high | PPO best | 28.145833 | 333.101806 | 4.884909 | 5252.000000 | 110.368056 |
| 202 | high | PPO final | 28.145833 | 333.101806 | 4.884909 | 5252.000000 | 110.368056 |
| 202 | imbalance | Fixed-Time | 74.662500 | 1668.532917 | 2.340986 | 3922.000000 | 175.777778 |
| 202 | imbalance | Rule-Based | 21.594444 | 256.562917 | 4.723349 | 4096.000000 | 89.938889 |
| 202 | imbalance | PPO best | 20.022222 | 334.301111 | 5.195291 | 4129.000000 | 84.345833 |
| 202 | imbalance | PPO final | 20.022222 | 334.301111 | 5.195291 | 4129.000000 | 84.345833 |
| 203 | low | Fixed-Time | 4.704167 | 92.973472 | 6.645209 | 1163.000000 | 19.584722 |
| 203 | low | Rule-Based | 2.600000 | 24.452639 | 7.978820 | 1165.000000 | 17.093056 |
| 203 | low | PPO best | 2.473611 | 23.544722 | 8.103658 | 1165.000000 | 16.969444 |
| 203 | low | PPO final | 2.456944 | 23.378194 | 8.134318 | 1168.000000 | 16.970833 |
| 203 | medium | Fixed-Time | 12.584722 | 236.013472 | 6.036956 | 2916.000000 | 52.259722 |
| 203 | medium | Rule-Based | 6.679167 | 63.540139 | 7.559455 | 2933.000000 | 44.920833 |
| 203 | medium | PPO best | 6.869444 | 66.165417 | 7.494986 | 2929.000000 | 45.294444 |
| 203 | medium | PPO final | 6.869444 | 66.165417 | 7.494986 | 2929.000000 | 45.294444 |
| 203 | high | Fixed-Time | 45.086111 | 930.780278 | 3.794466 | 5258.000000 | 134.193056 |
| 203 | high | Rule-Based | 30.315278 | 367.070556 | 4.623733 | 5263.000000 | 115.247222 |
| 203 | high | PPO best | 29.152778 | 351.522222 | 4.769087 | 5269.000000 | 113.450000 |
| 203 | high | PPO final | 29.606944 | 350.542778 | 4.689663 | 5259.000000 | 114.590278 |
| 203 | imbalance | Fixed-Time | 79.584722 | 1830.961111 | 2.197835 | 3948.000000 | 176.473611 |
| 203 | imbalance | Rule-Based | 22.941667 | 319.791528 | 4.602509 | 4119.000000 | 91.762500 |
| 203 | imbalance | PPO best | 18.165278 | 315.193611 | 5.533829 | 4105.000000 | 80.912500 |
| 203 | imbalance | PPO final | 17.693056 | 321.256667 | 5.590788 | 4122.000000 | 79.997222 |

### Biến thiên PPO best

CV = 100×sample SD/|mean| qua ba episode cùng scenario.

| Kịch bản | queue_length CV (%) | waiting_time CV (%) | average_speed CV (%) | arrived_count CV (%) | vehicles_in_network CV (%) |
| --- | --- | --- | --- | --- | --- |
| low | 3.13 | 3.03 | 0.15 | 2.10 | 1.91 |
| medium | 2.30 | 4.26 | 0.48 | 1.09 | 1.16 |
| high | 2.25 | 2.69 | 1.23 | 0.45 | 1.83 |
| imbalance | 11.02 | 7.89 | 5.68 | 0.31 | 4.10 |

![05_per_seed_breakdown_201_202_203.png](../seed200/plots/detailed_analysis/05_per_seed_breakdown_201_202_203.png)

![04_timeseries_3600s_all_scenarios.png](../seed200/plots/detailed_analysis/04_timeseries_3600s_all_scenarios.png)

Chuỗi gốc 5 s giúp quan sát tích lũy queue/network; ở Imbalance, Fixed-Time tích xe mạnh hơn PPO. Arrivals trong ảnh là tổng tích lũy, không phải snapshot thông hành. Không có ý nghĩa thống kê chỉ từ đường mean.

![06_ppo_best_vs_final_stability.png](../seed200/plots/detailed_analysis/06_ppo_best_vs_final_stability.png)

Best giảm waiting **61.9–81.9%** so với Fixed-Time. High cải thiện cả năm mean metric so với Rule-Based. Imbalance giảm queue **18.69%**, tăng speed **17.73%** nhưng waiting **tăng 6.34%**; không vượt Rule-Based trên mọi chỉ số. Low/Medium có waiting nhỉnh hơn Rule-Based.

Mô hình tốt nhất và mô hình cuối cho kết quả gần nhau; Medium có cùng giá trị trung bình ở cả năm chỉ số. Thời gian chờ của mô hình cuối thấp hơn mô hình tốt nhất **2.45%** ở High và cao hơn **0.65%** ở Imbalance. Không thấy suy sụp chính sách cuối kỳ trong tập đã đo; đây là tương đương thực dụng, chưa phải kiểm định tương đương thống kê.

## 3. Kiểm toán hành vi điều khiển đèn

Action audit: **reproducibility = exact, 12/12 episode**, 8,640 quyết định, 51,840 kiểm tra metric/thời gian từng bước khớp bản evaluation. Có 60/60 metric episode khớp; action_switches.csv ghi 1,500 khoảng xanh hoàn tất, bằng tổng action_episodes.csv.

| Kịch bản | Chuyển pha 201 / 202 / 203 | Requested KEEP (%) | Forced max-green tổng | Xanh min–max (s) | Xanh mean (s) |
| --- | --- | --- | --- | --- | --- |
| low | 144, 144, 143 | 0.74 | 0 | 15.00–24.00 | 19.018561 |
| medium | 144, 144, 144 | 0.51 | 0 | 15.00–19.00 | 18.972222 |
| high | 143, 143, 142 | 15.88 | 0 | 15.00–34.00 | 19.217290 |
| imbalance | 69, 70, 70 | 70.56 | 98 | 15.00–75.00 | 45.382775 |

Low/Medium/High xấp xỉ 143–144 lần chuyển pha/giờ, riêng High/seed203 là **142**; cả ba scenario có **0 forced max-green**. Imbalance requested KEEP chiếm **70.56%** mọi quyết định; executed KEEP là **89.29%** nếu loại NOOP. Có **98** interval forced max-green và thời lượng pha xanh thực tế đạt tối đa **75 s**; số chuyển pha giảm còn **69–70/giờ**.

Toàn audit: **3,838/6,746 = 56.89%** yêu cầu SWITCH bị min-green chặn. Mẫu số là requested SWITCH, không phải mọi quyết định. Outcome tách KEEP/SWITCH, min-green, max-green, NOOP; startup override ghi riêng. Duration lấy tại boundary controller, không suy từ số quyết định × 5 s; xanh chưa kết thúc cuối episode không có trong mẫu duration.

![03_action_decision_and_override_matrix.png](../seed200/plots/detailed_analysis/03_action_decision_and_override_matrix.png)

## 4. Đối chiếu đa seed và tiến bộ lịch sử V1 → V2

Medium trùng mean cả năm chỉ số (**0.00%**); Low waiting seed200 cao hơn seed100 **0.03%**. High giảm queue **5.27%**, waiting **4.27%**; Imbalance giảm queue **6.70%**, waiting **1.98%**. V2 seed200 tái lập mức hiệu năng của seed100 và nhỉnh hơn ở tải nặng, hỗ trợ kết luận kết quả không chỉ do may mắn của một seed khởi tạo. Tính ổn định được xác nhận trong hai training seeds đã đo, chưa phải bất biến với mọi khởi tạo.

[Bảng đối chiếu đủ năm metric và phần trăm](drl_seed200_eval_57_367_1024_comparison.md).

| Kịch bản | V1 seed107 | V1 seed710 | V2 seed100 | V2 seed200 |
| --- | --- | --- | --- | --- |
| low | 45.257639 | 50.044028 | 23.343889 | 24.397407 |
| medium | 125.342917 | 135.171667 | 71.679120 | 67.811898 |
| high | 555.049167 | 962.119722 | 395.157037 | 342.612454 |
| imbalance | 815.191667 | 1117.528194 | 350.303009 | 311.656898 |

Waiting PPO (s): V1 từ [seed107](../seed107/summary_final.csv) và [seed710](../seed710/summary_final.csv); V2 [seed100](../seed100/summary_final.csv) trên [101,102,103], seed200 trên [201,202,203]. V1 khác timing, seed và một số định nghĩa metric: bảng thể hiện tiến bộ mô tả, không phải ablation nhân quả. Seed200 tái lập mức waiting thấp hơn V1; hai tập test chính khác nhau không tách riêng ảnh hưởng training seed. Bộ chung dưới đây cho đối chiếu V2 trực tiếp.

![07_v1_to_v2_progression_comparison.png](../seed200/plots/detailed_analysis/07_v1_to_v2_progression_comparison.png)

## 5. Kết luận và độ tin cậy

**Chốt PPO V2 làm baseline DRL chuẩn cho Map H4: đáng tin cậy và ổn định trong benchmark đã đo.** Kết quả tái lập qua hai training seeds độc lập 100/200, hai tập test chính rời nhau [101,102,103] và [201,202,203], cộng bộ đối chiếu chung [57,367,1024]. Bằng chứng không cho thấy lợi ích V2 chỉ phụ thuộc may mắn của một seed khởi tạo; “không phụ thuộc seed” ở đây giới hạn trong hai training seeds này.

V2 đủ làm nền để mở rộng nghiên cứu sang nút giao phức tạp hơn. Mỗi map mới vẫn cần train/validation/test riêng; chưa xác nhận hiệu năng trên map chưa đo hoặc triển khai giao thông thực. Giới hạn: chỉ hai training seeds, ba traffic seeds mỗi tập, nhiều SWITCH bị min-green chặn, trade-off waiting ở Imbalance và protocol V1 khác V2.

Giới hạn cụ thể: **56.9%** yêu cầu SWITCH bị chặn ở min-green 15 s. Imbalance waiting **+6.34%**, queue **−18.69%**, speed **+17.73%** so với Rule-Based trên tập test chính: trade-off đo được, chưa có ablation tách nguyên nhân từng thành phần reward.

Nguồn: [metadata train](../../models/seed200/training_metadata.json), [cấu hình](../seed200/run_config.json), [summary](../seed200/summary_final.csv), [episodes](../seed200/episodes.csv), [validation NPZ](../../evaluation/seed200/validation/evaluations.npz), [audit episodes](../../evaluation/seed200/action_audit/action_episodes.csv), [audit switches](../../evaluation/seed200/action_audit/action_switches.csv), [replay proof](../../evaluation/seed200/action_audit/reproducibility_check.json). Không có models/seed200/best_model/best_info.json trong repo; mốc best/reward được đọc từ NPZ.

TensorBoard: [events.out.tfevents.1796494425.DESKTOP-JOM6VM1.46184.0](../../runs/ppo_seed200/PPO_1/events.out.tfevents.1796494425.DESKTOP-JOM6VM1.46184.0); diagnostic đọc từ scalar gốc, không ước lượng từ PNG.

Nguồn đối chiếu: [summary](../seed200_eval_57_367_1024/summary_final.csv), [improvement](../seed200_eval_57_367_1024/improvement.csv), [episodes](../../evaluation/seed200_eval_57_367_1024/episodes.csv), [metadata và nguồn tái sử dụng](../seed200_eval_57_367_1024/run_metadata.json). Kết quả PPO seed100 và baseline lấy từ kho seed100; PPO seed200 được đánh giá mới trong bộ này. Không tính các kết quả baseline tái sử dụng như các lượt chạy độc lập mới.
