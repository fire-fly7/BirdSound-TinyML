# 既有 INT8 配对结果诊断

本报告仅重算已有结果，不包含新训练或新实板测量。差值为 INT8 − FP32，单位为百分点。

| 家族 | 特征 | 指标 | 模型数 | 平均差值 pp | 最小差值 pp | 最大差值 pp |
|---|---|---|---:|---:|---:|---:|
| birdset_adapted | LogMel | birdset_singleton_macro_f1 | 9 | 0.669 | -1.674 | 1.958 |
| birdset_adapted | LogMel | birdset_top1 | 9 | 1.714 | -2.245 | 4.533 |
| birdset_adapted | LogMel | db3v_macro_f1 | 9 | -1.383 | -2.401 | -0.075 |
| birdset_adapted | LogMel | xeno_macro_f1 | 9 | -2.285 | -5.475 | 0.620 |
| birdset_adapted | MFCC | birdset_singleton_macro_f1 | 9 | 1.244 | -0.055 | 2.003 |
| birdset_adapted | MFCC | birdset_top1 | 9 | 0.380 | -0.942 | 1.807 |
| birdset_adapted | MFCC | db3v_macro_f1 | 9 | 0.098 | -0.832 | 0.653 |
| birdset_adapted | MFCC | xeno_macro_f1 | 9 | -0.307 | -2.002 | 1.705 |
| birdset_adapted | PCEN | birdset_singleton_macro_f1 | 9 | -21.941 | -25.642 | -19.064 |
| birdset_adapted | PCEN | birdset_top1 | 9 | -14.817 | -19.255 | -9.943 |
| birdset_adapted | PCEN | db3v_macro_f1 | 9 | -46.949 | -48.593 | -45.489 |
| birdset_adapted | PCEN | xeno_macro_f1 | 9 | -38.007 | -42.181 | -35.503 |
| db3v_adapted | LogMel | birdset_singleton_macro_f1 | 9 | 1.409 | -1.343 | 3.536 |
| db3v_adapted | LogMel | birdset_top1 | 9 | 3.327 | 1.462 | 5.365 |
| db3v_adapted | LogMel | db3v_macro_f1 | 9 | -1.997 | -3.754 | 0.232 |
| db3v_adapted | LogMel | xeno_macro_f1 | 9 | -3.079 | -6.665 | -0.077 |
| db3v_adapted | MFCC | birdset_singleton_macro_f1 | 9 | 0.625 | -0.133 | 1.611 |
| db3v_adapted | MFCC | birdset_top1 | 9 | 0.693 | -0.164 | 2.398 |
| db3v_adapted | MFCC | db3v_macro_f1 | 9 | -0.755 | -1.969 | -0.061 |
| db3v_adapted | MFCC | xeno_macro_f1 | 9 | -0.825 | -3.141 | 0.507 |
| db3v_adapted | PCEN | birdset_singleton_macro_f1 | 9 | -0.677 | -6.327 | 4.968 |
| db3v_adapted | PCEN | birdset_top1 | 9 | 11.553 | 5.026 | 18.713 |
| db3v_adapted | PCEN | db3v_macro_f1 | 9 | -25.317 | -44.196 | -15.790 |
| db3v_adapted | PCEN | xeno_macro_f1 | 9 | -29.853 | -38.446 | -24.655 |
| zero_shot | LogMel | birdset_singleton_macro_f1 | 1 | 0.344 | 0.344 | 0.344 |
| zero_shot | LogMel | birdset_top1 | 1 | 0.635 | 0.635 | 0.635 |
| zero_shot | LogMel | db3v_macro_f1 | 1 | -2.821 | -2.821 | -2.821 |
| zero_shot | LogMel | xeno_macro_f1 | 1 | -4.552 | -4.552 | -4.552 |
| zero_shot | MFCC | birdset_singleton_macro_f1 | 1 | -0.337 | -0.337 | -0.337 |
| zero_shot | MFCC | birdset_top1 | 1 | -1.626 | -1.626 | -1.626 |
| zero_shot | MFCC | db3v_macro_f1 | 1 | 1.197 | 1.197 | 1.197 |
| zero_shot | MFCC | xeno_macro_f1 | 1 | -0.852 | -0.852 | -0.852 |
| zero_shot | PCEN | birdset_singleton_macro_f1 | 1 | 1.158 | 1.158 | 1.158 |
| zero_shot | PCEN | birdset_top1 | 1 | 1.872 | 1.872 | 1.872 |
| zero_shot | PCEN | db3v_macro_f1 | 1 | -12.666 | -12.666 | -12.666 |
| zero_shot | PCEN | xeno_macro_f1 | 1 | -17.616 | -17.616 | -17.616 |

同家族同特征中可能混合 shot/策略；以上均值只描述已选模型，不用于方法排名。
DB3V 零样本完整集与适配公共 held-out 的分母不同，不能据此计算适配收益。
输入饱和率不是内部层量化误差的充分诊断。逐模型输入饱和率见 paired_models.csv。
