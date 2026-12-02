# Feature Scaling and Fusion for Strict-INT8 Bird-Call Classification across Recording Collections

*Historical working manuscript: the numerical results below use the earlier Xeno-source eight-target development protocol. The new BirdSet focal8/stateful-PCEN evidence is documented separately in [the updated experiment report](evidence/pcen_results_v2/RESULTS.md); its single-seed results are not pooled with this draft's three-seed analysis. The proposed nine-class task has no scientific results yet. Target venue and final six-page template remain unspecified.*

## Abstract

Small bird-call classifiers must balance recognition performance across recording collections with the constraints of integer-only inference. We investigate LogMel and per-channel energy normalization (PCEN) inputs in a compact depthwise-separable convolutional network, comparing direct feature stacking, independently standardized same-frame fusion, three-frame fusion, and projected residual injection. Across three training seeds, the standardized same-frame model achieves 68.36% source-recording Macro-F1 on the DB3V development evaluation and 32.78% target Top-1 hit rate on the BirdSet SSW development evaluation under strict INT8 inference, compared with 65.13% and 24.99% for the LogMel baseline. Its TFLite file occupies 50,272 bytes, versus 49,984 bytes for the baseline. Three-frame aggregation does not consistently improve these results. These observations motivate controlled analysis of scaling and quantization rather than an architectural novelty claim. The external collections have already informed development; independent confirmation, matched normalization controls, verified target-absent audio, and measurements on the current microcontroller package remain necessary.

## 1. Introduction

Acoustic monitoring places competing demands on bird-call recognition. A classifier trained on focal recordings must tolerate changes in background, recording equipment, and vocalization conditions, while a microcontroller implementation must fit a small memory budget and use supported operators. A favorable floating-point score therefore provides incomplete evidence for deployment.

Depthwise-separable CNNs offer a compact starting point for embedded audio classification [1]. PCEN offers an alternative to logarithmic compression by combining temporal smoothing and adaptive gain control [2]. Their usefulness does not establish that stacking features, adding temporal context, or inserting a residual branch will improve a quantized bird classifier. Feature scale, training variability, and input quantization can alter the outcome.

We study three questions: (RQ1) how do single-feature and dual-feature inputs behave across the selected recording collections; (RQ2) do short PCEN temporal aggregation and residual injection improve over same-frame fusion; and (RQ3) which observed gains survive strict INT8 conversion and at what model-file cost? Our present contribution is an auditable empirical comparison, including negative results and explicit evidence boundaries. We do not claim that DS-CNN, PCEN, stacking, or residual addition is a new mechanism.

## 2. Related Work

Zhang et al. evaluate neural architectures for microcontroller keyword spotting and identify DS-CNN as a useful accuracy–resource trade-off [1]. This motivates the backbone but does not transfer their task-specific accuracy or hardware performance to bird recognition. Wang et al. introduce PCEN for robustness to loudness variation in keyword spotting [2]. Here PCEN is an established frontend, not an original contribution.

BirdSet provides a large-scale benchmark for avian audio classification and addresses the diversity of noisy acoustic environments [3]. Our SSW evaluation uses a restricted target-class subset and custom aggregation, so the resulting numbers are not the official full BirdSet benchmark. A publicly pretrained BirdSet EfficientNet provides a contextual reference, while a TDNN with batch normalization is retrained on the local source protocol. Their training data, input duration, resource budgets, and quantization compatibility must be distinguished.

## 3. Model and Feature Interfaces

Dynamic feature weighting also has direct bird-recognition precedents. Lei, Gong, and Wang combine three-channel LogMel, feature recalibration, and depthwise-separable convolution for mangrove bird classification (ACML 2019, https://proceedings.mlr.press/v101/lei19a.html). Ghaffari and Devos analyze audio frontends for bird recognition and emphasize the role of normalization and compression (author code: https://github.com/houtan-ghaffari/bird-frontends). Consequently, adding a gate is not sufficient to establish novelty. Our ongoing mechanism study separates global reweighting, input-dependent routing, feature scaling, and quantization; its bounded source-subset pilots are documented separately and are not included in the main result table.

Each input is a one-second, 16-kHz mono segment. The shared frontend uses a 2,048-point centered STFT with a 512-sample hop and produces a 32-by-40 time–Mel representation. LogMel applies logarithmic compression. PCEN uses temporal smoothing and adaptive compression, with its state reset for each one-second segment. Two feature channels are derived from the same microphone signal; this is feature-channel fusion rather than a multi-microphone system.

For standardized fusion, each feature is transformed as z_f=(x_f−μ_f)/σ_f, where μ_f and σ_f are scalar statistics computed across its source-training windows and time–frequency bins. Validation and external data reuse those statistics. The transformed LogMel and PCEN matrices are stacked into a 32-by-40-by-2 tensor.

The backbone starts with a 3-by-3 convolution with 32 filters, ReLU, batch normalization, and 2-by-2 pooling. A 64-filter separable convolution with valid padding is followed by the same normalization and pooling pattern. A 128-filter separable convolution uses same padding, followed by batch normalization and 2-by-1 pooling. Global average pooling feeds a 128-unit ReLU layer, dropout with probability 0.5, and an eight-way softmax. The single-feature model has 30,056 parameters; same-frame dual-feature fusion has 30,344.

The temporal early-fusion variant learns a three-tap time-only PCEN filter using the current frame and two preceding frames, with first-frame replication at the segment boundary. The maximum additional lookback is 64 ms. This local indexing does not make the centered STFT or complete one-second classifier causal. The residual variants project PCEN to 32 channels and add it before the first main-branch ReLU. Their existing experiments use different input scaling and separate quantization interfaces from early fusion; cross-family comparisons therefore cannot isolate fusion location.

## 4. Experimental Protocol

The source dataset contains 1,920 training and 480 validation recordings, yielding 14,545 and 3,652 selected one-second windows. Recording IDs and session groups are disjoint across these two partitions. Features share the same recording and window identities. Models use Adam and sparse categorical cross-entropy, recording-balanced training weights, at most 30 epochs, and early stopping with patience eight based on source-validation recording Macro-F1. Seeds are 42, 123, and 2026.

DB3V common contains 970 source recordings represented by 7,660 eight-second blocks. Our primary DB3V metric pools predictions to source recordings. SSW common contains 18,265 five-second clips from 197 long recordings, represented by 91,325 one-second windows. Top-1 hit rate tests whether the selected target belongs to the clip's target-label set. Singleton Macro-F1 is calculated only over globally single-target clips and supported classes; the current subset lacks positives for one of the eight targets. It is not full multilabel performance.

INT8 calibration uses 256 deterministic source-training windows. Export validation requires integer input and output and rejects graphs with floating-point tensors or QUANTIZE/DEQUANTIZE paths. Scores are evaluated after conversion rather than inferred from FP32 behavior. Reported variability is sample standard deviation across training seeds on the same evaluation recordings; it is not a confidence interval over recording populations.

Both external collections have been inspected repeatedly during method development. Their scores are development evidence. Recording-ID isolation does not by itself exclude content-level near duplicates or overlap with a pretrained model's data.

## 5. Results and Discussion

The complete regenerated 14-row FP32/INT8 table is in [main_results.md](evidence/main_results.md). All values are recomputed from individual model reports and checked against the existing aggregate report.

Under strict INT8, standardized same-frame fusion reaches 61.62±3.43% source-validation Macro-F1, 68.36±2.96% DB3V Macro-F1, 32.78±2.89% SSW Top-1 hit rate, and 22.61±0.50% SSW singleton Macro-F1. Corresponding LogMel results are 56.66±2.68%, 65.13±0.29%, 24.99±4.23%, and 16.33±1.61%. The differences of means are 4.96, 3.23, 7.79, and 6.28 percentage points, respectively. These are descriptive improvements on observed development collections, not claims of statistical significance or independent confirmation.

Raw stacking does not produce the same behavior: its INT8 DB3V Macro-F1 is 64.04±4.13% and SSW Top-1 is 19.29±5.44%. Standardized same-frame fusion is therefore a promising candidate. However, standardized LogMel-only and PCEN-only controls have not yet been trained under the final matched protocol. The current comparison cannot attribute the gain uniquely to feature complementarity rather than normalization, optimization, or quantization effects.

Three-frame early fusion reaches 67.74±3.54% DB3V Macro-F1 and 26.67±6.61% SSW Top-1 under INT8, below same-frame fusion in both means. Three-frame residual injection improves over its same-frame residual counterpart in mean scores but has substantial seed variability; it also remains below standardized same-frame early fusion on these metrics. Additional local context is consequently not supported as a general improvement by the present evidence.

The standardized fusion file is 50,272 bytes, only 288 bytes larger than the single-feature file, while its parameter count increases by 288. File size and parameter count omit feature extraction, activations, tensor-arena allocation, and execution time. They do not establish that the full pipeline fits a particular board or processes audio in real time.

As a same-source FP32 architecture reference, TDNN-BN obtains 70.57±2.59% DB3V Macro-F1 with 4,526,456 parameters, compared with 70.08±1.10% and 30,344 parameters for standardized fusion. The TDNN is approximately 149 times larger in parameter count. Its statistical-pooling conversion retains floating-point operations, so its attempted exports are excluded from the strict-INT8 comparison. Public pretrained EfficientNet-B1-XCL achieves higher SSW scores under a different data and input budget; unresolved pretraining overlap prevents interpreting that comparison as a controlled architectural effect.

The source-recording class diagnostic also identifies uneven gains. Under INT8, American Redstart remains the lowest-F1 class for standardized fusion in both Xeno validation (38.41%) and DB3V (38.42%). Brown Creeper improves from 50.12% to 59.70% on DB3V, whereas Red-winged Blackbird changes only from 77.35% to 77.50%. These class-wise means guide balanced error review; they do not identify background noise or geographical variation as the cause. Full source-class diagnostics are supplied in [class_diagnosis.md](evidence/class_diagnosis.md).

## 6. Limitations and Next Validation

The nine-class extension defines Other as verified absence of all eight targets in each selected segment. Twelve non-target-species recordings are currently candidates only; focal-species labels cannot certify target absence. There are no nine-class scientific results, and no present false-alarm estimate for target-absent soundscapes.

Before submission, the final study requires matched normalization and capacity controls, complete MLP/CNN seed repetitions, source-clustered paired uncertainty estimates, and a method-frozen independent confirmation set. Current model, frontend, and firmware hashes must be bound to board replay, peak-memory, and full-pipeline latency measurements. Historical board parity and fixed demo playback cannot establish those properties for the current model.

## 7. Conclusion

The existing eight-target experiments identify independently standardized same-frame feature fusion as a compact candidate that retains favorable development-set behavior after strict INT8 conversion. They do not establish an advantage for additional PCEN frames or residual fusion, nor a new architectural mechanism. A controlled nine-class study and independent deployment validation are required to extend this observation into a stronger paper claim.

## References

[1] Y. Zhang, N. Suda, L. Lai, and V. Chandra. *Hello Edge: Keyword Spotting on Microcontrollers*. 2017. https://arxiv.org/abs/1711.07128

[2] Y. Wang, P. Getreuer, T. Hughes, R. F. Lyon, and R. A. Saurous. *Trainable Frontend for Robust and Far-Field Keyword Spotting*. ICASSP, 2017. https://research.google/pubs/trainable-frontend-for-robust-and-far-field-keyword-spotting/

[3] *BirdSet: A Large-Scale Dataset for Audio Classification in Avian Bioacoustics*. ICLR, 2025. https://proceedings.iclr.cc/paper_files/paper/2025/hash/484d254ff80e99d543159440a06db0de-Abstract-Conference.html
