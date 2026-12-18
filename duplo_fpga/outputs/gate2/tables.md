### Localization accuracy on the 1,000-image test split (FP32, measured)

| Config | mm / input px | Mean (mm) | Median | p95 | Max | > 5 mm | > 10 mm | Mean (px) | Orientation mean / p95 / max (deg) | Box IoU | Det. precision / recall | Decode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| narrow128 | 2.02 | 0.152 | 0.139 | 0.310 | 0.535 | 0.0 % | 0.0 % | 0.075 | 0.84 / 2.09 / 3.98 | 0.935 | 1.000 / 1.000 | refine3x3 |
| full128 | 3.70 | 0.368 | 0.340 | 0.763 | 1.161 | 0.0 % | 0.0 % | 0.100 | 1.21 / 3.12 / 5.46 | 0.914 | 1.000 / 1.000 | refine3x3 |
| full160 | 2.96 | 0.302 | 0.280 | 0.595 | 1.080 | 0.0 % | 0.0 % | 0.102 | 1.11 / 2.80 / 4.05 | 0.912 | 1.000 / 1.000 | refine3x3 |
| full192 | 2.46 | 0.243 | 0.231 | 0.474 | 0.880 | 0.0 % | 0.0 % | 0.098 | 0.99 / 2.49 / 4.38 | 0.912 | 1.000 / 1.000 | refine3x3 |

### Red vs blue (test split, FP32)

| Config | Red mean / p95 / max (mm) | Blue mean / p95 / max (mm) | Red orient. mean (deg) | Blue orient. mean (deg) | Red > 5 mm | Blue > 5 mm |
|---|---|---|---|---|---|---|
| narrow128 | 0.155 / 0.311 / 0.467 | 0.150 / 0.305 / 0.535 | 0.78 | 0.91 | 0.0 % | 0.0 % |
| full128 | 0.347 / 0.725 / 1.131 | 0.389 / 0.794 / 1.161 | 1.23 | 1.19 | 0.0 % | 0.0 % |
| full160 | 0.280 / 0.561 / 0.909 | 0.323 / 0.656 / 1.080 | 1.08 | 1.14 | 0.0 % | 0.0 % |
| full192 | 0.234 / 0.465 / 0.880 | 0.251 / 0.483 / 0.721 | 0.98 | 0.99 | 0.0 % | 0.0 % |

### Robustness subsets (FP32; not used for training or model selection)

| Config | Empty scenes: false detections | Empty: max confidence | Arm occlusion (15–95 % visible): median / p95 (mm), recall | Occl. 15–40 % visible: median (mm), recall | Shifted lighting: mean / p95 / max (mm) |
|---|---|---|---|---|---|
| narrow128 | 0 / 200 | 0.025 | 4.56 / 82.68, 23.50% | 8.06, 0.03 (n=109) | 0.274 / 0.664 / 1.412 |
| full128 | 0 / 200 | 0.028 | 14.17 / 150.16, 21.50% | 89.76, 0.01 (n=85) | 0.631 / 1.852 / 3.377 |
| full160 | 0 / 200 | 0.026 | 20.21 / 178.87, 14.50% | 87.85, 0.00 (n=85) | 0.758 / 3.444 / 6.357 |
| full192 | 0 / 200 | 0.021 | 9.61 / 157.74, 21.50% | 83.32, 0.00 (n=85) | 0.657 / 2.812 / 5.692 |

### Pick-and-place, 100 unseen scenes per config (50 red / 50 blue), one CNN shot with the arm parked (measured)

| Config | Precision | Success | Red | Blue | Grasp success | Missed grasps | Centre error > 10 mm | Orientation > 35° | Planning failures | Oracle on same scenes | Avg completion (s, sim) | Failure causes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| narrow128 | FP32 | 100% | 100% | 100% | 100% | 0 | 0 | 0 | 0 | 100% | 5.35 | none |
| narrow128 | INT8 | 100% | 100% | 100% | 100% | 0 | 0 | 0 | 0 | 100% | 5.35 | none |
| full128 | FP32 | 100% | 100% | 100% | 100% | 0 | 0 | 0 | 0 | 100% | 5.58 | none |
| full128 | INT8 | 100% | 100% | 100% | 100% | 0 | 0 | 0 | 0 | 100% | 5.58 | none |
| full160 | FP32 | 100% | 100% | 100% | 100% | 0 | 0 | 0 | 0 | 100% | 5.58 | none |
| full160 | INT8 | 100% | 100% | 100% | 100% | 0 | 0 | 0 | 0 | 100% | 5.58 | none |
| full192 | FP32 | 100% | 100% | 100% | 100% | 0 | 0 | 0 | 0 | 100% | 5.58 | none |
| full192 | INT8 | 100% | 100% | 100% | 100% | 0 | 0 | 0 | 0 | 100% | 5.58 | none |

### FP32 vs INT8 (post-training quantisation, integer-exact emulation; test split)

| Config | Calibration | FP32 mean / p95 / max (mm) | INT8 mean / p95 / max (mm) | FP32 orient. mean (deg) | INT8 orient. mean (deg) | FP32 P&P | INT8 P&P |
|---|---|---|---|---|---|---|---|
| narrow128 | max | 0.152 / 0.310 / 0.535 | 0.213 / 0.405 / 0.632 | 0.84 | 0.87 | 100% | 100% |
| full128 | max | 0.368 / 0.763 / 1.161 | 0.455 / 0.902 / 1.412 | 1.21 | 1.21 | 100% | 100% |
| full160 | max | 0.302 / 0.595 / 1.080 | 0.443 / 0.857 / 1.359 | 1.11 | 1.15 | 100% | 100% |
| full192 | max | 0.243 / 0.474 / 0.880 | 0.514 / 0.876 / 1.390 | 0.99 | 1.01 | 100% | 100% |

### Training (measured on the RTX 5060 Laptop GPU; identical settings for every config)

| Config | Total training time | Epochs run (best) | Mean epoch | Mean step | Samples / s | GPU util. (mean, whole GPU) | GPU memory used (max, whole GPU) | PyTorch peak alloc. | Checkpoint size |
|---|---|---|---|---|---|---|---|---|---|
| narrow128 | 86 s | 50 (46) | 1.66 s | 13.3 ms | 5637 | 45 % | 4381 MiB | 668 MiB | 69.1 KiB |
| full128 | 95 s | 50 (46) | 1.84 s | 14.7 ms | 4544 | 29 % | 4304 MiB | 668 MiB | 69.1 KiB |
| full160 | 121 s | 50 (49) | 2.32 s | 18.6 ms | 3945 | 55 % | 4622 MiB | 1042 MiB | 69.1 KiB |
| full192 | 106 s | 50 (46) | 2.02 s | 16.2 ms | 4193 | 62 % | 4999 MiB | 1500 MiB | 69.1 KiB |

Parameters (identical for every config, the network is fully convolutional): **15,632 trainable** (15,448 conv weights + 176 BN scale/shift + 8 head biases; plus 176 BN running statistics). **Deployed after BN folding: 15,544** = 15,448 weights + 96 biases.

### Hardware estimates per config (THEORETICAL — computed, not synthesised)

| Config | MACs / inference | INT8 weights | Bias + quant. metadata | Activations: input / act1 / act2 / act3 / act4 (bytes) | Peak ping-pong pair | BRAM18 (of 100): A full buffers / B streamed input / C line-buffered | Ideal latency, 64 PE | 64 PE at 50 % util. | 8×8 mapping example | UART image (1 Mbaud) | Image + compute + result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| narrow128 | 5,668,864 | 15,448 B | 684 B | 49,152 / 32,768 / 16,384 / 8,192 / 8,192 | 81,920 B | 48 / 35 / 43 | 0.886 ms | 1.772 ms | 1.116 ms (79% util.) | 492 ms | 494 ms |
| full128 | 5,668,864 | 15,448 B | 684 B | 49,152 / 32,768 / 16,384 / 8,192 / 8,192 | 81,920 B | 48 / 35 / 43 | 0.886 ms | 1.772 ms | 1.116 ms (79% util.) | 492 ms | 494 ms |
| full160 | 8,857,600 | 15,448 B | 684 B | 76,800 / 51,200 / 25,600 / 12,800 / 12,800 | 128,000 B | 80 / 59 / 43 | 1.384 ms | 2.768 ms | 1.744 ms (79% util.) | 768 ms | 771 ms |
| full192 | 12,754,944 | 15,448 B | 684 B | 110,592 / 73,728 / 36,864 / 18,432 / 18,432 | 184,320 B | 104 / 75 / 51 | 1.993 ms | 3.986 ms | 2.511 ms (79% util.) | 1106 ms | 1110 ms |

#### Compute-only performance at 100 MHz (THEORETICAL), per PE count

| Config | PEs | Peak GMAC/s | Ideal cycles | Ideal latency | Latency at 75 / 50 / 25 % util. | Compute-only FPS at 100 / 75 / 50 / 25 % |
|---|---|---|---|---|---|---|
| full128 | 1 | 0.1 | 5,668,864 | 56.689 ms | 75.585 / 113.377 / 226.755 ms | 18 / 13 / 9 / 4 |
| full128 | 4 | 0.4 | 1,417,216 | 14.172 ms | 18.896 / 28.344 / 56.689 ms | 71 / 53 / 35 / 18 |
| full128 | 16 | 1.6 | 354,304 | 3.543 ms | 4.724 / 7.086 / 14.172 ms | 282 / 212 / 141 / 71 |
| full128 | 32 | 3.2 | 177,152 | 1.772 ms | 2.362 / 3.543 / 7.086 ms | 564 / 423 / 282 / 141 |
| full128 | 64 | 6.4 | 88,576 | 0.886 ms | 1.181 / 1.772 / 3.543 ms | 1129 / 847 / 564 / 282 |
| full160 | 1 | 0.1 | 8,857,600 | 88.576 ms | 118.101 / 177.152 / 354.304 ms | 11 / 8 / 6 / 3 |
| full160 | 4 | 0.4 | 2,214,400 | 22.144 ms | 29.525 / 44.288 / 88.576 ms | 45 / 34 / 23 / 11 |
| full160 | 16 | 1.6 | 553,600 | 5.536 ms | 7.381 / 11.072 / 22.144 ms | 181 / 135 / 90 / 45 |
| full160 | 32 | 3.2 | 276,800 | 2.768 ms | 3.691 / 5.536 / 11.072 ms | 361 / 271 / 181 / 90 |
| full160 | 64 | 6.4 | 138,400 | 1.384 ms | 1.845 / 2.768 / 5.536 ms | 723 / 542 / 361 / 181 |
| full192 | 1 | 0.1 | 12,754,944 | 127.549 ms | 170.066 / 255.099 / 510.198 ms | 8 / 6 / 4 / 2 |
| full192 | 4 | 0.4 | 3,188,736 | 31.887 ms | 42.516 / 63.775 / 127.549 ms | 31 / 24 / 16 / 8 |
| full192 | 16 | 1.6 | 797,184 | 7.972 ms | 10.629 / 15.944 / 31.887 ms | 125 / 94 / 63 / 31 |
| full192 | 32 | 3.2 | 398,592 | 3.986 ms | 5.315 / 7.972 / 15.944 ms | 251 / 188 / 125 / 63 |
| full192 | 64 | 6.4 | 199,296 | 1.993 ms | 2.657 / 3.986 / 7.972 ms | 502 / 376 / 251 / 125 |

(narrow128 has exactly the same workload as full128.)

### Targets (mean < 2 mm, p95 < 5 mm, pick-and-place ≥ 95 %)

| Config | Workspace | Input | Meets targets, FP32 | Meets targets, INT8 |
|---|---|---|---|---|
| narrow128 | narrow | 128 | yes | yes |
| full128 | full | 128 | yes | yes |
| full160 | full | 160 | yes | yes |
| full192 | full | 192 | yes | yes |

Selection rule (from the Gate 2 brief): lowest input resolution that meets all three targets in FP32 and INT8; full workspace preferred at equal resolution. **Result: full128**
