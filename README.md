# G5_A — D6 ECG Classification on PYNQ-Z2

An embedded systems course project combining QRS detection, 187-sample ECG beat windows, two RR features, and a compact quantized 1D CNN. Updated: 7 December 2026 (Taiwan).

## Team

| Student | ID | Responsibilities |
|---|---|---|
| 謝言佳 | 1131425 | HLS/Vivado integration, DMA, Python driver, board verification |
| 張芷瑜 | 1131512 | ECG preprocessing, model training, quantization, accuracy evaluation |
| 李佳哲 | 1121557 | Documentation, evidence collection, demo and presentation support |

## Week 1 status

- Completed: CPU ECG pipeline benchmark on PYNQ-Z2; FP32/PTQ/QAT accuracy comparison on the held-out test set; native FP32/QAT and real PyTorch FP32 Cortex-A9 timings.
- Completed: hello-IP HLS C/RTL co-simulation, Vivado block design, and PYNQ board verification.
- Pending: full QRS/CNN FPGA deployment, FPGA performance/resource measurements, and the actual Vivado project/overlay backup files.

**The working FPGA demonstration is a 32-bit add-one hello-IP. The full CNN is not yet deployed to the FPGA.** Our model has two convolutional layers and is an adaptation, not a reproduction of the eight-layer D6 reference network.

## Repository contents

| Path | Contents |
|---|---|
| `D6_Week1/` | CPU ECG benchmark, 23 held-out MIT-BIH records, PTQ weights, hello-IP sources and HLS script |
| `D6_Week1_Model/` | FP32/PTQ/QAT models, training/export scripts, native CPU kernels, 1,024-beat timing fixture, full accuracy reports |
| `D6_PYNQ_ECG/` | Initial data preparation, training/evaluation pipeline, and draft QRS/PTQ CNN stream IPs for later work |
| `evidence/week1/` | Original uploaded board JSON reports, screenshots, PDFs and hello-IP co-simulation report |
| `presentations/` | English project-card and Week 1 progress slides |
| `DATA_SOURCES.md` | Dataset provenance, attribution and license information |

Some subdirectory instructions describe how to repeat completed steps. The status and original evidence linked here are the current record. Files named `host_*` are host verification outputs and must not be reported as Cortex-A9 timings.

## Measured Cortex-A9 results

Board: PYNQ-Z2 (XC7Z020), ARMv7; Vivado/Vitis HLS 2023.1.

| Measurement | Median | Scope and evidence |
|---|---:|---|
| PyTorch FP32 CNN | 2.370 ms/beat | Batch 1, one thread, 1,024 fixture beats, 3 repetitions; [JSON](evidence/week1/a9_pytorch_full.json) |
| Native C++ FP32 CNN | 1.028 ms/beat | Batch 1, same timing fixture, 3 repetitions; [JSON](evidence/week1/a9_model_full.json) |
| Native C++ QAT INT8 CNN | 0.593 ms/beat | Batch 1, same timing fixture, 3 repetitions; [JSON](evidence/week1/a9_model_full.json) |
| PTQ ECG CPU pipeline | 74.825 s total; 1.447 ms/detected beat | 23 records; QRS + slicing + RR + CNN; [JSON](evidence/week1/baseline_full.json) |

Pure CNN timings include Python invocation and forward inference; input conversion, I/O, preprocessing and numerical verification are excluded. Pipeline timing excludes I/O, warm-up and annotation-based scoring. These are different measurement scopes. `full` mode in the model timing report means all **1,024 fixture beats**, not all 51,662 test beats.

PyTorch board environment: Python 3.10.4, NumPy 1.23.5, torch 1.13.0a0+git7c98e70. Board logits verification passed (maximum absolute FP32 difference approximately 1.05e-5). The original PyTorch timing runner and its offline installation package are not present in this snapshot; its measured result and screenshot are retained as supplied evidence.

## Model accuracy

Full accuracy evaluation was performed on the host, using the same held-out patient-independent test split for all three models. It is separate from the 1,024-beat board timing fixture.

| Evaluation condition | FP32 | PTQ INT8 | QAT INT8 |
|---|---:|---:|---:|
| 51,662 reference-centered beats | 92.6542% | 92.6445% | 93.3065% |
| 51,431 matched automatically detected beats | 92.7378% | 92.7126% | 93.3989% |
| Detected and classified correctly / all references | 92.3232% | 92.2980% | 92.9813% |

See [model_comparison.json](D6_Week1_Model/reports/model_comparison.json) for confusion matrices, per-class recall and macro-F1. Minority-class S/F/Q recall remains low; overall accuracy alone is insufficient. QAT ran for eight epochs and selected epoch 1 using validation data only.

The board PTQ pipeline detected 51,712 beats and matched 51,431 of 51,662 references: sensitivity 99.5529%, PPV 99.4566%, and 47,683 beats detected and classified correctly.

## Run the Week 1 CPU benchmarks

Copy this repository to the board and run from its root. Board benchmarks need Python and NumPy. Included ARMv7 hard-float libraries are used on a compatible PYNQ system; the scripts can otherwise compile their native kernels with `g++`.

```bash
cd D6_Week1
python3 a9_baseline.py --mode quick
python3 a9_baseline.py --mode full --repeat 3
cd ../D6_Week1_Model
python3 a9_model_baseline.py --mode quick --repeat 3
python3 a9_model_baseline.py --mode full --repeat 3
```

Generated reports go into each subdirectory's `reports/`. Preserve `evidence/week1/` as the original submitted measurements. Running on an x86 computer produces host timings, not PYNQ timings.

For data preparation and full training/evaluation, see [the original pipeline guide](D6_PYNQ_ECG/README.md) and [the QAT guide](D6_Week1_Model/START_HERE.md). Their desktop training dependencies differ from the board runtime. The draft ECG HLS cores currently use the earlier PTQ weights; QAT integration is future work.

## Rebuild and verify hello-IP

With Vitis HLS 2023.1 available, run from `D6_Week1/`:

```bash
vitis_hls -f hello_ip/run_hello_hls.tcl
```

The script runs C simulation, synthesis, C/RTL co-simulation and IP export. Recreate the Vivado block design using [the wiring guide](D6_Week1/START_HERE.md). Use matching `hello.bit` and `hello.hwh` from the same build in `D6_Week1/hello_ip/`, then run on the board:

```bash
python3 hello_ip/board_hello.py
```

Verified data path: DDR → DMA MM2S → hello-IP → DMA S2MM → DDR. The board test passed six signed INT32 values including wraparound boundaries. The [co-simulation report](evidence/week1/hello_ip_cosim.rpt) reports Verilog PASS with latency 36–38 cycles. **This latency belongs to hello-IP, not the CNN.**

![Verified Vivado block design](evidence/week1/02_block_design.png)

## Files still needed

- Matching `hello.bit` and `hello.hwh` from the successful build.
- Vivado project archive, or reconstruction Tcl plus all required IP/configuration files.
- Original PyTorch A9 benchmark runner for exact reruns of that baseline.
- After implementation: full CNN FPGA correctness, timing, resource and power evidence.

Repository: https://github.com/xieyanjia/G5_A_D6_PYNQ_ECG. The presentation now includes this URL. The filename `paper_5min.md` identifies an optional practice script; it does not establish an instructor-mandated presentation duration.

## References

1. Fradi et al. (2024). *FPGA Implementation of a CNN Application for ECG Class Detection*. Traitement du Signal, 41(1), 179–188. https://doi.org/10.18280/ts.410114
2. Nandini & Seshikala (2025). *Efficient ECG Arrhythmia Detection on FPGA using Machine Learning and Fiducial Windowing*. ETASR, 15(2), 21100–21105. https://doi.org/10.48084/etasr.9589
3. Pan & Tompkins (1985). *A Real-Time QRS Detection Algorithm*. IEEE Transactions on Biomedical Engineering. https://doi.org/10.1109/TBME.1985.325532
4. Moody & Mark (2001). *The Impact of the MIT-BIH Arrhythmia Database*. IEEE Engineering in Medicine and Biology Magazine. https://doi.org/10.1109/51.932724
5. Jacob et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR. https://doi.org/10.1109/CVPR.2018.00286

This educational prototype has not been validated for clinical use.
