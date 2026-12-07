# G5_A Week 1 check-in — 7 December 2026

Current results, team responsibilities and limitations are recorded in the [repository README](../README.md).

- [x] Cortex-A9 ECG pipeline benchmark: 23 records, 74.825 s median total, 1.447 ms per detected beat.
- [x] Actual PyTorch FP32 A9 CNN baseline: 2.370 ms/beat, 1,024-beat fixture.
- [x] Native FP32/QAT A9 CNN baselines: 1.028 / 0.593 ms/beat.
- [x] Full FP32/PTQ/QAT accuracy reports, including confusion matrices and per-class recall.
- [x] hello-IP C/RTL co-simulation PASS and Vivado block-design screenshot.
- [x] hello-IP board test PASS, including signed integer boundary cases.
- [x] English project-card and Week 1 progress slides prepared.
- [x] Repository created: https://github.com/xieyanjia/G5_A_D6_PYNQ_ECG.
- [ ] Upload matching `hello.bit`, `hello.hwh` and the Vivado project archive/reconstruction files.
- [ ] Supply the original PyTorch A9 benchmark runner.
- [ ] Deploy and measure the full CNN on FPGA in the next stage.

Original board evidence is retained under `../evidence/week1/`. The included software model is a compact two-convolution adaptation of the reference topic.
