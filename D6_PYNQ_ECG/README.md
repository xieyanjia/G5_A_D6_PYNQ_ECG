> 狀態（2026-12-07）：此子目錄為初版 PTQ ECG 流程與完整 ECG IP 草稿。已完成的板上硬體是 `../D6_Week1/hello_ip/` 加一範例；本目錄的 QRS/CNN FPGA 部署尚未完成。最新 QAT 權重位於 `../D6_Week1_Model/`，不可直接把本目錄 PTQ IP 當成 QAT IP。最新整體進度以根目錄 README 為準。

# PYNQ-Z2 上的 QRS 波群偵測與量化一維 CNN 心搏分類

這是 D6 的第一版可重跑實作。輸入為公開的 MIT-BIH 心電圖。A11 軟體驗證使用將來要合成的 C++ 偵測核心。D6 使用一維卷積辨識單拍，另外取前一拍的 RR 間隔和相對近期 RR 的比例，補充波形資訊。資料、模型和偵測結果都能在一般電腦重跑。

## 先做這一步

軟體流程已經執行，權重和測試樣本都在專案內。**下一步直接做 HLS C 模擬和合成。保留你現有的 PYNQ SD 卡。**

1. 把 ZIP 解壓到不含中文的短路徑，例如 Windows 的 `C:\\fpga\\D6_PYNQ_ECG`。
2. 開啟已載入 AMD Vitis 環境的終端機，切到本專案根目錄，使用和安裝版本相符的命令。

   舊版 Vitis HLS，例如 2023.1

   ```text
   vitis_hls -f hls/run_hls.tcl
   ```

   新版 Vitis，例如 2024.2

   ```text
   vitis-run --mode hls --tcl hls/run_hls.tcl
   ```

3. 看終端機是否出現 `QRS chunked stream: PASS` 和 `CNN batch stream: PASS`。同一份 testbench 會在兩個 HLS 專案中執行。成功後，兩份合成報告在 `hls/build/<IP>/solution/syn/report/`，匯出 IP 在 `hls/build/<IP>/solution/impl/ip/`。
4. 如果指令找不到，先查你電腦安裝的 **Vivado 和 Vitis/HLS 版本**。如果合成失敗，保留第一個錯誤和前後幾行。收到 `PASS` 後，還要看兩份合成報告的估計資源與時序，才能確認實際板上設定。腳本目前以 **XC7Z020CLG400-1、100 MHz** 作為合成目標。

[AMD Vitis HLS 2023.1 命令](https://docs.amd.com/r/2023.1-English/ug1399-vitis-hls/vitis_hls-Command) · [AMD Vitis 2024.2 命令](https://docs.amd.com/r/2024.2-English/ug1399-vitis-hls/vitis-v-and-vitis-run-Commands)

## HLS 通過後，接線與上板順序

1. 在 Vivado 建立 **PYNQ-Z2 板卡**專案，加入 ZYNQ7 Processing System，執行 Block Automation，套用板卡的 PS/DDR preset。
2. 加入兩個 HLS 輸出路徑作為 IP Repository。加入 `qrs_axis` 和 `cnn_axis`，將兩個 instance 命名為 `qrs_axis_0` 和 `cnn_axis_0`。
3. 加入兩個 AXI DMA，分別命名為 `axi_dma_qrs` 和 `axi_dma_cnn`。兩個都關閉 Scatter Gather，保留 MM2S/S2MM，兩邊串流寬度設為 32 bit，Buffer Length Register Width 選 14 bit 或以上。
4. 對每組 DMA，將 `M_AXIS_MM2S` 接到對應 IP 的 `input`，將 IP 的 `output` 接到 `S_AXIS_S2MM`。PS 的 GP0 透過 AXI interconnect 接四個控制介面。啟用 PS 的 HP0，讓兩組 DMA 的記憶體介面透過 interconnect 存取 DDR。將同一設計時脈及對應 reset 接到這些區塊。可用 Connection Automation 完成 AXI-Lite 與記憶體映射接線。
5. 在 Address Editor 分配位址，Validate Design、建立 HDL Wrapper，產生 bitstream。沿用同一次 Vivado 建置的 `.bit` 和 `.hwh`，將兩者分別改名成 `d6_ecg.bit`、`d6_ecg.hwh`。
6. 把這兩個檔案、`pynq_demo.ipynb`、`board_runtime.py`、`beat_window.py`、`integer_cnn.py` 和 `results/demo/record_200.npz` 放上 PYNQ-Z2，保留資料夾結構。在板子的 Jupyter 開啟 Notebook，先跑驗證格，再跑畫圖格。第一格會分開核對 R 峰索引、切片封包和 CNN 的 5 個整數分數。
7. 上板吻合後再做全量計時與能耗。用同一份已讀入的紀錄比較 Cortex-A9-only 與 FPGA，清楚記錄分段延遲與是否包含 DMA。能耗需使用實際 USB 功率計。Notebook 目前是功能驗證版。

[PYNQ overlay 載入](https://pynq.readthedocs.io/en/latest/pynq_overlays/loading_an_overlay.html) · [PYNQ DMA 與 TLAST](https://pynq.readthedocs.io/en/v3.1/pynq_libraries/dma.html)

## 這次的軟體結果

| 測試項目 | 結果 |
|---|---:|
| 保留測試紀錄 | 23 筆 |
| 可評估的參考心搏 | 51,662 |
| R 峰偵測靈敏度 / 陽性預測值 | 99.55% / 99.46% |
| R 峰漏拍 / 多報 | 231 / 281 |
| 已配對的自動切片，浮點 / INT8 分類準確率 | 92.74% / 92.71% |
| 已配對的自動切片，INT8 五類 macro-F1 | 0.393 |
| 偵測且分類正確，占全部參考心搏 | 47,683 / 51,662（92.30%）|
| Integer NumPy 與一般 C++ 的五個 logits 完全一致 | 1,024 / 1,024 個驗證視窗 |

INT8 在已配對的自動切片中，N、S、V、F、Q 的召回率分別為 98.20%、9.15%、75.17%、1.06%、0%。這是能驗證介面和做硬體比較的第一版。總準確率受到 N 類數量占多數的影響。

附的 record 200 驗證片段有 15 個標註心搏。本版偵測到 19 個位置，其中 15 個與參考心搏配對且分類正確。多報的 4 個位置仍會出現在展示圖，方便用來驗證前處理和分類流程。一般 C++ 的主機測試已比對兩個串流函式的資料順序、跨批次心跳狀態和 TLAST。AMD HLS 的 C 模擬與 RTL 合成，以及 Vivado／PYNQ-Z2 的板上驗證，需在實際工具與板子上執行。

## 資料怎麼經過 A11 進 D6

- **A11** 用 65 taps FIR（6–20 Hz）、差分、平方、滑動積分、動態門檻與 200 ms 不應期來找心跳。這是針對老師題目做的 Pan–Tompkins 類實作。由濾波訊號回找峰值並補償延遲，把索引換回原始波形的取樣座標。
- **ARM** 照峰值位置切成固定 187 點。每拍扣除中位數後做幅度正規化。另從前面的峰值索引算出兩個 RR 特徵。兩項特徵在同一患者記錄內個別計算。
- **D6** 用兩層 Conv1D 與一個輸出五類的全連接層。波形有 187 個 INT8 值，RR 有額外兩個 INT8 值，共 189 個數值。量化後的 CNN 有 INT8 權重與活化，累加及最終分數為 INT32。兩個 AXI 串流使用 32-bit DMA 封包，低位元帶入實際數值。前處理的 `-1` 代表該取樣點未輸出新的峰值。
- **驗證** 用資料集標註做一套乾淨切片測試，也量實際偵測後切片的結果。峰值配對容許 ±150 ms，採一對一、近距優先。起訖無法容納 187 點的心搏已排除。各類別資料量相差大，請把混淆矩陣和各類召回率與總準確率一起看。
- **切分** 使用 44 筆紀錄，排除 102、104、107、217。16 筆訓練、5 筆驗證、23 筆測試。201 和 202 來自同一人，兩筆一起在測試組。模型選擇和 S/V 輸出分數校正只看驗證組。量化校正只使用訓練資料。

## 在電腦上重跑

使用 Python 3.11 或 3.12，以及可執行的 `g++`。Windows 可使用 MinGW-w64 或在 WSL 執行軟體重現。PYNQ 板上用已備好的權重和測試資料做驗證。

```text
python -m pip install -r requirements.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

下載並解壓 [MIT-BIH 原始資料](https://physionet.org/content/mitdb/1.0.0/)。下面的 `MITDB_DIR` 換成含有 `100.hea`、`100.dat` 和 `100.atr` 的資料夾。各命令從專案根目錄執行。

```text
python ecg_data.py --data MITDB_DIR
python train.py
python evaluate.py --data MITDB_DIR
```

- `work/` 存處理後的各組視窗和一般 C++ 主機函式庫。
- `results/metrics.json` 存 R 峰指標、浮點／INT8 各類別結果與端到端指標。另附逐錄資料、混淆矩陣、訓練曲線資料及 ECG 展示圖。
- `results/cnn_float.pt` 存訓練所得參數。評估時會套用 `metrics.json` 記錄的驗證組分數校正。上板用的 `cnn_weights.hpp` 已包含該校正。
- `results/demo/record_200.npz` 與 `hls/test_vectors.hpp` 包含 MIT-BIH 第 200 筆前 10 秒的資料與預期結果。重新訓練後請重新跑 `evaluate.py`，讓這些測試檔和新權重維持一致。

## 資料與方法來源

- Moody, G. B., & Mark, R. G. (2005). *MIT-BIH Arrhythmia Database* (v1.0.0). PhysioNet. 專案附的第 200 筆波形片段與心搏標註皆出自此資料庫，適用 Open Data Commons Attribution License v1.0。 [資料與授權說明](https://physionet.org/content/mitdb/1.0.0/)
- Pan & Tompkins (1985). *A Real-Time QRS Detection Algorithm*. IEEE Transactions on Biomedical Engineering. [論文](https://doi.org/10.1109/TBME.1985.325532)
- Nandini & Seshikala (2025). A11 參考論文。 [論文](https://doi.org/10.48084/etasr.9589)
- Fradi et al. (2024). D6 參考論文。 [論文](https://doi.org/10.18280/ts.410114)
