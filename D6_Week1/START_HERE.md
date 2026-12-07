> 更新（2026-12-07）：A9、PyTorch FP32 與 hello-IP 已收到板上 PASS 證據，見儲存庫根目錄 README 與 `evidence/week1/`。以下保留重跑操作指南。

# D6 第一週操作指南

第一週準備 D6 論文介紹（另附約 5 分鐘練習稿；不是老師指定的時長），在 PYNQ-Z2 的 ARM CPU 上跑軟體基準，並完成一個通過 C/RTL 協同模擬的 hello-IP overlay。週末檢查用的重點是**板上基準數字和 Block Design**。用 `week1_checkin.md` 彙整。

| 檔案 | 用途 |
|---|---|
| `paper_5min.md` | Fradi 等人原論文的分段講稿 |
| `a9_baseline.py` 與 `a9/` | 只用 CPU 的 A11 至 D6 基準。已附 23 筆測試紀錄的單導程資料與權重 |
| `hello_ip/` | 32-bit 串流加一 IP、testbench、HLS 合成與協同模擬腳本、板上驗證程式 |
| `reports/host_validation.json` | 一般電腦上的驗證結果，方便比對 |
| `week1_checkin.md` | 第一週檢查用的填寫範本 |

## 1. 在 PYNQ-Z2 跑 ARM 基準

這一步只用你現有的 PYNQ 系統，**不用先做 Vivado、不用載入 overlay、不用碰 SD 卡**。

1. 接上板子的電源和你上課用的網路，開啟平常的 PYNQ Jupyter 首頁。
2. 在首頁檔案區上傳整份 `D6_Week1.zip`。記下上傳的目錄。如果 Jupyter 顯示第二次 **Upload** 確認按鈕，按下確認。
3. 開啟 Jupyter 的 **Terminal**。如果 ZIP 不在目前這層，先用 `cd` 進上傳目錄。依序執行下列命令。

   ```bash
   ls D6_Week1.zip
   python3 -m zipfile -e D6_Week1.zip .
   cd D6_Week1
   python3 a9_baseline.py --mode quick
   ```

   `quick` 使用完整的 MIT-BIH 第 200 筆記錄，先確認板上的 ARM 函式庫能正常跑。成功時會顯示 `armv7l` 或相應的 ARM 架構字樣，並輸出 `reports/baseline_quick.json`。若板上無法載入附的 ARM 函式庫，程式會嘗試以板上現有的 `g++` 編譯。

4. 快速測試成功後，跑同一套模型的完整基準。以下範例重複三次，採總處理時間的中位數。

   ```bash
   python3 a9_baseline.py --mode full --repeat 3
   ```

5. 從 Jupyter 下載 `reports/baseline_full.json`。保留裝置名稱、正確拍數、端到端比例和毫秒數。測試時間包含從已在記憶體的 ECG 做 QRS 偵測、切片、RR 與分類，資料讀檔、暖機和用標註算分的時間排除。完整測試有 **51,662** 個可評估的參考心搏。在電腦驗證時，**51,431** 拍成功配對，**47,683** 拍成功找到並分對。板上的時間由你執行後填入。

如果找不到 `python3` 或 NumPy、函式庫載入失敗，請先保留第一個錯誤。正常的板載 Python 環境通常已含 NumPy。程式沒有用 PyTorch、網路下載或 FPGA driver。

## 2. 在電腦跑 hello-IP 的 HLS 與 C/RTL 協同模擬

1. 在 Windows 把 ZIP 另外解壓到短路徑，例如 `C:\\fpga\\D6_Week1`。先開啟已載入 AMD Vitis 工具環境的終端。若用一般 CMD，要先執行安裝目錄提供的 `settings64.bat`。
2. 在 CMD 切到專案資料夾。

   ```bat
   cd /d C:\fpga\D6_Week1
   ```

3. 依安裝工具選一條指令。舊版 Vitis HLS 例如 2023.1 使用第一條，新版 Vitis 例如 2024.2 使用第二條。

   ```bat
   vitis_hls -f hello_ip/run_hello_hls.tcl
   ```

   ```bat
   vitis-run --mode hls --tcl hello_ip/run_hello_hls.tcl
   ```

4. 腳本依序做 **C simulation → C synthesis → C/RTL co-simulation（XSim）→ Export IP**。一般 C 模擬印出 `HELLO IP: PASS` 之後，還要等 **Stage 3** 完成，確認 **C/RTL Co-simulation report** 顯示 Verilog **Pass**，並留存畫面或報告。報告通常在 `hello_ip/build_hello/solution1/sim/report/`。匯出的 IP 通常在 `hello_ip/build_hello/solution1/impl/ip/`，該目錄應含 `component.xml`。
5. 如要在 GUI 自己重做，建立 HLS Component 或 Project，Design source 加入 `hello_ip.cpp`，Top function 填 `hello_ip`，Test Bench 加入 `test_hello_ip.cpp`。Part 用 `xc7z020clg400-1`，Clock period 設 10 ns，Flow 選 **Vivado IP**。在 GUI 依序執行 C Simulation、C Synthesis、C/RTL Co-Simulation（Verilog、XSim），再 Package 或 Export 成 **Vivado IP Catalog**。保留兩個標頭在相同資料夾。

[AMD C/RTL 協同模擬指令](https://docs.amd.com/r/2023.1-English/ug1399-vitis-hls/cosim_design) · [2023.1 的命令列](https://docs.amd.com/r/2023.1-English/ug1399-vitis-hls/vitis_hls-Command) · [2024.2 的命令列](https://docs.amd.com/r/2024.2-English/ug1399-vitis-hls/vitis-v-and-vitis-run-Commands)

## 3. 在 Vivado 做 hello-IP 的 Block Design

### 建專案與加 IP

1. 開啟 Vivado，選 **Create Project → RTL Project**。在 **Boards** 選 **PYNQ-Z2**。如果清單沒有這塊板，先安裝 PYNQ-Z2 board files，重新啟動 Vivado 後再選。
2. 到 **Project Settings → IP → Repository**，加入前一步匯出的 `hello_ip/build_hello/solution1/impl/ip/`，按 **OK**。
3. 在 **IP Integrator → Create Block Design** 建立 `design_1`。按 **Add IP** 加入 **ZYNQ7 Processing System**，按 **Run Block Automation** 套用板卡 preset，讓 **DDR** 和 **FIXED_IO** 成為外部連線。
4. 雙擊 Zynq。在 **PS-PL Configuration** 確認 **M_AXI_GP0** 開啟，並在 **HP Slave AXI Interface** 開啟 **S_AXI_HP0**。在 Clock Configuration 確認 **FCLK_CLK0** 作為本設計時脈，開始可以選 **100 MHz**。
5. 加入 **AXI DMA**，instance 名稱用 `axi_dma_0`。雙擊打開設定，取消 **Enable Scatter Gather Engine**，保持 **Read/MM2S** 和 **Write/S2MM** 兩邊啟用。兩個串流寬度（Stream Data Width）設為 **32 bit**，Micro DMA 關閉。
6. 從 IP Catalog 加入 `hello_ip`，instance 名稱用 `hello_ip_0`。

### 按下表接線

先拉兩條串流，再用 **Run Connection Automation** 連 AXI 控制與 DDR 的 interconnect。PS 的控制和記憶體通道分開。

| 起點 | 終點 | 用途 |
|---|---|---|
| `axi_dma_0/M_AXIS_MM2S` | `hello_ip_0/input` | 把 DDR 資料送進 IP |
| `hello_ip_0/output` | `axi_dma_0/S_AXIS_S2MM` | 把結果存回 DDR |
| `processing_system7_0/M_AXI_GP0` | 透過 interconnect 接 DMA 的 `S_AXI_LITE` 與 hello-IP 的 `s_axi_control` | ARM 設定 DMA 和資料筆數 |
| DMA 的 `M_AXI_MM2S`、`M_AXI_S2MM` | 透過 interconnect 接 Zynq 的 `S_AXI_HP0` | DMA 讀寫 DDR |
| Zynq 的 `FCLK_CLK0` | DMA、hello-IP、interconnect 與 Processor System Reset 的相關 clock | 使用同一時脈 |

檢查 PS 的 `FCLK_RESET0_N` 經 Processor System Reset 分配重置信號，hello-IP 的 `ap_rst_n` 與 DMA 的 `axi_resetn` 接 active-low 的 peripheral reset。接好後，在 **Address Editor** 按 **Assign All**，再用 **Validate Design**。畫面上要看得到 Zynq、DMA、hello-IP 和這兩條串流。**截一張 Block Design 圖做第一週證據。**

### 產出 overlay 並在板子確認

1. 在 **Sources** 右鍵 `design_1.bd`，選 **Create HDL Wrapper**，讓 Vivado 管理 wrapper。
2. 按 **Generate Bitstream**。成功後，在實作輸出找到 `design_1_wrapper.bit`，在 Block Design 的 `hw_handoff` 找到 `design_1.hwh`。Vivado 版本不同會放在 `project.gen` 或 `project.srcs` 下，請取自同一次建置。
3. 重新命名為 `hello.bit` 和 `hello.hwh`，兩個檔案都上傳到板子上的 `D6_Week1/hello_ip/`。
4. 在板子的 Jupyter Terminal 切到 `D6_Week1` 根目錄，執行下列命令。若 Jupyter 不在板上，這一格會找不到 PYNQ driver。

   ```bash
   python3 hello_ip/board_hello.py
   ```

   正確結果會列出輸入和輸出，最後一行是 `PYNQ hello-IP: PASS`。保留畫面。發生 timeout 時，先確認兩條串流方向、DMA 使用 Simple Mode 和時脈／reset 接線，再用第一個錯誤定位。

[安裝 PYNQ-Z2 板卡檔](https://pynq.readthedocs.io/en/latest/overlay_design_methodology/board_settings.html) · [PYNQ DMA 與 TLAST](https://pynq.readthedocs.io/en/v3.1/pynq_libraries/dma.html) · [載入 bitstream 和 HWH](https://pynq.readthedocs.io/en/latest/pynq_overlays/loading_an_overlay.html)

## 驗證狀態與資料來源

已在一般電腦跑通基準程式，以及使用等效 C++ 串流測試介面的 hello-IP 封包測試。ARM 函式庫已交叉編譯，確認為 Cortex-A9 的 32-bit ARM hard-float 檔案。實際 PYNQ-Z2 的計時、AMD XSim 的 C/RTL 協同模擬、Vivado Block Design 與板上 DMA 仍待上述步驟完成。

專案所附的單導程測試資料及標註來自 Moody & Mark 的 MIT-BIH Arrhythmia Database v1.0.0，取自 PhysioNet，適用 Open Data Commons Attribution License v1.0。201 和 202 來自同一人，均在測試組。 [資料來源](https://physionet.org/content/mitdb/1.0.0/) · [ODC-BY 1.0 授權](https://opendatacommons.org/licenses/by/1-0/)
