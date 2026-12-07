> 更新（2026-12-07）：原生 FP32/QAT 與 PyTorch FP32 均已收到板上測試結果，見 `../evidence/week1/`。以下為重跑指南，非目前待辦清單。

# D6 第一週：浮點、PTQ、QAT 與 A9 純 CNN 基準

這份補充包獨立放在 `D6_Week1_Model/`，保留已跑通的 `D6_Week1/hello_ip/`。

## 已完成的模型比較

同一個 2,951 參數的模型、同一組病人獨立測試集：單導程 187 點心搏，加上兩個 RR 特徵，分類 N/S/V/F/Q。這是本專題的小型 2 層卷積 CNN，尚非 D6 原論文 8 層卷積網路的完整重現；上述數字不可直接當成原論文準確率的復現結果。QAT 使用 PyTorch 2.7.1+cpu，在一般 x86_64 電腦完成訓練與準確率評估。

| 測試條件 | Float FP32 | PTQ INT8 | QAT INT8 |
|---|---:|---:|---:|
| 51,662 個參考心搏切片 | 92.6542% | 92.6445% | 93.3065% |
| 51,431 個成功配對的自動偵測心搏 | 92.7378% | 92.7126% | 93.3989% |
| 偵測且分類正確／全部參考心搏 | 92.3232% | 92.2980% | 92.9813% |

完整結果包含混淆矩陣、每類召回率與 macro-F1，見 `reports/model_comparison.json`。少數類別 S/F/Q 的召回率仍偏低，總準確率不能代表每類表現都很好。

QAT 做了 8 個 epoch，僅用驗證集選擇第 1 個 epoch 的權重。使用固定的訓練資料校正尺度，權重與激活值為 8-bit，偏置與輸出 logits 為 INT32。驗證分數低於微調前，已保留完整訓練紀錄；本次輸出為第一週比較基準，第二週仍需改善類別泛化。對整個參考與自動切片測試集，QAT 假量化和實際整數推論的分類結果一致。

## 你需要在 PYNQ-Z2 做的步驟

1. 在 Jupyter 首頁上傳 `D6_Week1_Model.zip`，確認有按第二次 Upload。
2. 開啟板子的 Jupyter Terminal，執行：

   ```bash
   cd /home/xilinx/jupyter_notebooks
   python3 -m zipfile -e D6_Week1_Model.zip .
   cd D6_Week1_Model
   python3 a9_model_baseline.py --mode quick --repeat 3
   ```

3. 最後顯示 `A9 MODEL BASELINE: PASS` 後，再執行：

   ```bash
   python3 a9_model_baseline.py --mode full --repeat 3
   ```

4. 保存輸出截圖，從 `D6_Week1_Model/reports/` 下載 `a9_model_full.json`。

程式只用板上已有的 Python、NumPy 與附帶的 ARMv7 hard-float 函式庫，執行 CPU 推論。若找不到預編譯函式庫，會嘗試以板上 `g++` 編譯；它不會安裝套件。測試前先比對 FP32 logits 與 PyTorch 參考，以及 QAT INT32 logits 與整數參考。

## 如何解讀新的時間

- 新測試為 batch size 1，每拍分別呼叫純 CNN，重複三次取中位數；包含 Python 呼叫函式的開銷。
- 新時間排除資料讀檔、輸入切片、QRS 偵測、量化與結果檢查，FP32 與 INT8 都使用預先準備好的輸入。
- quick 測 128 拍，full 測 1,024 拍；這些是從 51,662 個參考心搏等距抽樣的固定資料。full 的意思是全部固定測試樣本，不是全部 MIT-BIH 測試心搏。程式會標示 fixture accuracy，準確率正式比較請用上方完整測試集結果。
- 先前的 1.447 毫秒／拍包含 QRS、切片、RR 和 PTQ CNN，屬於不同計時範圍。
- 所有 `host_*.json` 都是一般電腦驗證結果，板上時間須由你執行後產生；不要把 host 時間填成 A9 時間。

## 老師要求的框架仍需確認

板上已確認 Python 3.10.4、PyTorch=False、TensorFlow=False。這份可直接跑的 A9 浮點基準採用原生 C++，其結構與權重來自 PyTorch；精度比對使用 PyTorch 作參考。老師投影片寫的是 A9 基準「PyTorch / Keras」，因此還需要確認老師是否接受這個 C++ 替代方式。

可向老師說：

> My PYNQ-Z2 runs 32-bit ARMv7 Linux with Python 3.10, without PyTorch or TensorFlow. I trained and evaluated the model in PyTorch, then exported the identical FP32 network to C++ and checked its outputs against PyTorch. May I use this native C++ implementation as the A9 baseline?

若日後板上已安裝相容的 PyTorch，可用下列指令額外量 PyTorch 時間。此選項不會安裝 PyTorch：

```bash
python3 a9_model_baseline.py --mode full --repeat 3 --torch
```

## 檔案與重現

| 路徑 | 內容 |
|---|---|
| `model.py` | 浮點網路與固定 W8A8 QAT |
| `train_qat.py` | 8 個 epoch 的 QAT 與驗證集選模、測試集評估 |
| `integer_cnn.py`、`beat_window.py` | NumPy 整數參考與輸入轉換 |
| `models/source_float.pt` | 原始浮點訓練 checkpoint，尚未加上驗證校正 bias |
| `models/float.pt`、`float_weights.npz` | 這次用於比較的校正後浮點模型 |
| `models/qat.pt`、`qat_int8.npz` | 選定的 QAT 訓練 checkpoint 與整數參數 |
| `models/ptq_int8.npz` | 原有 PTQ 參數 |
| `src/` | CPU 浮點／整數核心與權重；`cnn_weights.hpp` 為 QAT 權重 |
| `lib/models_armv7hf.so` | 以 Cortex-A9 為目標交叉編譯的 CPU 函式庫 |
| `data/test_fixture.npz` | 1,024 拍固定樣本與預期 logits |
| `reports/qat_training_history.csv` | 所有 QAT epoch 的驗證結果 |
| `reports/model_comparison.json` | 完整準確率、每類召回率與混淆矩陣 |
| `reports/previous_metrics.json` | 原有結果與驗證集 bias 校正來源 |
| `reports/native_export_verification.json` | 編譯目標、核對結果與檔案 SHA256 |

完整訓練資料 `train.npz`、`val.npz`、`test.npz` 可由原專案 `D6_PYNQ_ECG/ecg_data.py` 從 MIT-BIH v1.0.0 原始檔重建。本包只附計時所需的固定測試心搏。重現 QAT 時使用已保存的原始浮點 checkpoint：

```bash
python3 train_qat.py --work /path/to/prepared_npz --float-checkpoint models/source_float.pt --previous-metrics reports/previous_metrics.json --ptq-parameters models/ptq_int8.npz --epochs 8 --threads 2
python3 export_native.py --zig /path/to/zig
```

訓練與匯出需 PyTorch 2.7.1+cpu、NumPy、g++，ARM 交叉編譯使用 Zig 0.14.1。一般使用者在板上執行基準，不必重做訓練與匯出。

資料來源：MIT-BIH Arrhythmia Database v1.0.0，PhysioNet，ODC Attribution License v1.0。記錄 201 與 202 屬同一人，均置於測試集，未與訓練或驗證集混用。

- MIT-BIH：https://physionet.org/content/mitdb/1.0.0/
- 授權：https://opendatacommons.org/licenses/by/1-0/
- PyTorch 假量化：https://docs.pytorch.org/docs/2.7/generated/torch.fake_quantize_per_tensor_affine.html

本補充包完成軟體 QAT 與 CPU 基準準備；完整 QAT CNN 的 FPGA bitstream 屬後續工作。已跑通的 hello-IP 是加一運算範例。
