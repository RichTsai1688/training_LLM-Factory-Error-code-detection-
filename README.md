# 工廠電腦錯誤碼資料集 LLM 訓練專案DEMO

本專案旨在將一個包含 Windows 系統錯誤碼的純文字檔案 (`data.txt`)，轉換為適用於大型語言模型 (LLM) 微調的結構化 Hugging Face 資料集，並進行訓練。

## 專案結構

-   `data.txt`: 原始資料檔案，包含錯誤碼、錯誤名稱及其中文描述。
-   `create_initial_dataset.py`: 解析 `data.txt` 並建立初始 Hugging Face 資料集的腳本。輸出為 `Error_codes_dataset` 資料夾。
-   `format_llm_dataset.py`: 將初始資料集轉換為 LLM 訓練所需格式 (`{'task': ..., 'input': ..., 'expected_output': ...}`) 的腳本。輸出為 `llm_training_dataset` 資料夾。
-   `app.py`: 一個使用 Streamlit 建立的簡易資料集檢視器，可用於檢查 `Error_codes_dataset`。
-   `test_loaddataset.py`: 一個用於測試載入最終 `llm_training_dataset` 的腳本。

## 環境設定

1.  **建立虛擬環境**
    建議使用虛擬環境來管理專案的相依套件。

    ```bash
    python -m venv .venv
    source .venv/bin/activate  # macOS/Linux
    # .\.venv\Scripts\activate  # Windows
    ```

2.  **安裝所需套件**
    建立 `requirements.txt` 檔案後，您可以透過以下指令一次安裝所有必要的套件。

    ```bash
    pip install -r requirements.txt
    ```

## 使用方法

請依照以下順序執行腳本以完成資料處理流程。

1.  **建立初始資料集**
    此腳本會讀取 `data.txt` 並建立一個名為 `Error_codes_dataset` 的基礎資料集。

    ```bash
    python create_initial_dataset.py
    ```

2.  **格式化為 LLM 訓練資料集**
    此腳本會讀取 `Error_codes_dataset` 並將其轉換為適用於 LLM 訓練的格式，儲存於 `llm_training_dataset`。

    ```bash
    python format_llm_dataset.py
    ```

3.  **(可選) 檢視資料集**
    您可以執行 `app.py` 來啟動一個網頁介面，以視覺化的方式查看 `Error_codes_dataset` 的內容。

    ```bash
    streamlit run app.py
    ```

4.  **(可選) 測試載入最終資料集**
    執行此腳本以確認 `llm_training_dataset` 可以被成功載入。

    ```bash
    python test_loaddataset.py
    ```

## 最終資料集格式

`llm_training_dataset` 中的每一筆資料都包含以下三個欄位：

-   `task`: 給予 LLM 的指令，說明任務目標。
-   `input`: 提供給模型的輸入，此處為錯誤碼的名稱 (例如 `ERROR_SUCCESS`)。
-   `expected_output`: 模型應生成的目標輸出，格式為 JSON 字串 (例如 `{"description": "作業已成功完成。"}`)。

## LLM 微調 (Gemma-270)

`Gemma3_(270M).ipynb` 是一個 Jupyter Notebook，用於對 `google/gemma-2b` 模型進行微調，使其能夠理解並回應 Windows 錯誤碼的查詢。

### 目標

將 `gemma-2b` 模型微調，使其能夠根據輸入的錯誤碼名稱，生成對應的 JSON 格式錯誤描述。

### 核心技術

-   **模型**: `google/gemma-2b`
-   **微調技術**: QLoRA (4-bit Quantization with Low-Rank Adaptation)
-   **函式庫**: `transformers`, `datasets`, `accelerate`, `bitsandbytes`, `peft`, `trl`

### 主要步驟

1.  **環境設定**: 安裝所有必要的 Python 函式庫。
2.  **載入資料集**: 從本地磁碟載入 `llm_training_dataset`。
3.  **模型與 Tokenizer 載入**: 載入 `gemma-2b` 基礎模型和對應的 Tokenizer，並設定 4-bit 量化。
4.  **LoRA 設定**: 設定 PEFT (Parameter-Efficient Fine-Tuning) 的 LoRA 參數。
5.  **訓練器設定**: 使用 `SFTTrainer` 設定訓練參數，包括學習率、批次大小、優化器等。
6.  **模型訓練**: 啟動訓練過程。
7.  **模型儲存與合併**: 將訓練好的 LoRA 適配器與基礎模型合併，並儲存為一個新的微調後模型。
8.  **推論**: 提供範例程式碼，展示如何使用微調後的模型進行預測。

