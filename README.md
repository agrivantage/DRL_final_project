# 使用深度強化學習應用於自動化乳牛牛舍溫度控制

Automated Cow Barn Temperature Control using Deep Reinforcement Learning (DRL)

## 專案簡介

本專案旨在解決全球暖化對酪農業帶來的挑戰，特別是台灣高溫高濕環境下乳牛的熱緊迫（Heat Stress）問題。傳統的風扇灑水系統多半依賴固定規則，容易造成電力浪費或反應滯後。本研究開發一套基於深度強化學習（DRL）的自動控溫框架，透過模擬環境學習最佳控制策略，在維護乳牛福利與能源節約之間取得平衡。

## 技術架構

本專案包含資料前處理、環境模擬、代理人訓練及成效評估四個階段。

### 1. 資料集與前處理

- 資料來源：使用 MmCows 多模態資料集，涵蓋乳牛核心體溫（CBT）、溫濕度指數（THI）、天氣資料與產乳量等資訊。
- 狀態轉移模型：由於歷史資料為靜態觀測，本專案使用 XGBoost 建立轉移模型，估計 Agent 行動對牛舍環境與乳牛核心體溫的即時影響。

### 2. 強化學習環境設計（Gymnasium）

- 狀態（State）：當前核心體溫（CBT）、THI 指數與時間 / 環境資訊。
- 動作（Action）：風扇開關與強度調節，分為多個段速等級。
- 獎勵函數（Reward Function）：
  - 舒適度獎勵：根據 THI 與 CBT 變化，目標維持乳牛核心體溫於正常範圍（38.0°C - 39.2°C）。
  - 能耗懲罰：風速越高，能耗懲罰越大，以鼓勵節能控制。

### 3. 演算法實作

- DQN（Deep Q-Network）
- PPO（Proximal Policy Optimization）

### 4. 成效評估

- 使用彰化田中氣象站真實天氣資料進行模擬測試。
- 透過 XGBoost 預測模型分析不同控溫策略下的產乳表現。
- 分析乳牛在不同環境條件下的站立比率（Standing Ratio）。

## 實驗結果

本研究比較 DRL Agent 與傳統規則式控制（Rule-based Baseline）在真實天氣條件下的表現。初步結果顯示，DRL 代理人在目前設定下與傳統規則差異尚不顯著，但本專案已成功建置完整的資料處理、模擬、訓練與評估流程，可作為後續優化的重要基礎。

## 未來展望

- 優化獎勵函數設計，提升訓練效率與收斂品質。
- 擴充資料規模，納入更多氣候與牛隻資料以提升模型泛化能力。
- 細化環境設定，進一步考慮牛舍大小、風扇規格與牛隻行為模式。

## 專案結構

```text
.
|- dataset/                  # 原始資料集與分項資料
|- models/                   # 已訓練的 XGBoost 模型
|- cowbarn_env.py            # 基本強化學習環境
|- cowbarn_env_real.py       # 使用真實天氣資料的環境
|- train_rl_agent.py         # 初版 RL 訓練腳本
|- train_rl_agent_dqn.py     # DQN 訓練腳本
|- train_rl_agent_ppo.py     # PPO 訓練腳本
|- dqn_model_test.py         # DQN 模型測試
|- ppo_model_test.py         # PPO 模型測試
|- env_cbt_model.py          # CBT 預測模型訓練 / 載入
|- cbt_ankle_model.py        # 站立比例預測模型訓練 / 載入
|- cbt_milk_model.py         # 乳量預測模型訓練 / 載入
|- data_process.py           # 資料前處理
|- weather_process.py        # 天氣資料處理
|- compare.py                # 結果比較
`- utils.py                  # 共用工具函式
```

## 安裝方式

建議使用 Python 3.11。

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 使用方式

### 1. 訓練環境模型

```bash
python env_cbt_model.py
python cbt_ankle_model.py
python cbt_milk_model.py
```

### 2. 訓練 DRL Agent

```bash
python train_rl_agent_dqn.py
python train_rl_agent_ppo.py
```

### 3. 評估模型

```bash
python dqn_model_test.py
python ppo_model_test.py
python baseline_model_test.py
```

## 資料與版本控管說明

- 本 repository 已排除本機虛擬環境、快取、TensorBoard 紀錄與訓練輸出資料夾。
- 若需重新產生模擬結果圖表與輸出 CSV，可直接執行對應測試腳本。
- `dataset/` 內容來自研究使用資料，若需公開散布，請再確認原始資料集授權條款。

## 引用資訊

本專案參考的重要研究如下：

- Hillman et al. (2001): 蒸發與對流冷卻研究。
- Vu et al. (2024): MmCows 多模態資料集。
