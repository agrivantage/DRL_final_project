# cbt_xgb_model.py
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib

def train_xgb_model(data_path: str, model_output_path: str):
    """
    讀取資料、訓練 XGBoost CBT 模型，並匯出模型
    :param data_path: CSV 檔路徑
    :param model_output_path: 訓練完成模型輸出路徑 (.pkl)
    """
    # 讀取資料
    data_df = pd.read_csv(data_path)
    print(f"資料集大小: {data_df.shape}")

    # 特徵與目標
    features = ['temperature_C', 'humidity', 'THI']
    target = 'cbt'

    X = data_df[features]
    y = data_df[target]

    # 分訓練/測試集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 建立 XGBoost 回歸模型
    model = XGBRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42
    )

    # 訓練
    model.fit(X_train, y_train)
    print("✅ 模型訓練完成")

    # 預測測試集
    y_pred = model.predict(X_test)

    # 評估
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"Test MSE: {mse:.4f}")
    print(f"Test R2 Score: {r2:.4f}")

    # 匯出模型
    joblib.dump(model, model_output_path)
    print(f"✅ 模型已儲存到 {model_output_path}")

def load_xgb_model(model_path: str):
    """
    載入已訓練好的 XGBoost 模型
    :param model_path: 模型檔路徑 (.pkl)
    :return: 已載入的模型物件
    """
    model = joblib.load(model_path)
    print(f"✅ 模型已從 {model_path} 載入")
    return model

# 如果直接執行 (而不是 import)
if __name__ == "__main__":
    data_file = 'processed_final_state_df.csv'         # ✅ 你的 CSV 檔路徑
    output_model = 'models/cbt_xgb_model.pkl'  # ✅ 輸出模型檔路徑
    train_xgb_model(data_file, output_model)
