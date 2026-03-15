# milk_xgb_model.py
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib

def train_daily_milk_xgb_v2(daily_summary_file: str, output_model: str):
    """
    使用每日環境匯總特徵（包含溫濕度 / THI 高低平均 & CBT）來訓練每日乳量預測模型 (10 頭牛)
    """
    # ========= ⚡️ 讀檔 =========
    df = pd.read_csv(daily_summary_file)
    print(f"資料集大小: {df.shape}")

    # ========= ⚡️ 特徵與目標 =========
    feature_cols = [
        'temperature_c_mean', 'temperature_c_max', 'temperature_c_min',
        'humidity_mean', 'humidity_max', 'humidity_min',
        'THI_mean', 'THI_max', 'THI_min',
        'cbt'
    ]
    X = df[feature_cols]

    milk_cols = ['milk']
    y = df[milk_cols]

    # ========= ⚡️ 分訓練 / 測試集 =========
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ========= ⚡️ 建立模型 =========
    model = XGBRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42
    )
    model.fit(X_train, y_train)

    # ========= ⚡️ 驗證結果 =========
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"✅ Test R2: {r2:.4f}")
    print(f"✅ Test RMSE: {rmse:.4f}")

    # ========= ⚡️ 匯出模型 =========
    joblib.dump(model, output_model)
    print(f"✅ 模型已輸出到 {output_model}")

def load_xgb_milk_model(model_path: str):
    """
    載入已訓練好的乳量預測模型
    """
    model = joblib.load(model_path)
    print(f"✅ 模型已從 {model_path} 載入！")
    return model

# ========== 🚀 直接執行 ========== 
if __name__ == "__main__":
    daily_summary_file = './daily_summary_long.csv'   # ✅ 這是你合併好的長格式資料
    output_model = './models/xgb_milk_model_with_env.pkl'
    train_daily_milk_xgb_v2(daily_summary_file, output_model)
