import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib

def train_standing_xgb_with_env(
    state_df_path: str,
    standing_ratio_path: str,
    model_output_path: str
):
    """
    用整合了溫溼度、THI、CBT 資料訓練「站立率預測模型」
    :param state_df_path: 包含溫溼度、THI、CBT 的檔案路徑 (processed_final_state_df.csv)
    :param standing_ratio_path: 站立率資料檔案路徑 (ankle_hourly_standing_ratio.csv)
    :param model_output_path: 模型輸出路徑 (.pkl)
    """
    # 讀取資料
    state_df = pd.read_csv(state_df_path)
    standing_df = pd.read_csv(standing_ratio_path)
    print(f"✅ 讀取資料完成！State: {state_df.shape}, Standing: {standing_df.shape}")

    # 轉換成時間格式，提取 date/hour
    state_df['datetime'] = pd.to_datetime(state_df['timestamp'])
    state_df['date'] = state_df['datetime'].dt.date
    state_df['hour'] = state_df['datetime'].dt.hour

    # 只保留需要的欄位，並算每小時平均（溫溼度 + THI）
    hourly_env = state_df.groupby(['date', 'hour']).agg({
        'temperature_c': 'mean',
        'humidity': 'mean',
        'THI': 'mean',
    }).reset_index()

    # 統一格式
    hourly_env['hour'] = hourly_env['hour'].astype(int)
    standing_df['hour'] = standing_df['hour'].astype(int)
    hourly_env['date'] = pd.to_datetime(hourly_env['date']).dt.strftime('%Y-%m-%d')
    standing_df['date'] = pd.to_datetime(standing_df['date']).dt.strftime('%Y-%m-%d')

    # 合併每頭牛的站立率
    merged_df = pd.merge(
        standing_df,
        hourly_env,
        on=['date', 'hour'],
        how='inner'
    )
    print("✅ 合併後筆數：", len(merged_df))

    # 特徵 & 目標
    feature_cols = ['temperature_c', 'humidity', 'THI', 'hour']
    X = merged_df[feature_cols]
    y = merged_df['standing_ratio']

    # 切分資料集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 建立 & 訓練模型
    # 建立 XGBoost 回歸模型
    model = XGBRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42
    )
    model.fit(X_train, y_train)
    print("✅ 模型訓練完成！")

    # 預測 & 評估
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mse)
    print(f"🎯 R2: {r2:.4f} | RMSE: {rmse:.4f}")

    # 匯出模型
    joblib.dump(model, model_output_path)
    print(f"✅ 模型已儲存到 {model_output_path}")

def load_standing_xgb_model(model_path: str):
    model = joblib.load(model_path)
    print(f"✅ 模型已從 {model_path} 載入！")
    return model

# ========== 🚀 直接執行 ==========
if __name__ == "__main__":
    state_file = './processed_final_state_df.csv'
    standing_file = './ankle_hourly_standing_ratio.csv'
    output_model = './models/xgb_standing_model_with_env.pkl'
    train_standing_xgb_with_env(state_file, standing_file, output_model)
