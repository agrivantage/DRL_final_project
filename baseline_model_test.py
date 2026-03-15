import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from cowbarn_env_real import CowBarnEnv
from utils import calculate_thi
from cbt_ankle_model import load_standing_xgb_model  # 你已訓練好的站立模型
from cbt_milk_model import load_xgb_milk_model      # 你已訓練好的乳量模型

def rule_based_policy(state):
    indoor_temp, indoor_humidity, thi, cbt = state
    # 例如：如果 THI > 80，就開到最大風扇；否則低速
    if thi > 80:
        return 4  # 最高檔
    elif thi > 75:
        return 3
    elif thi > 70:
        return 2
    else:
        return 0  # 不開

# ========== ⚡️ 1️⃣ 讀取每分鐘外部天氣資料 ==========
weather_df = pd.read_csv('./all_weather_taiwan.csv', parse_dates=['timestamp'])
print(f"✅ 外部天氣資料載入，共 {len(weather_df)} 筆（每分鐘）")

# ========== ⚡️ 3️⃣ 建立模擬環境（每分鐘 step） ==========
env = CowBarnEnv(weather_df, 'models/cbt_xgb_model.pkl')

obs, _ = env.reset()
all_records = []

while True:
    action = rule_based_policy(obs)  # 確保動作是整數（風扇段速）
    obs, reward, done, truncated, _ = env.step(action)

    # 記錄每分鐘結果
    all_records.append({
        'timestamp': weather_df.loc[env.current_step - 1, 'timestamp'],  # 目前步驟的 timestamp
        'temperature_c': obs[0],
        'humidity': obs[1],
        'THI': obs[2],
        'cbt': obs[3],
        'fan_speed': action,
        'reward': reward
    })

    if done:
        break

# ========== ⚡️ 4️⃣ 輸出每分鐘模擬結果 ==========
minute_df = pd.DataFrame(all_records)
minute_df.to_csv('./simulation_results_minutes.csv', index=False)
print("✅ 已輸出每分鐘結果：simulation_results_minutes.csv")

# ========== ⚡️ 5️⃣ 轉成每小時平均 ==========
minute_df['timestamp'] = pd.to_datetime(minute_df['timestamp'])
minute_df.set_index('timestamp', inplace=True)

hourly_df = minute_df.resample('1H').mean().reset_index()
hourly_df.to_csv('./simulation_results_hourly.csv', index=False)
print("✅ 已輸出每小時平均結果：simulation_results_hourly.csv")

# ========== ⚡️ 載入 XGBoost 模型 ==========
standing_model = load_standing_xgb_model('./models/xgb_standing_model_with_env.pkl')
milk_model = load_xgb_milk_model('./models/xgb_milk_model_with_env.pkl')

# ========== ⚡️ 整理特徵 ==========
# 每筆: [CBT, 溫度, 濕度, THI]
hourly_df['hour'] = hourly_df['timestamp'].dt.hour
X_features_standing = hourly_df[['temperature_c', 'humidity', 'THI', 'hour']]

# ========== ⚡️ 站立比例預測 ==========
standing_pred = standing_model.predict(X_features_standing)
hourly_df['standing_ratio'] = standing_pred

# ========== ⚡️ 乳量預測 ==========
hourly_df['timestamp'] = pd.to_datetime(hourly_df['timestamp'])

# 加上 hour & date
hourly_df['date'] = hourly_df['timestamp'].dt.date
hourly_df['hour'] = hourly_df['timestamp'].dt.hour

# 每小時平均
hourly_rl = hourly_df.groupby(['date', 'hour'])[['temperature_c', 'humidity']].mean().reset_index()
hourly_cbt = hourly_df.groupby(['date', 'hour'])['cbt'].mean().reset_index()
# 加上高低溫 / 溼度
hourly_rl_temp = hourly_df.groupby(['date', 'hour']).agg(
    temperature_c_mean=('temperature_c', 'mean'),
    temperature_c_max=('temperature_c', 'max'),
    temperature_c_min=('temperature_c', 'min')
).reset_index()

hourly_rl_humidity = hourly_df.groupby(['date', 'hour']).agg(
    humidity_mean=('humidity', 'mean'),
    humidity_max=('humidity', 'max'),
    humidity_min=('humidity', 'min')
).reset_index()

# 合併
hourly_env = hourly_rl_temp.merge(hourly_rl_humidity, on=['date', 'hour'])
hourly_env = hourly_env.merge(hourly_cbt, on=['date', 'hour'], how='left')

hourly_env['THI_mean'] = calculate_thi(hourly_env['temperature_c_mean'], hourly_env['humidity_mean'])
hourly_env['THI_max'] = calculate_thi(hourly_env['temperature_c_max'], hourly_env['humidity_max'])
hourly_env['THI_min'] = calculate_thi(hourly_env['temperature_c_min'], hourly_env['humidity_min'])
# 特徵對應欄位
feature_cols = [
    'temperature_c_mean', 'temperature_c_max', 'temperature_c_min',
    'humidity_mean', 'humidity_max', 'humidity_min',
    'THI_mean', 'THI_max', 'THI_min',
    'cbt'
]
# 進行預測
milk_pred = milk_model.predict(hourly_env[feature_cols])
hourly_df['milk'] = milk_pred  # 模型輸出一個乳量值
daily_summary = hourly_df.groupby('date')[['milk', 'standing_ratio']].mean().reset_index()
# 取得每日期的耗能
energy_use = hourly_df.groupby('date')['fan_speed'].sum().round(0).reset_index()
energy_use['energy_use'] = energy_use['fan_speed'] * 10
energy_use.drop(columns='fan_speed', inplace=True)

# 合併進 daily_summary
daily_summary = daily_summary.merge(energy_use, on='date', how='left')
# ========== ⚡️ 存檔 ==========
daily_summary.to_csv('./baseline_simulation_5days_with_predictions.csv', index=False)
print("✅ 已將站立比例、乳量、耗能預測結果存檔")



