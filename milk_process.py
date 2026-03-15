import pandas as pd
import os

# ========== ⚡️ 參數 ==========
cbt_folder = './dataset/cbt/'  # CBT 資料夾
milk_folder = './dataset/milk/'  # 乳量資料夾
output_file = './cbt_hourly_milk_features.csv'  # 輸出檔案

# ========== ⚡️ 處理 10 頭牛的 CBT 資料 ==========
all_cbt_hourly = []

for cow_id in range(1, 11):  # 只用 1~10
    cow_file = f'C{cow_id:02d}.csv'
    cow_path = os.path.join(cbt_folder, cow_file)
    
    # 讀檔
    df = pd.read_csv(cow_path)
    print(df.columns.tolist())
    # 確保有 datetime 欄位
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
    df.set_index('datetime', inplace=True)
    
    # 每小時平均
    hourly_cbt = df['temperature_C'].resample('1H').mean().reset_index()
    hourly_cbt = hourly_cbt.rename(columns={'temperature_C': f'cbt_{cow_id:02d}'})
    
    # 提取日期與小時
    hourly_cbt['date'] = hourly_cbt['datetime'].dt.date
    hourly_cbt['hour'] = hourly_cbt['datetime'].dt.hour
    hourly_cbt.drop(columns=['datetime'], inplace=True)
    
    # 合併到總表
    if len(all_cbt_hourly) == 0:
        all_cbt_hourly = hourly_cbt.copy()
    else:
        all_cbt_hourly = pd.merge(all_cbt_hourly, hourly_cbt, on=['date', 'hour'], how='outer')

# ========== ⚡️ 處理乳量資料 ==========
milk_all = []

for cow_id in range(1, 11):  # 只用 1~10
    milk_file = f'C{cow_id:02d}.csv'
    milk_path = os.path.join(milk_folder, milk_file)
    
    milk_df = pd.read_csv(milk_path)
    milk_df['date'] = pd.to_datetime(milk_df['timestamp'], unit='s').dt.date
    milk_df = milk_df.rename(columns={'milk_weight_kg': f'milk_{cow_id:02d}'})
    
    milk_all.append(milk_df[['date', f'milk_{cow_id:02d}']])

# 合併乳量資料
milk_all_df = milk_all[0]
for i in range(1, len(milk_all)):
    milk_all_df = pd.merge(milk_all_df, milk_all[i], on='date', how='outer')

# ========== ⚡️ 合併 CBT 與乳量 ==========
final_df = pd.merge(all_cbt_hourly, milk_all_df, on='date', how='left')
# ✅ 時間移到最前面
cols = ['date', 'hour'] + [col for col in final_df.columns if col not in ['date', 'hour']]
final_df = final_df[cols]

# ✅ 小數點兩位
final_df = final_df.round(2)

# ========== ⚡️ 輸出結果 ==========
final_df.to_csv(output_file, index=False)
print(f"✅ 已輸出到 {output_file}")

# ========== ⚡️ 參數 ==========
env_file = 'processed_final_state_df.csv'   # 每分鐘資料（只取溫溼度、THI）
milk_file = 'cbt_hourly_milk_features.csv'         # 乳量資料檔案
output_file = 'daily_summary.csv'           # 最終合併檔案

# ========== ⚡️ 處理環境資料 ==========
env_df = pd.read_csv(env_file, usecols=['timestamp', 'temperature_c', 'humidity', 'THI'])

# 轉成時間格式
env_df['datetime'] = pd.to_datetime(env_df['timestamp'])
env_df['date'] = env_df['datetime'].dt.date

# 每日統計 (你可自行調整要哪些特徵)
daily_env = env_df.groupby('date').agg({
    'temperature_c': ['mean', 'max', 'min'],
    'humidity': ['mean', 'max', 'min'],
    'THI': ['mean', 'max', 'min']
}).reset_index()

# 改成一層欄位名稱
daily_env.columns = ['date'] + [f'{i}_{j}' for i, j in daily_env.columns[1:]]

# ========== ⚡️ 讀取乳量資料 ==========
milk_df = pd.read_csv(milk_file)

# 轉日期格式（避免格式衝突）
milk_df['date'] = pd.to_datetime(milk_df['date']).dt.date

# ========== ⚡️ 合併每日乳量與環境統計 ==========
merged_df = pd.merge(daily_env, milk_df, on='date', how='inner')

# ========== ⚡️ 輸出檔案 ==========
merged_df.to_csv(output_file, index=False)
print(f"✅ 已產生每日統計檔案：{output_file}")
# 讀檔
df = pd.read_csv('daily_summary.csv')

cbt_cols = [f'cbt_{i:02d}' for i in range(1, 11)]
milk_cols = [f'milk_{i:02d}' for i in range(1, 11)]

# 展開
long_df = pd.DataFrame()
for i in range(10):
    tmp_df = df[[
        'date', 'hour',
        'temperature_c_mean', 'temperature_c_max', 'temperature_c_min',
        'humidity_mean', 'humidity_max', 'humidity_min',
        'THI_mean', 'THI_max', 'THI_min'
    ]].copy()
    tmp_df['cbt'] = df[cbt_cols[i]]
    tmp_df['milk'] = df[milk_cols[i]]
    long_df = pd.concat([long_df, tmp_df], ignore_index=True)

# 輸出
long_df.to_csv('daily_summary_long.csv', index=False)
print("✅ 已輸出 daily_summary_long.csv（長格式，每筆牛資料）")
