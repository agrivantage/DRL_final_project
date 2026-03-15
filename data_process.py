import pandas as pd
import os
import glob

# ----------------------------------------
#  其他單檔資料（如 thi）
# ----------------------------------------

# thi  timestamp (Unix 秒)
thi_df = pd.read_csv('dataset/thi/average.csv')
thi_df['timestamp'] = pd.to_datetime(thi_df['timestamp'], unit='s')
thi_min = thi_df.set_index('timestamp').resample('60s').mean()

print("thi:\n", thi_min.head())

# ----------------------------------------
#  多頭牛的 cbt 資料（多檔案合併）
# ----------------------------------------

cbt_files = glob.glob('dataset/cbt/*.csv')
cbt_list = []
for file in cbt_files:
    cow_id = file.split('/')[-1].split('.')[0]
    df = pd.read_csv(file)
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
    df['cow_id'] = cow_id
    cbt_list.append(df)

cbt_all = pd.concat(cbt_list, ignore_index=True)
cbt_resampled = cbt_all.set_index('timestamp').groupby('cow_id').resample('60s').mean().reset_index()
cbt_mean = cbt_resampled.groupby('timestamp')['cbt'].mean()
print("cbt_mean:\n", cbt_mean.head())

# ----------------------------------------
#  最後合併成 final_state_df
# ----------------------------------------

# thi,cbt
final_state_df = thi_min.join(cbt_mean, rsuffix='_cbt')

# 只留需要的欄位
final_state_df = final_state_df[['temperature_C', 'humidity', 'THI', 'cbt']]

# 補齊缺失值
final_state_df = final_state_df.fillna(method='ffill').fillna(0)

print("final_state_df:\n", final_state_df.head())

# 儲存結果
final_state_df.to_csv('processed_final_state_df.csv')
print("已儲存 processed_final_state_df.csv")
