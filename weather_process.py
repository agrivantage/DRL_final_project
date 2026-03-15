# weather_process.py
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

def preprocess_weather_file(file_path):
    try:
        df = pd.read_csv(file_path, encoding='utf-8-sig')
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, encoding='big5')

    # 只留時間、溫度、濕度
    df = df[['ObsTime', 'Temperature', 'RH']]
    df.columns = ['hour', 'temperature', 'humidity']

    # 取得檔案日期
    basename = os.path.basename(file_path)
    parts = basename.split('-')
    date_str = f"{parts[1]}-{parts[2]}-{parts[3].split('.')[0]}"

    # hour → int
    df['hour'] = df['hour'].astype(int)

    # 修正 hour=24 → 0 並日期+1
    mask_24 = df['hour'] == 24
    df.loc[mask_24, 'hour'] = 0
    df.loc[mask_24, 'date'] = pd.to_datetime(date_str) + pd.Timedelta(days=1)
    df.loc[~mask_24, 'date'] = pd.to_datetime(date_str)

    # 組成 timestamp
    df['hour'] = df['hour'].astype(str).str.zfill(2)
    df['timestamp'] = pd.to_datetime(
        df['date'].dt.strftime('%Y-%m-%d') + ' ' + df['hour'] + ':00:00',
        format='%Y-%m-%d %H:%M:%S'
    )

    # 整理欄位
    df = df[['timestamp', 'temperature', 'humidity']].set_index('timestamp')

    # 補到每分鐘
    df_resampled = df.resample('1T').interpolate(method='linear')

    # 溫度、濕度保留小數點後兩位
    df_resampled['temperature'] = df_resampled['temperature'].round(2)
    df_resampled['humidity'] = df_resampled['humidity'].round(2)

    return df_resampled

def batch_preprocess(folder_path, output_file):
    all_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.csv')]
    all_files.sort()

    all_data = []

    for f in tqdm(all_files, desc='批次前處理檔案'):
        df = preprocess_weather_file(f)
        all_data.append(df)

    # 合併
    merged_df = pd.concat(all_data)
    merged_df.to_csv(output_file)
    print(f"✅ 已整合所有檔案，輸出到: {output_file}")

    return merged_df

if __name__ == "__main__":
    folder_path = 'dataset/weather_taiwan'
    output_file = 'all_weather_taiwan.csv'

    df_merged = batch_preprocess(folder_path, output_file)
    print(df_merged.head(10))
