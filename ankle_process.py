# process_ankle_standing_ratio.py
import os
import pandas as pd
from tqdm import tqdm

def process_ankle_data(ankle_folder: str, output_file: str):
    """
    整合並計算所有牛的每小時站立率
    :param ankle_folder: 資料夾路徑（包含 C01 ~ C10）
    :param output_file: 結果輸出 CSV 檔
    """
    all_standing = []

    for cow_id in range(1, 11):
        cow_folder = os.path.join(ankle_folder, f'C{cow_id:02d}')
        daily_files = sorted(os.listdir(cow_folder))
        print(f'🐄 處理 Cow {cow_id:02d} ({len(daily_files)} 檔案)')

        for file in tqdm(daily_files, desc=f'Cow {cow_id:02d}'):
            file_path = os.path.join(cow_folder, file)
            df = pd.read_csv(file_path)

            # 轉換成時間戳記
            df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')

            # 加上 hour / date
            df['hour'] = df['datetime'].dt.hour
            df['date'] = df['datetime'].dt.date

            # 直接算當小時內「站立」比例 (lying=0)
            df['standing'] = (df['lying'] == 0).astype(int)
            hourly_ratio = df.groupby(['date', 'hour'])['standing'].mean().reset_index()
            hourly_ratio['cow_id'] = cow_id

            # 站立率取到小數點 4 位
            hourly_ratio['standing'] = hourly_ratio['standing'].round(4)

            all_standing.append(hourly_ratio)

    # 合併所有牛的結果
    final_df = pd.concat(all_standing, ignore_index=True)
    final_df = final_df.rename(columns={'standing': 'standing_ratio'})

    # 輸出
    final_df.to_csv(output_file, index=False)
    print(f'✅ 站立率資料已儲存到: {output_file}')

if __name__ == "__main__":
    ankle_folder = './dataset/ankle'
    output_file = './ankle_hourly_standing_ratio.csv'
    process_ankle_data(ankle_folder, output_file)
