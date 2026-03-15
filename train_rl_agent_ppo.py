import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import trange

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from cowbarn_env_real import CowBarnEnv

# ========= ⚡️ 1️⃣ 讀入真實外部資料 =============
weather_file = 'all_weather_taiwan_copy.csv'
weather_df = pd.read_csv(weather_file)

# ========= ⚡️ 2️⃣ 訓練參數 ============
total_timesteps = 200000
batch_size = 10000

# ========= ⚡️ 3️⃣ 建立每次訓練的獨立目錄 =========
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
run_dir = f'training_runs/run_{timestamp}'
os.makedirs(run_dir, exist_ok=True)

log_dir = os.path.join(run_dir, 'logs')
os.makedirs(log_dir, exist_ok=True)

# ========= ⚡️ 4️⃣ 建立環境 ============
env = CowBarnEnv(weather_df, 'models/cbt_xgb_model.pkl')
monitored_env = Monitor(env, log_dir)

# ========= ⚡️ 5️⃣ 建立 PPO agent =========
model = PPO('MlpPolicy', monitored_env, verbose=1, tensorboard_log=os.path.join(run_dir, "ppo_tensorboard"))

# ========= ⚡️ 6️⃣ 使用 tqdm 訓練 =========
print("🚀 開始訓練 PPO agent！")
for _ in trange(total_timesteps // batch_size, desc='訓練進度'):
    model.learn(total_timesteps=batch_size, reset_num_timesteps=False, tb_log_name="PPO_run")

# ========= ⚡️ 7️⃣ 儲存模型 =========
model_path = os.path.join(run_dir, 'ppo_rl_agent')
model.save(model_path)
print(f"✅ RL agent 已儲存到 {model_path}")

# ========= ⚡️ 8️⃣ reward 曲線畫圖並保存 =========
monitor_file = os.path.join(log_dir, [f for f in os.listdir(log_dir) if f.startswith('monitor')][0])
reward_df = pd.read_csv(monitor_file, skiprows=1)

def moving_average(data, window_size=10):
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

episode_rewards = reward_df['r']
smoothed_rewards = moving_average(episode_rewards, window_size=10)

plt.figure(figsize=(10, 5))
plt.plot(range(len(episode_rewards)), episode_rewards, label='Episode reward', alpha=0.5)
plt.plot(range(len(smoothed_rewards)), smoothed_rewards, label='Smoothed reward', linewidth=2)
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('Episode reward curve')
plt.legend()
plt.grid(True)

reward_curve_path = os.path.join(run_dir, 'reward_curve.png')
plt.savefig(reward_curve_path)
print(f"✅ reward 曲線已輸出到 {reward_curve_path}")
plt.close()

print("🎉 本次訓練與結果全部保存完成！")
