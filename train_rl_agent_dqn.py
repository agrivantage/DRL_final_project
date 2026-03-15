import os
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import trange

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from cowbarn_env_real import CowBarnEnv

# ========= ⚡️ 1️⃣ 資料 ============
weather_file = 'all_weather_taiwan_copy.csv'
weather_df = pd.read_csv(weather_file)

# ========= ⚡️ 2️⃣ 訓練參數 ============
total_timesteps = 200000
batch_size = 10000

# ========= ⚡️ 3️⃣ 目錄設定 =========
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
run_dir = f'training_runs_dqn/run_{timestamp}'
os.makedirs(run_dir, exist_ok=True)

log_dir = os.path.join(run_dir, 'logs')
os.makedirs(log_dir, exist_ok=True)

# ========= ⚡️ 4️⃣ 建立環境 ============
env = CowBarnEnv(weather_df, 'models/cbt_xgb_model.pkl')
monitored_env = Monitor(env, log_dir)

# ========= ⚡️ 5️⃣ 建立 DQN agent =========
model = DQN('MlpPolicy', monitored_env, verbose=1, tensorboard_log=os.path.join(run_dir, "dqn_tensorboard"))

# ========= ⚡️ 6️⃣ 使用 tqdm 訓練 =========
print("🚀 開始訓練 DQN agent！")
for _ in trange(total_timesteps // batch_size, desc='訓練進度'):
    model.learn(total_timesteps=batch_size, reset_num_timesteps=False, tb_log_name="DQN_run")

# ========= ⚡️ 7️⃣ 儲存模型 =========
model_path = os.path.join(run_dir, 'dqn_rl_agent')
model.save(model_path)
print(f"✅ DQN agent 已儲存到 {model_path}")

# ========= ⚡️ 8️⃣ 畫 episode reward 曲線 =========
monitor_file = os.path.join(log_dir, [f for f in os.listdir(log_dir) if f.startswith('monitor')][0])
monitor_df = pd.read_csv(monitor_file, skiprows=1)

episode_rewards = monitor_df['r']
smoothed_rewards = episode_rewards.rolling(window=10).mean()  # 10 episode 平滑

plt.figure(figsize=(10, 5))
plt.plot(episode_rewards, label='Episode reward', alpha=0.3)
plt.plot(smoothed_rewards, label='Smoothed reward', linewidth=2)
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('DQN: Episode reward curve')
plt.legend()
plt.grid(True)

reward_curve_path = os.path.join(run_dir, 'episode_reward_curve.png')
plt.savefig(reward_curve_path)
print(f"✅ episode-level reward 曲線已輸出到 {reward_curve_path}")
plt.close()

print("🎉 DQN 訓練流程完成！")
