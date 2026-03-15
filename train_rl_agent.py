import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import trange

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from cowbarn_env import CowBarnEnv

# ========== 建立資料夾 ==========
log_dir = './logs/'
os.makedirs(log_dir, exist_ok=True)

# ========== 建立環境 ==========
env = CowBarnEnv('models/cbt_xgb_model.pkl')
monitored_env = Monitor(env, log_dir)

# ========== 建立 PPO agent ==========
model = PPO('MlpPolicy', monitored_env, verbose=1, tensorboard_log="./ppo_tensorboard/")

# ========== 使用 tqdm 訓練 ==========
total_timesteps = 10000
batch_size = 1000

print("🚀 開始訓練 PPO agent！")
for _ in trange(total_timesteps // batch_size, desc='訓練進度'):
    model.learn(total_timesteps=batch_size, reset_num_timesteps=False, tb_log_name="PPO_run")

# ========== 儲存 agent ==========
model.save('models/ppo_rl_agent')
print("✅ RL agent 已儲存！")

# ========== reward 曲線畫圖 ==========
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
plt.title('Episode reward')
plt.legend()
plt.grid(True)

output_dir = 'training_result'
os.makedirs(output_dir, exist_ok=True)
plt.savefig(os.path.join(output_dir, 'reward_curve.png'))
print(f"✅ reward 收斂曲線已輸出到 {output_dir}/reward_curve.png")
plt.close()

print("🎉 訓練與結果輸出流程完成！")
