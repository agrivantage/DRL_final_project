import pandas as pd
import matplotlib.pyplot as plt

# 模擬結果: baseline, PPO, DQN (假設檔名對應)
baseline_df = pd.read_csv('baseline_simulation_5days_with_predictions.csv')
ppo_df = pd.read_csv('ppo_simulation_5days_with_predictions.csv')
dqn_df = pd.read_csv('dqn_simulation_5days_with_predictions.csv')

# 繪製折線圖: 乳量
plt.figure(figsize=(12, 6))
plt.plot(baseline_df['date'], baseline_df['milk'], marker='o', label='Rule-based Baseline', color='green')
plt.plot(ppo_df['date'], ppo_df['milk'], marker='o', label='PPO Agent', color='blue')
plt.plot(dqn_df['date'], dqn_df['milk'], marker='o', label='DQN Agent', color='orange')
plt.xlabel('date')
plt.ylabel('milk (kg)')
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('milk_performance.png')
plt.show()

# 繪製折線圖: 站立比率
plt.figure(figsize=(12, 6))
plt.plot(baseline_df['date'], baseline_df['standing_ratio'], marker='o', label='Rule-based Baseline', color='green')
plt.plot(ppo_df['date'], ppo_df['standing_ratio'], marker='o', label='PPO Agent', color='blue')
plt.plot(dqn_df['date'], dqn_df['standing_ratio'], marker='o', label='DQN Agent', color='orange')
plt.xlabel('date')
plt.ylabel('stand ratio (%)')
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('stand_ratio.png')
plt.show()

# 繪製折線圖: 耗能
plt.figure(figsize=(12, 6))
plt.plot(baseline_df['date'], baseline_df['energy_use'], marker='o', label='Rule-based Baseline', color='green')
plt.plot(ppo_df['date'], ppo_df['energy_use'], marker='o', label='PPO Agent', color='blue')
plt.plot(dqn_df['date'], dqn_df['energy_use'], marker='o', label='DQN Agent', color='orange')
plt.xlabel('date')
plt.ylabel('energy_use')
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('energy_use.png')
plt.show()
