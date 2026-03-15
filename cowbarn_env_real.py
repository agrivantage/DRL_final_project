import numpy as np
from gymnasium import Env, spaces
from env_cbt_model import load_xgb_model
from utils import calculate_thi
from th_transition import update_temperature_humidity

def compute_reward(cbt, thi, fan_speed):
   
    """
    重新設計 reward:
    - reward 永遠是負值（代表偏離目標的「代價」）
    - CBT 與 38.6 的距離越小，reward 越高（絕對值越小）
    - THI 與 72 的距離越小，reward 越高
    - Fan_speed 仍然小懲罰，節能
    - 不再有 +10 的跳躍，而是平滑連續
    """

    # 1️⃣ CBT 偏差代價
    cbt_penalty = abs(cbt - 38.6) * 2

    # 2️⃣ THI 偏差代價
    thi_penalty = abs(thi - 72) * 0.3  # 調小一點

    # 3️⃣ Fan_speed 耗能代價
    fan_penalty = fan_speed * 0.1

    # 4️⃣ 總 reward（連續負值）
    total_penalty = cbt_penalty + thi_penalty + fan_penalty
    reward = -total_penalty * 10

    # 5️⃣ 仍保留 THI>98 安全終止
    if thi > 98:
        return -1000, True  # 危險: episode 終止

    return reward, False  # reward 越接近 0 越好

class CowBarnEnv(Env):
    def __init__(self, weather_df, model_path):
        super().__init__()

        # 真實歷史外部天氣資料（溫度、濕度，隨時間）
        self.weather_df = weather_df.reset_index(drop=True)
        self.num_steps = len(weather_df)

        # CBT 模型
        self.cbt_model = load_xgb_model(model_path)

        # 觀測空間: [內部溫度, 內部濕度, THI, CBT]
        self.observation_space = spaces.Box(low=0, high=100, shape=(4,), dtype=np.float32)
        # 動作空間: 風扇段速 0~4
        self.action_space = spaces.Discrete(5)
        self.reset()
        self.step_rewards = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0

        # 取得當步的外部溫溼度 (真實歷史)
        self.outdoor_temp = self.weather_df.loc[self.current_step, 'temperature_c']
        self.outdoor_humidity = self.weather_df.loc[self.current_step, 'humidity']

        # 假設 barn 初始與外部接近
        self.indoor_temp = self.outdoor_temp
        self.indoor_humidity = self.outdoor_humidity

        self.thi = calculate_thi(self.indoor_temp, self.indoor_humidity)
        self.fan_speed = 0

        input_features = np.array([[self.indoor_temp, self.indoor_humidity, self.thi]])
        self.cbt = self.cbt_model.predict(input_features)[0]

        self.max_steps = self.num_steps

        return self._get_state(), {}

    def _get_state(self):
        return np.array([self.indoor_temp, self.indoor_humidity, self.thi, self.cbt], dtype=np.float32)

    def step(self, action):
        self.fan_speed = action

        # 1️⃣ 外部環境影響: barn 會與外部逐步接近
        outdoor_temp = self.weather_df.loc[self.current_step, 'temperature_c']
        outdoor_humidity = self.weather_df.loc[self.current_step, 'humidity']

        # 外部對 barn 的影響: 用簡易權重模擬（可再調整）
        self.indoor_temp += (outdoor_temp - self.indoor_temp) * 0.01
        self.indoor_humidity += (outdoor_humidity - self.indoor_humidity) * 0.01

        # 2️⃣ Agent 風扇控制影響
        self.indoor_temp, self.indoor_humidity = update_temperature_humidity(
            self.indoor_temp, self.indoor_humidity, action
        )

        # 3️⃣ 更新 THI 與 CBT
        self.thi = calculate_thi(self.indoor_temp, self.indoor_humidity)
        input_features = np.array([[self.indoor_temp, self.indoor_humidity, self.thi]])
        self.cbt = self.cbt_model.predict(input_features)[0]

        # 4️⃣ Reward & episode 狀態
        reward, unsafe_terminate = compute_reward(self.cbt, self.thi, action)

        self.current_step += 1
        terminated = unsafe_terminate or self.current_step >= self.max_steps
        truncated = False
        self.step_rewards.append(reward)

        return self._get_state(), reward, terminated, truncated, {}

    def render(self):
        print(
            f"Indoor Temp={self.indoor_temp:.2f}°C, Humidity={self.indoor_humidity:.2f}%, "
            f"THI={self.thi:.2f}, CBT={self.cbt:.2f}, Fan={self.fan_speed}"
        )
