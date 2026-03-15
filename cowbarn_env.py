import numpy as np
from gymnasium import Env, spaces
from env_cbt_model import load_xgb_model
from utils import calculate_thi
from th_transition import update_temperature_humidity

def compute_reward(cbt, thi, fan_speed):
    if 38 <= cbt <= 39.2 and thi <= 72:
        return +10.0, False  # 安全範圍正獎勵

    if 38 <= cbt <= 39.2:
        cbt_penalty = 0
    else:
        cbt_penalty = abs(cbt - 38.6) * 2

    if thi <= 72:
        thi_penalty = 0
    elif thi <= 89:
        thi_penalty = (thi - 72) * 0.5
    elif thi <= 98:
        thi_penalty = (thi - 72) * 1.0
    else:
        return -1000, True

    fan_penalty = fan_speed * 0.1

    total_penalty = cbt_penalty + thi_penalty + fan_penalty
    reward = -total_penalty

    return reward, False

class CowBarnEnv(Env):
    def __init__(self, model_path):
        super().__init__()
        self.cbt_model = load_xgb_model(model_path)
        self.observation_space = spaces.Box(low=0, high=100, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Discrete(5)

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.indoor_temp = 28.0
        self.indoor_humidity = 75.0
        self.thi = calculate_thi(self.indoor_temp, self.indoor_humidity)
        self.fan_speed = 0

        input_features = np.array([[self.indoor_temp, self.indoor_humidity, self.thi]])
        self.cbt = self.cbt_model.predict(input_features)[0]

        self.current_step = 0
        self.max_steps = 200

        return self._get_state(), {}

    def _get_state(self):
        return np.array([self.indoor_temp, self.indoor_humidity, self.thi, self.cbt], dtype=np.float32)

    def step(self, action):
        self.fan_speed = action
        self.indoor_temp, self.indoor_humidity = update_temperature_humidity(
            self.indoor_temp, self.indoor_humidity, action
        )
        self.thi = calculate_thi(self.indoor_temp, self.indoor_humidity)
        input_features = np.array([[self.indoor_temp, self.indoor_humidity, self.thi]])
        self.cbt = self.cbt_model.predict(input_features)[0]

        reward, unsafe_terminate = compute_reward(self.cbt, self.thi, action)

        self.current_step += 1
        terminated = unsafe_terminate or self.current_step >= self.max_steps
        truncated = False

        # print(
        #     f"Step {self.current_step}: Action={action} | "
        #     f"Temp={self.indoor_temp:.2f}°C | Humidity={self.indoor_humidity:.2f}% | "
        #     f"THI={self.thi:.2f} | CBT={self.cbt:.2f} | Reward={reward:.2f}"
        # )

        return self._get_state(), reward, terminated, truncated, {}

    def render(self):
        print(
            f"Temp={self.indoor_temp:.2f}°C, "
            f"Humidity={self.indoor_humidity:.2f}%, "
            f"THI={self.thi:.2f}, CBT={self.cbt:.2f}, Fan={self.fan_speed}"
        )
