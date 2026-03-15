def update_temperature_humidity(T, H, fan_speed):
    """
    風扇五段速度影響溫溼度更新
    :param T: 當前溫度 (°C)
    :param H: 當前濕度 (%)
    :param fan_speed: 風扇段速 (0~4)
    :return: (新溫度, 新濕度)
    """

    # 環境變化
    T_env_change = 0.02  # °C/分鐘
    H_env_change = 0.0   # 例: 不考慮濕度外界變化

    # 風扇五段速影響（你可依據實際測試進一步調整）
    fan_effects = {
        0: {'dT': 0.0,    'dH': 0.0},
        1: {'dT': -0.04,  'dH': -0.01},
        2: {'dT': -0.07,  'dH': -0.02},
        3: {'dT': -0.11,  'dH': -0.03},
        4: {'dT': -0.16,  'dH': -0.05}
    }

    dT = T_env_change + fan_effects.get(fan_speed, {'dT': 0.0})['dT']
    dH = H_env_change + fan_effects.get(fan_speed, {'dH': 0.0})['dH']

    # 更新
    T_new = T + dT
    H_new = H + dH

    # 限制範圍
    T_new = max(0, T_new)
    H_new = min(max(H_new, 0), 100)

    return T_new, H_new