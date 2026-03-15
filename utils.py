def calculate_thi(temp_c: float, humidity: float) -> float:
    """
    計算 THI (Temperature-Humidity Index)
    :param temp_c: 攝氏溫度 (°C)
    :param humidity: 相對濕度 (%)
    :return: THI
    """
    return (1.8 * temp_c + 32) - (0.55 - 0.0055 * humidity) * (1.8 * temp_c - 26)