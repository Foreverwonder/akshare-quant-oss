"""
Position Sizing
===============
仓位管理：动态回撤调整、Kelly公式
"""


class DynamicDrawdownSizer:
    """
    动态仓位管理器 - 根据当前回撤调整仓位
    公式: position_multiplier = 1 - (drawdown / max_allowed_dd) ^ power
    """

    def __init__(
        self,
        max_allowed_dd: float = 0.20,
        power: float = 1.5,
        min_position_pct: float = 0.25,
    ):
        if not (0.0 < max_allowed_dd < 1.0):
            raise ValueError("max_allowed_dd must be between 0 and 1")
        if power <= 0:
            raise ValueError("power must be positive")
        if not (0.0 < min_position_pct < 1.0):
            raise ValueError("min_position_pct must be between 0 and 1")
        self.max_allowed_dd = max_allowed_dd
        self.power = power
        self.min_position_pct = min_position_pct

    def get_position_multiplier(self, current_drawdown: float) -> float:
        """根据当前回撤计算仓位乘数"""
        if current_drawdown <= 0:
            return 1.0
        if current_drawdown >= self.max_allowed_dd:
            return self.min_position_pct
        ratio = current_drawdown / self.max_allowed_dd
        multiplier = 1.0 - ratio ** self.power
        return max(multiplier, self.min_position_pct)


def calculate_kelly_position(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """
    Kelly公式计算最优仓位比例
    f* = (p * b - q) / b
    返回半Kelly值，上限25%
    """
    if win_rate <= 0 or win_rate >= 1:
        return 0.0
    b = avg_win / avg_loss if avg_loss > 0 else 1.0
    if b <= 0:
        return 0.0
    q = 1 - win_rate
    kelly = (win_rate * b - q) / b
    return max(0.0, min(kelly * 0.5, 0.25))
