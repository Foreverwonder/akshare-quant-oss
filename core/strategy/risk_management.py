"""
Risk Management (Compat Layer)
==============================
向后兼容：从子模块导入风控相关类/函数
"""

from core.strategy.position_sizing import DynamicDrawdownSizer, calculate_kelly_position
from core.strategy.risk_manager import TradingRiskManager, RiskManager
from core.strategy.advanced_risk import AdvancedRiskManager

__all__ = [
    "DynamicDrawdownSizer",
    "TradingRiskManager",
    "RiskManager",  # 向后兼容别名，指向 TradingRiskManager
    "AdvancedRiskManager",
    "calculate_kelly_position",
]
