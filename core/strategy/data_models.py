"""
Data Models
===========
数据模型：回测记录、回测结果、风险指标、月度收益
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class BacktestTrade:
    """交易记录"""
    date: str
    action: str  # 'BUY' or 'SELL'
    code: str
    price: float
    shares: int
    pnl: float
    notes: str = ''

    def to_dict(self) -> Dict:
        return {
            'date': self.date,
            'action': self.action,
            'code': self.code,
            'price': self.price,
            'shares': self.shares,
            'pnl': round(self.pnl, 2),
            'notes': self.notes,
        }


@dataclass
class BacktestResult:
    """回测结果"""
    strategy_name: str
    total_return: float      # 总收益率
    max_drawdown: float      # 最大回撤
    win_rate: float          # 胜率
    trade_count: int         # 交易次数
    sharpe_ratio: float      # 夏普比率
    annual_return: float     # 年化收益率


@dataclass
class RiskMetrics:
    """风险指标"""
    var_95: float           # 95% VaR
    var_99: float           # 99% VaR
    cvar_95: float          # 95% CVaR
    max_consecutive_loss: int  # 最大连续亏损次数
    win_loss_ratio: float    # 盈亏比
    profit_factor: float    # 利润因子
    beta: float             # Beta
    alpha: float            # Alpha (年化)
    tracking_error: float    # 跟踪误差

    def to_dict(self) -> Dict:
        return {
            'var_95': round(self.var_95 * 100, 2),
            'var_99': round(self.var_99 * 100, 2),
            'cvar_95': round(self.cvar_95 * 100, 2),
            'max_consecutive_loss': self.max_consecutive_loss,
            'win_loss_ratio': round(self.win_loss_ratio, 2),
            'profit_factor': round(self.profit_factor, 2),
            'beta': round(self.beta, 3),
            'alpha': round(self.alpha * 100, 2),
            'tracking_error': round(self.tracking_error * 100, 2)
        }


@dataclass
class MonthlyReturn:
    """月度收益"""
    year: int
    month: int
    start_value: float
    end_value: float
    return_pct: float

    def to_dict(self) -> Dict:
        return {
            'year': self.year,
            'month': self.month,
            'return_pct': round(self.return_pct, 2)
        }
