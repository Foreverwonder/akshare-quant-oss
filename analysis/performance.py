"""
分析模块
提供绩效分析和报告生成功能
"""

from typing import Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, field
import pandas as pd
import numpy as np


@dataclass
class PerformanceMetrics:
    """绩效指标"""
    total_return: float = 0.0
    annual_return: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0


class PerformanceAnalyzer:
    """绩效分析器"""
    
    def __init__(self, risk_free_rate: float = 0.03):
        self._risk_free_rate = risk_free_rate
    
    def analyze(self, 
                equity_curve: pd.DataFrame,
                trades: List[Dict]) -> PerformanceMetrics:
        """
        分析绩效
        
        Args:
            equity_curve: 权益曲线，包含 'date' 和 'value' 列
            trades: 交易列表
        
        Returns:
            PerformanceMetrics 绩效指标
        """
        metrics = PerformanceMetrics()
        
        if equity_curve.empty or len(equity_curve) < 2:
            return metrics
        
        # 计算收益率
        values = equity_curve['value'].values
        metrics.total_return = (values[-1] / values[0] - 1) * 100
        
        # 计算年化收益
        days = (pd.to_datetime(equity_curve['date'].iloc[-1]) - 
                pd.to_datetime(equity_curve['date'].iloc[0])).days
        if days > 0:
            metrics.annual_return = (pow(values[-1] / values[0], 365 / days) - 1) * 100
        
        # 计算最大回撤
        peak = np.maximum.accumulate(values)
        drawdown = (values - peak) / peak
        metrics.max_drawdown = np.min(drawdown) * 100
        
        # 计算夏普比率
        returns = pd.Series(values).pct_change().dropna()
        if returns.std() > 0:
            excess_returns = returns - self._risk_free_rate / 252
            metrics.sharpe_ratio = np.sqrt(252) * excess_returns.mean() / returns.std()
        
        # 计算索提诺比率
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 0 and downside_returns.std() > 0:
            metrics.sortino_ratio = np.sqrt(252) * returns.mean() / downside_returns.std()
        
        # 计算交易统计
        metrics.total_trades = len(trades)
        if trades:
            profits = [t.get('pnl', 0) for t in trades if t.get('pnl')]
            winning = [p for p in profits if p > 0]
            losing = [p for p in profits if p < 0]
            
            metrics.winning_trades = len(winning)
            metrics.losing_trades = len(losing)
            
            if metrics.total_trades > 0:
                metrics.win_rate = len(winning) / metrics.total_trades * 100
            
            if losing and sum(losing) != 0:
                metrics.profit_factor = sum(winning) / abs(sum(losing))
        
        return metrics
    
    def calculate_var(self, returns: pd.Series, confidence: float = 0.95) -> float:
        """计算 VaR"""
        if returns.empty:
            return 0.0
        return np.percentile(returns, (1 - confidence) * 100)
    
    def calculate_cvar(self, returns: pd.Series, confidence: float = 0.95) -> float:
        """计算 CVaR (条件风险价值)"""
        if returns.empty:
            return 0.0
        var = self.calculate_var(returns, confidence)
        return returns[returns <= var].mean()


class ReportGenerator:
    """报告生成器"""
    
    def __init__(self, analyzer: PerformanceAnalyzer):
        self._analyzer = analyzer
    
    def generate_summary(self, 
                         equity_curve: pd.DataFrame,
                         trades: List[Dict],
                         strategy_name: str = "策略") -> str:
        """生成摘要报告"""
        metrics = self._analyzer.analyze(equity_curve, trades)
        
        report = f"""
# {strategy_name} 绩效报告

## 收益指标
- 总收益率: {metrics.total_return:.2f}%
- 年化收益率: {metrics.annual_return:.2f}%

## 风险指标
- 最大回撤: {metrics.max_drawdown:.2f}%
- 夏普比率: {metrics.sharpe_ratio:.2f}
- 索提诺比率: {metrics.sortino_ratio:.2f}

## 交易统计
- 总交易次数: {metrics.total_trades}
- 盈利交易: {metrics.winning_trades}
- 亏损交易: {metrics.losing_trades}
- 胜率: {metrics.win_rate:.2f}%
- 盈亏比: {metrics.profit_factor:.2f}

---
*生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
        return report