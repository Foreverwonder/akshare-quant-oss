"""
Performance Metrics
===================
性能指标计算函数：夏普比率、回撤、Sortino、Calmar、VaR/CVaR等
"""

import numpy as np
import pandas as pd
from typing import List

from core.strategy.data_models import BacktestTrade, RiskMetrics


def calculate_max_drawdown(prices: pd.Series) -> float:
    """计算最大回撤"""
    peak = prices.expanding(min_periods=1).max()
    drawdown = (prices - peak) / peak
    return abs(drawdown.min())


def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.03) -> float:
    """计算夏普比率"""
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    excess_returns = returns - risk_free_rate / 252
    return excess_returns.mean() / returns.std() * (252 ** 0.5)


def calculate_sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.03) -> float:
    """计算Sortino比率 - 只考虑下行波动率"""
    if len(returns) < 2:
        return 0.0

    negative_returns = returns[returns < 0]
    if len(negative_returns) == 0:
        return 0.0

    downside_std = negative_returns.std()
    if downside_std == 0:
        return 0.0

    excess_return = returns.mean() - risk_free_rate / 252
    return excess_return / downside_std * np.sqrt(252)


def calculate_calmar_ratio(annual_return: float, max_drawdown: float) -> float:
    """计算Calmar比率 - 年化收益/最大回撤"""
    if max_drawdown == 0:
        return 0.0
    return annual_return / max_drawdown


def calculate_volatility(returns: pd.Series) -> float:
    """计算年化波动率"""
    if len(returns) < 2:
        return 0.0
    return returns.std() * np.sqrt(252)


def calculate_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    计算VaR (Value at Risk) - 历史法
    在给定置信水平下，组合的最大损失
    """
    if len(returns) < 10:
        return 0.0
    sorted_returns = returns.sort_values()
    index = int((1 - confidence) * len(sorted_returns))
    return abs(sorted_returns.iloc[index])


def calculate_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    计算CVaR (Conditional VaR) - 超出VaR部分的平均损失
    也称为Expected Shortfall
    """
    if len(returns) < 10:
        return 0.0
    var = calculate_var(returns, confidence)
    tail_returns = returns[returns <= -var]
    if len(tail_returns) == 0:
        return var
    return abs(tail_returns.mean())


def calculate_information_ratio(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """
    计算信息比率 - 主动收益/跟踪误差
    """
    if len(returns) < 2 or len(benchmark_returns) < 2:
        return 0.0
    active_returns = returns - benchmark_returns
    tracking_error = active_returns.std()
    if tracking_error == 0:
        return 0.0
    return (active_returns.mean() / tracking_error) * np.sqrt(252)


def calculate_max_consecutive_losses(returns: pd.Series) -> int:
    """计算最大连续亏损次数"""
    if len(returns) == 0:
        return 0
    consecutive = 0
    max_consecutive = 0
    for r in returns:
        if r < 0:
            consecutive += 1
            max_consecutive = max(max_consecutive, consecutive)
        else:
            consecutive = 0
    return max_consecutive


def calculate_win_loss_ratio(trades: List[BacktestTrade]) -> float:
    """
    计算盈亏比 - 平均盈利/平均亏损
    """
    if not trades:
        return 0.0
    wins = [t.pnl for t in trades if t.pnl > 0]
    losses = [abs(t.pnl) for t in trades if t.pnl < 0]
    if not wins or not losses:
        return 0.0
    avg_win = sum(wins) / len(wins)
    avg_loss = sum(losses) / len(losses)
    if avg_loss == 0:
        return 0.0
    return avg_win / avg_loss


def calculate_profit_factor(trades: List[BacktestTrade]) -> float:
    """
    计算利润因子 - 总盈利/总亏损
    """
    if not trades:
        return 0.0
    total_profit = sum(t.pnl for t in trades if t.pnl > 0)
    total_loss = abs(sum(t.pnl for t in trades if t.pnl < 0))
    if total_loss == 0:
        return float('inf') if total_profit > 0 else 0.0
    return total_profit / total_loss


def calculate_risk_metrics(
    portfolio_values: List[dict],
    benchmark_values: List[dict] = None,
    trades: List[BacktestTrade] = None
) -> RiskMetrics:
    """
    计算完整风险指标
    """
    if not portfolio_values or len(portfolio_values) < 2:
        return RiskMetrics(0, 0, 0, 0, 0, 0, 0, 0, 0)

    values = pd.Series([p['value'] for p in portfolio_values])
    returns = values.pct_change().dropna()

    var_95 = calculate_var(returns, 0.95)
    var_99 = calculate_var(returns, 0.99)
    cvar_95 = calculate_cvar(returns, 0.95)

    max_consecutive = calculate_max_consecutive_losses(returns)

    wl_ratio = calculate_win_loss_ratio(trades) if trades else 0.0
    profit_factor = calculate_profit_factor(trades) if trades else 0.0

    beta = 0.0
    alpha = 0.0
    tracking_error = 0.0

    if benchmark_values and len(benchmark_values) > 1:
        bench_values = pd.Series([p['value'] for p in benchmark_values])
        bench_returns = bench_values.pct_change().dropna()

        min_len = min(len(returns), len(bench_returns))
        if min_len > 1:
            aligned_returns = returns.iloc[-min_len:].reset_index(drop=True)
            aligned_bench = bench_returns.iloc[-min_len:].reset_index(drop=True)

            covariance = aligned_returns.cov(aligned_bench)
            bench_variance = aligned_bench.var()
            if bench_variance != 0:
                beta = covariance / bench_variance

            excess_returns = aligned_returns - aligned_bench
            alpha = excess_returns.mean() * 252 - 0.03 * beta
            tracking_error = excess_returns.std() * np.sqrt(252)

    return RiskMetrics(
        var_95=var_95,
        var_99=var_99,
        cvar_95=cvar_95,
        max_consecutive_loss=max_consecutive,
        win_loss_ratio=wl_ratio,
        profit_factor=profit_factor,
        beta=beta,
        alpha=alpha,
        tracking_error=tracking_error
    )


def calculate_monthly_returns(portfolio_values: List[dict]) -> List:
    """计算月度收益率"""
    from core.strategy.data_models import MonthlyReturn
    if not portfolio_values:
        return []

    monthly_data = {}
    for p in portfolio_values:
        date_parts = p['date'].split('-')
        year, month = int(date_parts[0]), int(date_parts[1])
        key = (year, month)
        if key not in monthly_data:
            monthly_data[key] = {'values': [], 'start_value': p['value']}
        monthly_data[key]['values'].append(p['value'])
        monthly_data[key]['end_value'] = p['value']

    monthly_returns = []
    for (year, month), data in sorted(monthly_data.items()):
        if len(data['values']) > 1:
            start_val = data['values'][0]
            end_val = data['values'][-1]
            ret = (end_val - start_val) / start_val
            monthly_returns.append(MonthlyReturn(year, month, start_val, end_val, ret))

    return monthly_returns


def calculate_annual_returns(portfolio_values: List[dict]) -> dict:
    """计算年度收益率"""
    monthly = calculate_monthly_returns(portfolio_values)
    annual = {}
    for m in monthly:
        if m.year not in annual:
            annual[m.year] = 1.0
        annual[m.year] *= (1 + m.return_pct)
    return {year: (ret - 1) * 100 for year, ret in annual.items()}
