"""
Risk Metrics Module

风险指标数据类定义
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from core.utils.vectorization import safe_itertuples, vectorized_mean, vectorized_std, vectorized_max_drawdown


# ===== Input Validation Utilities =====

def validate_not_empty(data: any, name: str = "input") -> None:
    """验证数据非空"""
    if data is None:
        raise ValueError(f"{name} cannot be None")
    if isinstance(data, (list, pd.DataFrame, np.ndarray)) and len(data) == 0:
        raise ValueError(f"{name} cannot be empty")


def validate_range(value: float, min_val: float, max_val: float, name: str = "value") -> None:
    """验证数值在指定范围内"""
    if not (min_val <= value <= max_val):
        raise ValueError(f"{name} must be in [{min_val}, {max_val}], got {value}")


def handle_nan_inf(value: float, default: float = 0.0) -> float:
    """处理 NaN 和 Inf 值，返回安全默认值"""
    if np.isnan(value) or np.isinf(value):
        return default
    return value


# ===== Enum Classes =====

class LogLevel(Enum):
    """日志级别"""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class RiskEventType(Enum):
    """风险事件类型"""
    POSITION_LIMIT = "position_limit"
    DRAWDOWN_LIMIT = "drawdown_limit"
    SINGLE_POSITION_LIMIT = "single_position"
    CASH_SHORTAGE = "cash_shortage"
    LEVERAGE_LIMIT = "leverage_limit"
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    ACCOUNT_LOCKED = "account_locked"
    TRADING_BAN = "trading_ban"
    VOLATILITY_SPIKE = "volatility_spike"
    CORRELATION_BREAK = "correlation_break"
    DRAWDOWN_WARNING = "drawdown_warning"
    ZERO_PRICE = "zero_price"
    SHORT_POSITION = "short_position"
    LOW_CONFIDENCE_SIGNAL = "low_confidence_signal"


@dataclass(frozen=True)
class RiskEvent:
    """风险事件"""
    event_id: str
    event_type: str
    level: str
    message: str
    timestamp: str
    details: Dict = field(default_factory=dict)
    resolved: bool = False
    resolve_time: Optional[str] = None
    resolve_action: str = ""


@dataclass(frozen=True)
class TradeLog:
    """交易日志"""
    log_id: str
    timestamp: str
    action: str
    code: str
    name: str
    price: float
    shares: int
    amount: float
    commission: float
    balance_before: float
    balance_after: float
    strategy: str
    order_id: str
    notes: str = ""


@dataclass(frozen=True)
class PositionSnapshot:
    """持仓快照"""
    snapshot_id: str
    timestamp: str
    code: str
    name: str
    shares: int
    avg_cost: float
    current_price: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    position_pct: float


@dataclass(frozen=True)
class CapitalSnapshot:
    """资金快照"""
    snapshot_id: str
    timestamp: str
    cash: float
    frozen_cash: float
    market_value: float
    total_assets: float
    total_pnl: float
    total_pnl_pct: float
    peak_assets: float
    drawdown: float
    position_pct: float


@dataclass(frozen=True)
class RiskMetrics:
    """风险指标"""
    var_95: float = 0.0
    var_99: float = 0.0
    cvar_95: float = 0.0
    max_consecutive_loss: int = 0
    win_loss_ratio: float = 0.0
    profit_factor: float = 0.0
    beta: float = 0.0
    alpha: float = 0.0
    tracking_error: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    volatility: float = 0.0


@dataclass(frozen=True)
class RiskMetricsSnapshot:
    """风险指标快照"""
    snapshot_id: str
    timestamp: str
    var_95: float
    var_99: float
    cvar_95: float
    max_consecutive_loss: int
    win_loss_ratio: float
    profit_factor: float
    beta: float
    alpha: float
    tracking_error: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    volatility: float


@dataclass(frozen=True)
class StrategyPerformance:
    """策略性能快照"""
    strategy_id: str
    strategy_name: str
    timestamp: str
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    max_drawdown: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    total_return: float
    period_return: float


def calculate_var(returns: List[float], confidence: float = 0.95) -> float:
    """计算 Value at Risk (VaR)
    
    Args:
        returns: 收益列表
        confidence: 置信水平，必须在 (0, 1) 范围内
    
    Returns:
        VaR 值（正数）
    """
    validate_not_empty(returns, "returns")
    validate_range(confidence, 0.0, 1.0, "confidence")
    
    sorted_returns = sorted(returns)
    index = int((1 - confidence) * len(sorted_returns))
    var = abs(sorted_returns[min(max(0, index), len(sorted_returns) - 1)])
    return handle_nan_inf(var, 0.0)


def calculate_cvar(returns: List[float], confidence: float = 0.95) -> float:
    """计算 Conditional Value at Risk (CVaR)"""
    if not returns:
        return 0.0
    var = calculate_var(returns, confidence)
    tail_returns = [r for r in returns if r <= -var]
    return abs(sum(tail_returns) / len(tail_returns)) if tail_returns else var


def calculate_sharpe_ratio(returns: List[float], risk_free_rate: float = 0.0) -> float:
    """计算夏普比率"""
    if not returns or len(returns) < 2:
        return 0.0
    mean = vectorized_mean(returns)
    excess_return = mean - risk_free_rate
    std_return = vectorized_std(returns)
    return excess_return / std_return if std_return > 0 else 0.0


def calculate_sortino_ratio(returns, risk_free_rate: float = 0.0) -> float:
    """计算索提诺比率

    Args:
        returns: 收益列表（List[float] 或 pd.Series）
        risk_free_rate: 无风险利率

    Returns:
        索提诺比率，范围限制在 [-100, 100]
    """
    # 支持 List[float] 或 pd.Series
    if isinstance(returns, pd.Series):
        returns = returns.tolist()

    validate_not_empty(returns, "returns")

    # validate_not_empty 已保证非空，无需重复检查
    mean = sum(returns) / len(returns)
    excess_return = mean - risk_free_rate
    # 下行偏差: 计算低于无风险利率的收益偏离
    returns_arr = np.array(returns)
    downside_mask = returns_arr < risk_free_rate
    downside_returns = returns_arr[downside_mask] - risk_free_rate
    if downside_returns.size == 0:
        ratio = float('inf') if excess_return > 0 else 0.0
        return handle_nan_inf(ratio, 0.0)
    downside_std = np.sqrt(np.mean(downside_returns ** 2))
    if downside_std == 0:
        return handle_nan_inf(0.0, 0.0)
    ratio = excess_return / downside_std
    # 防止无穷大值导致JSON序列化失败和下游计算异常
    ratio = min(max(ratio, -100.0), 100.0)
    return handle_nan_inf(ratio, 0.0)


def calculate_max_drawdown(assets: List[float]) -> float:
    """计算最大回撤"""
    if not assets:
        return 0.0
    assets_arr = np.array(assets)
    peak = assets_arr[0]
    max_dd = 0.0
    running_max = np.maximum.accumulate(assets_arr)
    drawdowns = (running_max - assets_arr) / running_max
    return float(np.max(drawdowns))


def calculate_win_loss_ratio(trades: List[Dict]) -> float:
    """计算胜负比"""
    wins = [t for t in trades if t.get('pnl', 0) > 0]
    losses = [t for t in trades if t.get('pnl', 0) < 0]
    avg_win = sum(t.get('pnl', 0) for t in wins) / len(wins) if wins else 0
    avg_loss = abs(sum(t.get('pnl', 0) for t in losses) / len(losses)) if losses else 0
    return avg_win / avg_loss if avg_loss > 0 else 0.0


def calculate_profit_factor(trades: List[Dict]) -> float:
    """计算盈利因子"""
    gross_profit = sum(t.get('pnl', 0) for t in trades if t.get('pnl', 0) > 0)
    gross_loss = abs(sum(t.get('pnl', 0) for t in trades if t.get('pnl', 0) < 0))
    return gross_profit / gross_loss if gross_loss > 0 else 0.0


def calculate_calmar_ratio(returns: List[float], max_drawdown: float) -> float:
    """计算卡尔玛比率"""
    if not returns or max_drawdown == 0:
        return 0.0
    annual_return = (sum(returns) / len(returns)) * 252  # 假设一年252个交易日
    return annual_return / max_drawdown


def calculate_composite_risk_summary(
    returns: List[float],
    assets: List[float],
    trades: List[Dict],
    benchmark_returns: Optional[List[float]] = None,
    risk_free_rate: float = 0.0
) -> Dict[str, float]:
    """计算综合风险指标摘要

    一键计算所有核心风险与绩效指标，适用于报告生成、Web 展示或策略评估。

    Args:
        returns: 策略日/期收益率列表
        assets: 资产净值序列
        trades: 交易日志列表（每项需包含 pnl 键）
        benchmark_returns: 基准收益率列表（可选，用于计算 alpha/beta）
        risk_free_rate: 无风险利率（默认 0）

    Returns:
        包含所有关键指标的字典
    """
    validate_not_empty(returns, "returns")
    validate_not_empty(assets, "assets")

    # 基本风险指标
    var_95 = calculate_var(returns, 0.95)
    var_99 = calculate_var(returns, 0.99)
    cvar_95 = calculate_cvar(returns, 0.95)
    max_dd = calculate_max_drawdown(assets)
    volatility = handle_nan_inf(float(np.std(returns)), 0.0)

    # 绩效比率
    sharpe = calculate_sharpe_ratio(returns, risk_free_rate)
    sortino = calculate_sortino_ratio(returns, risk_free_rate)
    calmar = calculate_calmar_ratio(returns, max_dd)

    # 交易统计
    win_loss = calculate_win_loss_ratio(trades) if trades else 0.0
    profit_factor = calculate_profit_factor(trades) if trades else 0.0
    win_rate = len([t for t in trades if t.get('pnl', 0) > 0]) / len(trades) if trades else 0.0

    # 连续亏损
    max_consec = 0
    current_consec = 0
    for t in trades:
        if t.get('pnl', 0) < 0:
            current_consec += 1
            max_consec = max(max_consec, current_consec)
        else:
            current_consec = 0

    # 基准对比（如果提供了基准数据）
    alpha = 0.0
    beta = 0.0
    tracking_err = 0.0
    if benchmark_returns and len(benchmark_returns) == len(returns):
        bench_arr = np.array(benchmark_returns)
        ret_arr = np.array(returns)
        valid_mask = ~(np.isnan(bench_arr) | np.isnan(ret_arr))
        if valid_mask.any():
            bench_valid = bench_arr[valid_mask]
            ret_valid = ret_arr[valid_mask]
            if len(bench_valid) > 1 and np.std(bench_valid) > 0:
                beta = handle_nan_inf(
                    float(np.cov(ret_valid, bench_valid)[0][1] / np.var(bench_valid)), 0.0
                )
                alpha = handle_nan_inf(
                    float(np.mean(ret_valid) - risk_free_rate - beta * (np.mean(bench_valid) - risk_free_rate)), 0.0
                )
                tracking_err = handle_nan_inf(
                    float(np.std(ret_valid - bench_valid)), 0.0
                )

    return {
        **vars(RiskMetrics(
            var_95=var_95,
            var_99=var_99,
            cvar_95=cvar_95,
            max_consecutive_loss=max_consec,
            win_loss_ratio=win_loss,
            profit_factor=profit_factor,
            beta=beta,
            alpha=alpha,
            tracking_error=tracking_err,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            volatility=volatility,
        )),
        "max_drawdown": max_dd,
        "win_rate": win_rate,
        "total_trades": len(trades),
        "risk_free_rate_used": risk_free_rate,
    }
