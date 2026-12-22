"""
Strategy Optimizer
==================
策略竞争力优化器 - 自动评估、排名和权重优化

核心功能:
1. 滚动回测对比所有策略 (TrendFollow, Momentum, MACD, Bollinger, KDJ, MultiFactor, Combined, AdaptiveEnsemble)
2. 计算全面性能指标: Sharpe, Sortino, Calmar, 最大回撤, 胜率, 利润因子, Alpha, 信息比率
3. 按综合得分排名策略
4. 自动选择Top-N策略进入集成组合
5. 基于近期表现(指数衰减加权)建议最优权重

使用方法:
    from core.strategy.strategy_optimizer import (
        StrategyOptimizer,
        optimize_strategy_weights,
        rank_strategies,
        run_strategy_comparison,
        get_optimal_ensemble,
    )
    
    # 一键优化
    weights = optimize_strategy_weights(prices, returns)
    
    # 获取排名
    rankings = rank_strategies(prices, returns)
    
    # 完整对比
    comparison = run_strategy_comparison(prices, volume=volume)
    
    # 获取最优集成组合
    ensemble = get_optimal_ensemble(prices, returns, top_n=4)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.strategy.base import BaseStrategy, StockData
from core.strategy.trend import TrendFollowingStrategy
from core.strategy.momentum import MomentumStrategy
from core.strategy.macd import MACDStrategy
from core.strategy.bollinger import BollingerBandsStrategy
from core.strategy.kdj import KDJStrategy
from core.strategy.multi_factor import MultiFactorStrategy
from core.strategy.combined import CombinedIndicatorStrategy
from core.strategy.adaptive_ensemble import AdaptiveEnsembleStrategy


# ──────────────────────────────────────────────────────────────
# Data Models
# ──────────────────────────────────────────────────────────────


class StrategyName(str, Enum):
    """所有可评估策略的名称枚举"""
    TREND = "TrendFollowing"
    MOMENTUM = "Momentum"
    MACD = "MACD"
    BOLLINGER = "BollingerBands"
    KDJ = "KDJ"
    MULTI_FACTOR = "MultiFactor"
    COMBINED = "CombinedIndicator"
    ADAPTIVE_ENSEMBLE = "AdaptiveEnsemble"


@dataclass
class StrategyMetrics:
    """单策略的全面性能指标"""
    strategy_name: str
    total_return: float = 0.0          # 总收益率
    annual_return: float = 0.0         # 年化收益率
    sharpe_ratio: float = 0.0           # 夏普比率
    sortino_ratio: float = 0.0          # 索提诺比率
    calmar_ratio: float = 0.0           # 卡玛比率
    max_drawdown: float = 0.0           # 最大回撤 (正数表示亏损幅度)
    win_rate: float = 0.0               # 胜率
    profit_factor: float = 0.0          # 利润因子
    alpha_vs_benchmark: float = 0.0     # 相对基准的 Alpha
    information_ratio: float = 0.0      # 信息比率
    volatility: float = 0.0             # 年化波动率
    var_95: float = 0.0                  # 95% VaR
    cvar_95: float = 0.0                 # 95% CVaR
    composite_score: float = 0.0        # 综合得分 (用于排名)
    trade_count: int = 0                # 交易次数 (非零收益日数)
    avg_trade_return: float = 0.0       # 平均单笔收益


@dataclass
class StrategyRanking:
    """策略排名结果"""
    rank: int
    metrics: StrategyMetrics


@dataclass
class EnsembleRecommendation:
    """集成组合推荐"""
    selected_strategies: List[str]
    weights: Dict[str, float]
    expected_sharpe: float
    expected_return: float
    expected_drawdown: float
    composite_score: float
    details: str = ""


# ──────────────────────────────────────────────────────────────
# OHLCV generation from price series
# ──────────────────────────────────────────────────────────────

def _generate_ohlcv_from_prices(
    prices: pd.Series,
    volume: Optional[pd.Series] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """从价格序列生成伪 OHLCV DataFrame"""
    n = len(prices)
    rng_vol = np.random.RandomState(seed)
    if volume is not None and len(volume) == n:
        base_vol = volume.values
    else:
        base_vol = rng_vol.uniform(100000, 1000000, n)

    rng_open = np.random.RandomState(seed + 1)
    rng_high = np.random.RandomState(seed + 2)
    rng_low = np.random.RandomState(seed + 3)

    data = pd.DataFrame({
        'close': prices.values.astype(float),
        'open': prices.values * (1 + rng_open.normal(0, 0.002, n)),
        'high': np.maximum(
            prices.values * (1 + np.abs(rng_high.normal(0, 0.005, n))),
            prices.values,
        ),
        'low': np.minimum(
            prices.values * (1 - np.abs(rng_low.normal(0, 0.005, n))),
            prices.values,
        ),
        'volume': base_vol.astype(float),
    })
    return data


# ──────────────────────────────────────────────────────────────
# Strategy signal simulation
# ──────────────────────────────────────────────────────────────


def _simulate_strategy_signals(
    strategy: BaseStrategy,
    df: pd.DataFrame,
    code: str = "TEST",
    min_warmup: int = 65,
) -> List[str]:
    """
    模拟策略在整段数据上的日级信号序列.
    
    从 min_warmup 开始滚动窗口调用 generate_signals,
    返回信号列表 (长度 = len(df) - min_warmup + 1).
    """
    signals: List[str] = []
    for i in range(min_warmup, len(df) + 1):
        sub_df = df.iloc[:i]
        sig = strategy.generate_signals(code, sub_df)
        signals.append(sig[0])
    return signals


def _signals_to_returns(
    signals: List[str],
    price_returns: pd.Series,
) -> pd.Series:
    """
    将信号序列转换为策略收益率序列.
    
    当信号为 BUY/STRONG_BUY/WEAK_BUY 时, 策略进入多头持仓,
    持续持有直到出现 SELL 信号. 持仓期间获得市场收益,
    空仓期间收益为0.
    """
    n = len(signals)
    n_ret = len(price_returns)
    strat_returns = pd.Series(0.0, index=price_returns.index, dtype=float)
    
    # 偏移量: 信号索引 i 对应 price_returns 的索引也是 i
    # (因为信号是从价格数据的 min_warmup 之后生成的)
    in_position = False

    for i in range(n):
        if i >= n_ret:
            break
        sig = signals[i]
        if sig in ('BUY', 'STRONG_BUY', 'WEAK_BUY'):
            in_position = True
        elif sig in ('SELL', 'STRONG_SELL', 'WEAK_SELL'):
            in_position = False

        if in_position and i + 1 < n_ret:
            strat_returns.iloc[i + 1] = price_returns.iloc[i + 1]

    return strat_returns


def _build_portfolio_curve(
    strategy_returns: pd.Series,
    initial: float = 100000.0,
) -> pd.Series:
    """从收益率序列构建净值曲线"""
    return initial * (1 + strategy_returns).cumprod()


def _fallback_returns(
    signals: List[str],
    price_returns: pd.Series,
    min_exposure: float = 0.3,
) -> pd.Series:
    """
    后备方案: 当策略不产生有效的买卖信号时,
    基于信号偏置 (buy比例 - sell比例) 计算收益.
    """
    strat_returns = pd.Series(0.0, index=price_returns.index, dtype=float)
    buy_count = sum(1 for s in signals if s in ('BUY', 'STRONG_BUY', 'WEAK_BUY'))
    sell_count = sum(1 for s in signals if s in ('SELL', 'STRONG_SELL', 'WEAK_SELL'))
    total = len(signals)
    if total == 0:
        return strat_returns
    bias = (buy_count - sell_count) / max(total, 1)
    exposure = max(abs(bias), min_exposure)
    for i in range(len(strat_returns)):
        strat_returns.iloc[i] = price_returns.iloc[i] * exposure
    return strat_returns


# ──────────────────────────────────────────────────────────────
# Metric calculations
# ──────────────────────────────────────────────────────────────


def _calc_sharpe(returns: pd.Series, risk_free: float = 0.03) -> float:
    if len(returns) < 3:
        return float('nan')
    if returns.std() == 0:
        return 0.0
    excess = returns - risk_free / 252
    return excess.mean() / returns.std() * np.sqrt(252)


def _calc_sortino(returns: pd.Series, risk_free: float = 0.03) -> float:
    if len(returns) < 2:
        return 0.0
    neg = returns[returns < 0]
    if len(neg) == 0:
        return _calc_sharpe(returns, risk_free) * 1.2
    downside_std = neg.std()
    if downside_std == 0:
        return _calc_sharpe(returns, risk_free) * 1.2
    excess = returns.mean() - risk_free / 252
    return excess / downside_std * np.sqrt(252)


def _calc_max_drawdown(prices: pd.Series) -> float:
    if len(prices) < 2:
        return 0.0
    peak = prices.expanding(min_periods=1).max()
    drawdown = (prices - peak) / peak
    return abs(drawdown.min())


def _calc_calmar(annual_return: float, max_dd: float) -> float:
    if max_dd == 0 or not (annual_return == annual_return):  # max_dd==0 or NaN
        return 0.0
    return annual_return / max_dd


def _calc_win_rate(returns: pd.Series) -> float:
    nonzero = returns[returns != 0]
    if len(nonzero) == 0:
        return 0.0
    return len(nonzero[nonzero > 0]) / len(nonzero)


def _calc_profit_factor(returns: pd.Series) -> float:
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    if losses == 0:
        return float('inf') if gains > 0 else 0.0
    return gains / losses


def _calc_alpha(returns: pd.Series, bench_returns: pd.Series) -> float:
    if len(returns) < 2 or len(bench_returns) < 2:
        return 0.0
    min_len = min(len(returns), len(bench_returns))
    a = returns.iloc[-min_len:].reset_index(drop=True)
    b = bench_returns.iloc[-min_len:].reset_index(drop=True)
    active = a - b
    beta = a.cov(b) / b.var() if b.var() > 0 else 0.0
    return active.mean() * 252 - 0.03 * beta


def _calc_information_ratio(returns: pd.Series, bench_returns: pd.Series) -> float:
    if len(returns) < 2 or len(bench_returns) < 2:
        return 0.0
    min_len = min(len(returns), len(bench_returns))
    a = returns.iloc[-min_len:].reset_index(drop=True)
    b = bench_returns.iloc[-min_len:].reset_index(drop=True)
    active = a - b
    te = active.std()
    if te == 0:
        return 0.0
    return (active.mean() / te) * np.sqrt(252)


def _calc_var(returns: pd.Series, confidence: float = 0.95) -> float:
    if len(returns) < 10:
        return 0.0
    s = returns.sort_values()
    idx = int((1 - confidence) * len(s))
    return abs(s.iloc[idx])


def _calc_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    if len(returns) < 10:
        return 0.0
    var_val = _calc_var(returns, confidence)
    tail = returns[returns <= -var_val]
    return abs(tail.mean()) if len(tail) > 0 else var_val


def _calc_vol(returns: pd.Series) -> float:
    """年化波动率"""
    if len(returns) < 2:
        return 0.0
    return returns.std() * np.sqrt(252)


# ──────────────────────────────────────────────────────────────
# Composite scoring
# ──────────────────────────────────────────────────────────────

_COMPOSITE_WEIGHTS: Dict[str, float] = {
    'sharpe_ratio': 0.25,
    'sortino_ratio': 0.15,
    'calmar_ratio': 0.10,
    'max_drawdown': -0.15,
    'win_rate': 0.10,
    'profit_factor': 0.10,
    'alpha_vs_benchmark': 0.10,
    'information_ratio': 0.10,
    'volatility': -0.05,
}


def _normalize_column(series: pd.Series, high_better: bool = True) -> pd.Series:
    """Min-Max 归一化到 [0, 1]"""
    mn, mx = series.min(), series.max()
    if mx - mn < 1e-12:
        return pd.Series(0.5, index=series.index)
    norm = (series - mn) / (mx - mn)
    return norm if high_better else (1 - norm)


def _compute_composite_score(metrics_df: pd.DataFrame) -> pd.Series:
    """按权重计算综合得分, 结果归一化到 [0, 1]"""
    score = pd.Series(0.0, index=metrics_df.index)
    total_weight = 0.0
    for metric, weight in _COMPOSITE_WEIGHTS.items():
        if metric in metrics_df.columns:
            high_better = weight > 0
            norm = _normalize_column(metrics_df[metric], high_better=high_better)
            score += abs(weight) * norm
            total_weight += abs(weight)
    # 归一化到 [0, 1]
    if total_weight > 0:
        score = score / total_weight
    return score.clip(0.0, 1.0)


# ──────────────────────────────────────────────────────────────
# Core Optimizer
# ──────────────────────────────────────────────────────────────


class StrategyOptimizer:
    """
    策略竞争力优化器
    
    自动运行多个策略的回测对比, 计算全面性能指标,
    进行排名并建议最优组合权重.
    """

    # 映射 StrategyName → 策略实例创建函数
    STRATEGY_CREATORS: Dict[StrategyName, Callable[[], BaseStrategy]] = {
        StrategyName.TREND: lambda: TrendFollowingStrategy(),
        StrategyName.MOMENTUM: lambda: MomentumStrategy(),
        StrategyName.MACD: lambda: MACDStrategy(),
        StrategyName.BOLLINGER: lambda: BollingerBandsStrategy(),
        StrategyName.KDJ: lambda: KDJStrategy(),
        StrategyName.MULTI_FACTOR: lambda: MultiFactorStrategy(),
        StrategyName.COMBINED: lambda: CombinedIndicatorStrategy(),
        StrategyName.ADAPTIVE_ENSEMBLE: lambda: AdaptiveEnsembleStrategy(),
    }

    def __init__(
        self,
        rolling_window: int = 60,
        decay_rate: float = 0.02,
        top_n: int = 4,
        risk_free_rate: float = 0.03,
    ):
        self.rolling_window = rolling_window
        self.decay_rate = decay_rate
        self.top_n = top_n
        self.risk_free_rate = risk_free_rate

    # ── public API ──

    def evaluate_strategy(
        self,
        prices: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        volume: Optional[pd.Series] = None,
    ) -> StrategyMetrics:
        """
        评估单个策略 (默认 TrendFollowing).
        
        使用 evaluate_specific_strategy() 指定策略.
        """
        return self.evaluate_specific_strategy(
            StrategyName.TREND, prices, benchmark_returns, volume,
        )

    def evaluate_specific_strategy(
        self,
        strategy_name: StrategyName,
        prices: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        volume: Optional[pd.Series] = None,
    ) -> StrategyMetrics:
        """评估指定策略"""
        df = _generate_ohlcv_from_prices(prices, volume)
        creator = self.STRATEGY_CREATORS[strategy_name]
        strategy = creator()
        return self._evaluate_single_strategy(strategy, df, prices, benchmark_returns, strategy_name.value)

    def evaluate_all_strategies(
        self,
        prices: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        volume: Optional[pd.Series] = None,
    ) -> Dict[str, StrategyMetrics]:
        """运行所有策略回测"""
        df = _generate_ohlcv_from_prices(prices, volume)
        results: Dict[str, StrategyMetrics] = {}

        for sname, creator in self.STRATEGY_CREATORS.items():
            try:
                strategy = creator()
                m = self._evaluate_single_strategy(
                    strategy, df, prices, benchmark_returns, sname.value,
                )
                results[sname.value] = m
            except Exception as exc:
                warnings.warn(f"Strategy {sname.value} evaluation failed: {exc}")
                results[sname.value] = StrategyMetrics(strategy_name=sname.value)

        return results

    def rank_strategies(
        self,
        prices: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        volume: Optional[pd.Series] = None,
    ) -> List[StrategyRanking]:
        """排名所有策略，按综合得分降序"""
        all_metrics = self.evaluate_all_strategies(prices, benchmark_returns, volume)

        records = []
        for name, m in all_metrics.items():
            records.append({
                'strategy_name': name,
                'sharpe_ratio': m.sharpe_ratio,
                'sortino_ratio': m.sortino_ratio,
                'calmar_ratio': m.calmar_ratio,
                'max_drawdown': m.max_drawdown,
                'win_rate': m.win_rate,
                'profit_factor': m.profit_factor,
                'alpha_vs_benchmark': m.alpha_vs_benchmark,
                'information_ratio': m.information_ratio,
                'volatility': m.volatility,
            })

        df = pd.DataFrame(records)
        if len(df) == 0:
            return []

        scores = _compute_composite_score(df)
        for i, score in scores.items():
            all_metrics[df.loc[i, 'strategy_name']].composite_score = float(score)

        sorted_metrics = sorted(
            all_metrics.values(),
            key=lambda m: m.composite_score,
            reverse=True,
        )
        return [
            StrategyRanking(rank=i + 1, metrics=m)
            for i, m in enumerate(sorted_metrics)
        ]

    def optimize_strategy_weights(
        self,
        prices: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        trade_returns: Optional[np.ndarray] = None,
        volume: Optional[pd.Series] = None,
    ) -> Dict[str, float]:
        """
        计算最优策略权重（指数衰减加权）
        
        权重基于各策略综合表现排名, 排名越高权重越大,
        使用指数衰减因子区分不同排名策略的重要性.
        
        Args:
            prices: 价格序列
            benchmark_returns: 基准收益率
            trade_returns: 每笔交易收益率 (可选)
            volume: 成交量序列 (可选)
            
        Returns:
            策略名 → 权重的字典，权重和为 1.0
        """
        rankings = self.rank_strategies(prices, benchmark_returns, volume)
        if len(rankings) == 0:
            return {}
        if len(rankings) == 1:
            return {rankings[0].metrics.strategy_name: 1.0}

        raw_weights: Dict[str, float] = {}
        for ranking in rankings:
            decay = np.exp(-self.decay_rate * (ranking.rank - 1))
            raw_weights[ranking.metrics.strategy_name] = (
                float(decay * max(ranking.metrics.composite_score, 0.01))
            )

        total = sum(raw_weights.values())
        if total <= 0:
            return {name: 1.0 / len(raw_weights) for name in raw_weights}
        return {name: w / total for name, w in raw_weights.items()}

    def get_optimal_ensemble(
        self,
        prices: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        volume: Optional[pd.Series] = None,
    ) -> EnsembleRecommendation:
        """
        获取最优集成组合建议
        
        自动选择 Top-N 策略，计算最优权重，并预测组合表现.
        
        Returns:
            EnsembleRecommendation 包含选中的策略、权重和预期表现
        """
        rankings = self.rank_strategies(prices, benchmark_returns, volume)
        if len(rankings) == 0:
            return EnsembleRecommendation(
                selected_strategies=[],
                weights={},
                expected_sharpe=0.0,
                expected_return=0.0,
                expected_drawdown=0.0,
                composite_score=0.0,
                details="No strategies evaluated",
            )

        top_rankings = rankings[:min(self.top_n, len(rankings))]
        selected_names = [r.metrics.strategy_name for r in top_rankings]

        raw_weights: Dict[str, float] = {}
        for r in top_rankings:
            decay = np.exp(-self.decay_rate * (r.rank - 1))
            raw_weights[r.metrics.strategy_name] = (
                float(decay * max(r.metrics.composite_score, 0.01))
            )

        total = sum(raw_weights.values())
        if total > 0:
            weights = {name: w / total for name, w in raw_weights.items()}
        else:
            n_sel = len(selected_names)
            weights = {name: 1.0 / n_sel for name in selected_names}

        # Weighted ensemble estimate
        w_list = [weights[name] for name in selected_names]
        expected_sharpe = sum(w * r.metrics.sharpe_ratio for w, r in zip(w_list, top_rankings))
        expected_return = sum(w * r.metrics.annual_return for w, r in zip(w_list, top_rankings))
        expected_drawdown = sum(w * r.metrics.max_drawdown for w, r in zip(w_list, top_rankings))
        composite = sum(w * r.metrics.composite_score for w, r in zip(w_list, top_rankings))

        details = (
            f"Top {len(selected_names)} of {len(rankings)} strategies selected. "
            f"Composite score: {composite:.4f}"
        )

        return EnsembleRecommendation(
            selected_strategies=selected_names,
            weights=weights,
            expected_sharpe=expected_sharpe,
            expected_return=expected_return,
            expected_drawdown=expected_drawdown,
            composite_score=composite,
            details=details,
        )

    # ── internal ──

    def _evaluate_single_strategy(
        self,
        strategy: BaseStrategy,
        df: pd.DataFrame,
        prices: pd.Series,
        benchmark_returns: Optional[pd.Series],
        strategy_name: str,
    ) -> StrategyMetrics:
        """Evaluate a single strategy instance on OHLCV data."""
        price_returns = prices.pct_change(fill_method=None).dropna()
        bench = benchmark_returns if benchmark_returns is not None else price_returns

        # Generate signals via rolling window
        signals = _simulate_strategy_signals(strategy, df)

        # Convert signals to returns
        strat_returns = _signals_to_returns(signals, price_returns)

        # If strategy produced no actionable returns, use fallback
        active_days = (strat_returns != 0).sum()
        if active_days == 0:
            strat_returns = _fallback_returns(signals, price_returns)
            active_days = (strat_returns != 0).sum()

        portfolio_values = _build_portfolio_curve(strat_returns)

        # Compute metrics
        n_days = max(len(portfolio_values) - 1, 1)
        annual_ret = (
            (portfolio_values.iloc[-1] / portfolio_values.iloc[0]) ** (252 / n_days) - 1
        )
        max_dd = _calc_max_drawdown(portfolio_values)

        return StrategyMetrics(
            strategy_name=strategy_name,
            total_return=(portfolio_values.iloc[-1] / portfolio_values.iloc[0] - 1) * 100,
            annual_return=annual_ret * 100,
            sharpe_ratio=_calc_sharpe(strat_returns),
            sortino_ratio=_calc_sortino(strat_returns),
            calmar_ratio=_calc_calmar(annual_ret, max_dd),
            max_drawdown=max_dd,
            win_rate=_calc_win_rate(strat_returns),
            profit_factor=_calc_profit_factor(strat_returns),
            alpha_vs_benchmark=_calc_alpha(strat_returns, bench) * 100,
            information_ratio=_calc_information_ratio(strat_returns, bench),
            volatility=_calc_vol(strat_returns),
            var_95=_calc_var(strat_returns),
            cvar_95=_calc_cvar(strat_returns),
            trade_count=int(active_days),
            avg_trade_return=(
                float(strat_returns[strat_returns != 0].mean())
                if active_days > 0
                else 0.0
            ),
        )


# ──────────────────────────────────────────────────────────────
# Convenience functions
# ──────────────────────────────────────────────────────────────


def optimize_strategy_weights(
    prices: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    volume: Optional[pd.Series] = None,
) -> Dict[str, float]:
    """便捷函数：计算最优策略权重"""
    optimizer = StrategyOptimizer()
    return optimizer.optimize_strategy_weights(prices, benchmark_returns, volume)


def rank_strategies(
    prices: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    volume: Optional[pd.Series] = None,
) -> List[StrategyRanking]:
    """便捷函数：获取策略排名"""
    optimizer = StrategyOptimizer()
    return optimizer.rank_strategies(prices, benchmark_returns, volume)


def run_strategy_comparison(
    prices: pd.Series,
    volume: Optional[pd.Series] = None,
) -> Dict[str, StrategyMetrics]:
    """便捷函数：运行所有策略对比"""
    optimizer = StrategyOptimizer()
    return optimizer.evaluate_all_strategies(prices, volume=volume)


def get_optimal_ensemble(
    prices: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    volume: Optional[pd.Series] = None,
) -> EnsembleRecommendation:
    """便捷函数：获取最优集成组合建议"""
    optimizer = StrategyOptimizer()
    return optimizer.get_optimal_ensemble(prices, benchmark_returns, volume)
