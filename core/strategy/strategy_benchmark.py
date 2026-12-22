"""
Strategy Benchmarking & Comparison
====================================
策略基准测试与比较模块

功能:
- 多策略横向对比 (Sharpe/收益/回撤/胜率)
- 不同参数组合的回测比较
- 策略稳定性评估 (滚动窗口分析)
- 自动生成策略排行榜

使用方法:
    from core.strategy.strategy_benchmark import StrategyBenchmark
    benchmark = StrategyBenchmark()
    results = benchmark.compare_strategies(df, strategies)
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np
import pandas as pd

from .metrics import calculate_sharpe_ratio, calculate_max_drawdown


@dataclass
class StrategyResult:
    """单策略回测结果"""
    name: str
    total_return: float       # 总收益率 %
    annualized_return: float  # 年化收益率 %
    sharpe_ratio: float       # 夏普比率
    max_drawdown: float       # 最大回撤 %
    calmar_ratio: float       # 卡玛比率
    win_rate: float           # 胜率 %
    profit_factor: float      # 盈亏比
    num_trades: int           # 交易次数
    avg_trade_return: float   # 平均单笔收益 %
    best_trade: float         # 最佳单笔交易 %
    worst_trade: float        # 最差单笔交易 %
    avg_holding_days: float   # 平均持仓天数
    volatility: float         # 波动率 %
    sortino_ratio: float      # 索提诺比率
    score: float = 0.0        # 综合得分 (归一化)


class StrategyBenchmark:
    """
    策略基准测试工具
    
    提供多种策略的性能对比分析:
    1. 回测对比: 同一段数据, 多个策略, 公平比较
    2. 参数扫描: 同一策略, 不同参数组合
    3. 滚动窗口: 评估策略在不同市场环境下的稳定性
    4. 综合评分: 多指标加权评估
    """
    
    def __init__(
        self,
        risk_free_rate: float = 0.03,
        benchmark_return: float = 0.08,
        weights: Optional[Dict[str, float]] = None,
    ):
        self.risk_free_rate = risk_free_rate
        self.benchmark_return = benchmark_return
        self.weights = weights or {
            'sharpe_ratio': 0.30,
            'total_return': 0.20,
            'max_drawdown': 0.15,
            'win_rate': 0.15,
            'calmar_ratio': 0.10,
            'num_trades': 0.05,
        }
        # 归一化权重
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}
    
    def run_backtest(
        self,
        strategy,
        df: pd.DataFrame,
        initial_capital: float = 100000.0,
    ) -> StrategyResult:
        """
        单策略回测
        
        Args:
            strategy: 策略实例 (需有 generate_signals 方法)
            df: OHLCV DataFrame
            initial_capital: 初始资金
        """
        if len(df) < 60:
            raise ValueError("数据至少需要60条记录")
        
        balance = initial_capital
        position = 0
        entry_price = 0.0
        trades = []
        daily_equity = []
        
        # 获取最小回看窗口
        min_lookback = min(len(df) - 1, 60)
        
        for i in range(min_lookback, len(df)):
            window = df.iloc[:i+1]
            code = "BACKTEST"
            
            try:
                signals = strategy.generate_signals(code, window)
            except Exception:
                signals = ['HOLD']
            
            current_price = df['close'].iloc[i]
            signal = signals[0] if signals else 'HOLD'
            
            if signal == 'BUY' and position == 0:
                shares = int(balance * 0.95 / current_price / 100) * 100
                if shares > 0:
                    position = shares
                    entry_price = current_price
                    balance -= shares * current_price
                    trades.append({'type': 'BUY', 'price': current_price, 'shares': shares, 'date': i})
            
            elif signal == 'SELL' and position > 0:
                sell_price = current_price
                profit = (sell_price - entry_price) / entry_price
                balance += position * sell_price
                trades.append({
                    'type': 'SELL', 'price': sell_price,
                    'shares': position, 'date': i, 'profit': profit,
                })
                position = 0
                entry_price = 0.0
            
            # 记录每日权益
            daily_equity.append(balance + position * current_price)
        
        if not daily_equity:
            return StrategyResult(
                name=strategy.name,
                total_return=0.0, annualized_return=0.0,
                sharpe_ratio=0.0, max_drawdown=0.0,
                calmar_ratio=0.0, win_rate=0.0,
                profit_factor=0.0, num_trades=0,
                avg_trade_return=0.0, best_trade=0.0,
                worst_trade=0.0, avg_holding_days=0,
                volatility=0.0, sortino_ratio=0.0,
            )
        
        equity_series = pd.Series(daily_equity)
        returns = equity_series.pct_change().dropna()
        
        total_return = (equity_series.iloc[-1] - initial_capital) / initial_capital * 100
        days = len(daily_equity)
        annualized_return = ((equity_series.iloc[-1] / initial_capital) ** (252 / max(days, 1)) - 1) * 100
        sharpe = calculate_sharpe_ratio(returns, risk_free_rate=self.risk_free_rate)
        max_dd = calculate_max_drawdown(equity_series)
        
        # 交易统计
        sell_trades = [t for t in trades if t['type'] == 'SELL' and 'profit' in t]
        profits = [t['profit'] * 100 for t in sell_trades]
        win_rate = (sum(1 for p in profits if p > 0) / len(profits) * 100) if profits else 0.0
        profit_factor = abs(sum(p for p in profits if p > 0) / sum(p for p in profits if p < 0)) if profits and sum(p for p in profits if p < 0) != 0 else 0.0
        avg_trade = float(np.mean(profits)) if profits else 0.0
        best_trade = max(profits) if profits else 0.0
        worst_trade = min(profits) if profits else 0.0
        calmar = annualized_return / abs(max_dd) if max_dd != 0 else 0
        volatility = returns.std() * np.sqrt(252) * 100 if len(returns) > 0 else 0
        
        # 索提诺比率
        negative_returns = returns[returns < 0]
        downside_std = negative_returns.std() * np.sqrt(252) if len(negative_returns) > 0 else 0
        annualized_return_dec = annualized_return / 100
        sortino = (annualized_return_dec - self.risk_free_rate) / downside_std if downside_std > 0 else 0
        
        return StrategyResult(
            name=strategy.name,
            total_return=round(total_return, 2),
            annualized_return=round(annualized_return, 2),
            sharpe_ratio=round(sharpe, 3),
            max_drawdown=round(max_dd, 2),
            calmar_ratio=round(calmar, 3),
            win_rate=round(win_rate, 1),
            profit_factor=round(profit_factor, 3),
            num_trades=len(sell_trades),
            avg_trade_return=round(avg_trade, 2),
            best_trade=round(best_trade, 2),
            worst_trade=round(worst_trade, 2),
            avg_holding_days=round(days / max(len(sell_trades), 1), 1),
            volatility=round(volatility, 2),
            sortino_ratio=round(sortino, 3),
        )
    
    def compare_strategies(
        self,
        df: pd.DataFrame,
        strategies: List,
        initial_capital: float = 100000.0,
    ) -> List[StrategyResult]:
        """
        多策略对比
        
        Args:
            df: OHLCV DataFrame
            strategies: 策略实例列表
            initial_capital: 初始资金
        
        Returns:
            按综合得分排序的结果列表
        """
        results = []
        for strategy in strategies:
            try:
                result = self.run_backtest(strategy, df, initial_capital)
                results.append(result)
            except Exception as e:
                results.append(StrategyResult(
                    name=strategy.name if hasattr(strategy, 'name') else 'Unknown',
                    total_return=0, annualized_return=0,
                    sharpe_ratio=0, max_drawdown=0,
                    calmar_ratio=0, win_rate=0,
                    profit_factor=0, num_trades=0,
                    avg_trade_return=0, best_trade=0,
                    worst_trade=0, avg_holding_days=0,
                    volatility=0, sortino_ratio=0,
                ))
        
        # 计算综合评分
        if results:
            self._normalize_scores(results)
            results.sort(key=lambda r: r.score, reverse=True)
        
        return results
    
    def _normalize_scores(self, results: List[StrategyResult]):
        """归一化各指标到0-100分, 计算综合得分"""
        if len(results) <= 1:
            for r in results:
                r.score = 50.0
            return
        
        metrics_positive_high = ['total_return', 'annualized_return', 'sharpe_ratio', 'calmar_ratio', 'win_rate', 'profit_factor', 'sortino_ratio']
        metrics_negative_high = ['max_drawdown', 'volatility']
        
        score_matrix = {}
        
        for metric in self.weights:
            values = [getattr(r, metric) for r in results]
            min_v, max_v = min(values), max(values)
            range_v = max_v - min_v if max_v != min_v else 1
            
            for i, r in enumerate(results):
                val = getattr(r, metric)
                if metric in metrics_negative_high:
                    # 越小越好
                    normalized = 1 - (val - min_v) / range_v
                else:
                    normalized = (val - min_v) / range_v
                
                if r.name not in score_matrix:
                    score_matrix[r.name] = {'weighted': 0.0, 'total_weight': 0.0}
                score_matrix[r.name]['weighted'] += normalized * self.weights[metric]
                score_matrix[r.name]['total_weight'] += self.weights[metric]
        
        for r in results:
            name = r.name
            if name in score_matrix and score_matrix[name]['total_weight'] > 0:
                r.score = round(score_matrix[name]['weighted'] / score_matrix[name]['total_weight'] * 100, 1)
    
    def rolling_window_analysis(
        self,
        df: pd.DataFrame,
        strategy,
        window_size: int = 120,
        step_size: int = 30,
    ) -> Dict[str, List]:
        """
        滚动窗口分析: 评估策略在不同时间段的稳定性
        
        Args:
            df: OHLCV DataFrame
            strategy: 策略实例
            window_size: 窗口大小 (日)
            step_size: 步长 (日)
        
        Returns:
            每段的回测结果
        """
        results = {
            'windows': [],
            'returns': [],
            'sharpe': [],
            'max_drawdown': [],
            'win_rates': [],
            'trade_counts': [],
        }
        
        for start in range(0, len(df) - window_size - 60, step_size):
            end = start + window_size
            window_df = df.iloc[start:end]
            
            if len(window_df) < window_size:
                continue
            
            try:
                result = self.run_backtest(strategy, window_df)
                results['windows'].append(f"{start}-{end}")
                results['returns'].append(result.total_return)
                results['sharpe'].append(result.sharpe_ratio)
                results['max_drawdown'].append(result.max_drawdown)
                results['win_rates'].append(result.win_rate)
                results['trade_counts'].append(result.num_trades)
            except Exception:
                continue
        
        # 稳定性指标
        if results['returns']:
            results['return_std'] = round(np.std(results['returns']), 2)
            results['return_mean'] = round(np.mean(results['returns']), 2)
            results['consistency_score'] = round(
                max(0, 100 - np.std(results['returns']) * 10),
                1
            )
        else:
            results['return_std'] = 0
            results['return_mean'] = 0
            results['consistency_score'] = 0
        
        return results
    
    def parameter_sweep(
        self,
        strategy_class,
        df: pd.DataFrame,
        param_grid: Dict[str, List],
        top_n: int = 10,
    ) -> List[Tuple[Dict, StrategyResult]]:
        """
        参数扫描: 测试不同参数组合
        
        Args:
            strategy_class: 策略类
            df: OHLCV DataFrame
            param_grid: 参数网格 {"param_name": [values]}
            top_n: 返回前N个最佳组合
        
        Returns:
            [(params, result), ...] 按综合评分排序
        """
        from itertools import product
        
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        
        all_results = []
        for combo in product(*param_values):
            params = dict(zip(param_names, combo))
            
            try:
                strategy = strategy_class(**params)
                result = self.run_backtest(strategy, df)
                result.score = 50  # 简化评分
                all_results.append((params, result))
            except Exception:
                continue
        
        # 排序
        all_results.sort(key=lambda x: x[1].sharpe_ratio, reverse=True)
        return all_results[:top_n]
    
    def generate_report(self, results: List[StrategyResult]) -> str:
        """生成策略对比报告"""
        lines = [
            "=" * 70,
            "策略基准测试报告",
            "=" * 70,
            f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"参与策略数: {len(results)}",
            "",
        ]
        
        lines.append("-" * 70)
        lines.append(f"{'排名':<4} {'策略':<30} {'得分':<6} {'年化%':<8} {'夏普':<6} {'回撤%':<8} {'胜率%':<7}")
        lines.append("-" * 70)
        
        for i, r in enumerate(results):
            lines.append(
                f"{i+1:<4} {r.name:<30} {r.score:<6} "
                f"{r.annualized_return:<8} {r.sharpe_ratio:<6} "
                f"{r.max_drawdown:<8} {r.win_rate:<7}"
            )
        
        lines.append("")
        lines.append("=" * 70)
        return "\n".join(lines)
