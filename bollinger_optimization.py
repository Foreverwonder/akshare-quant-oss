"""
布林带参数优化模块
提供布林带策略的参数网格搜索和最优参数 finding
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

from strategy_framework import (
    BaseStrategy, BollingerBandsStrategy,
    BacktestTrade, BacktestResult
)
from backtests.backtest_engine import BacktestEngine
from data.akshare_data import fetch_historical_data


@dataclass
class BBOptimizationResult:
    """布林带优化结果"""
    period: int
    std_dev: float
    total_return: float
    max_drawdown: float
    sharpe_ratio: float
    win_rate: float
    trade_count: int
    score: float  # 综合评分

    def to_dict(self) -> Dict:
        return {
            'period': self.period,
            'std_dev': self.std_dev,
            'total_return': round(self.total_return, 2),
            'max_drawdown': round(self.max_drawdown, 2),
            'sharpe_ratio': round(self.sharpe_ratio, 2),
            'win_rate': round(self.win_rate, 2),
            'trade_count': self.trade_count,
            'score': round(self.score, 2)
        }


class BollingerBandsOptimizer:
    """
    布林带参数优化器
    使用网格搜索找到最优的 period 和 std_dev 组合
    """

    def __init__(
        self,
        period_range: Tuple[int, int, int] = (10, 30, 5),  # start, end, step
        std_dev_range: Tuple[float, float, float] = (1.5, 3.0, 0.5),  # start, end, step
        benchmark_codes: List[str] = None
    ):
        """
        初始化优化器

        Args:
            period_range: (起始, 结束, 步长) - 周期范围
            std_dev_range: (起始, 结束, 步长) - 标准差范围
            benchmark_codes: 基准股票代码列表
        """
        self.period_range = period_range
        self.std_dev_range = std_dev_range
        self.benchmark_codes = benchmark_codes or ['000001']  # 默认沪深300
        self.results: List[BBOptimizationResult] = []
        self.best_params: Optional[Dict] = None

    def generate_param_grid(self) -> List[Tuple[int, float]]:
        """生成参数网格"""
        periods = range(self.period_range[0], self.period_range[1] + 1, self.period_range[2])
        std_devs = np.arange(self.std_dev_range[0], self.std_dev_range[1] + 0.01, self.std_dev_range[2])
        std_devs = [round(s, 1) for s in std_devs]

        grid = []
        for p in periods:
            for s in std_devs:
                grid.append((p, s))
        return grid

    def evaluate_params(
        self,
        code: str,
        period: int,
        std_dev: float,
        days: int = 250
    ) -> Optional[BBOptimizationResult]:
        """评估一组参数"""
        try:
            df = fetch_historical_data(code, days=days)
            if df is None or len(df) < period + 10:
                return None

            strategy = BollingerBandsStrategy(period=period, std_dev=std_dev)
            engine = BacktestEngine(initial_cash=100000)

            result = engine.run_backtest(strategy, [code])

            if result.trade_count == 0:
                return None

            # 计算综合评分 (收益-风险权衡)
            # 评分 = 0.4*收益得分 + 0.3*夏普 + 0.2*(100-回撤得分) + 0.1*交易次数得分
            return_score = max(0, result.total_return)
            sharpe_score = max(0, result.sharpe_ratio * 10)  # 放大夏普
            dd_score = max(0, 100 - result.max_drawdown)  # 回撤越低越好
            trade_score = min(result.trade_count / 20, 1) * 100  # 交易次数适中最好

            total_score = (
                return_score * 0.4 +
                sharpe_score * 0.3 +
                dd_score * 0.2 +
                trade_score * 0.1
            )

            return BBOptimizationResult(
                period=period,
                std_dev=std_dev,
                total_return=result.total_return,
                max_drawdown=result.max_drawdown,
                sharpe_ratio=result.sharpe_ratio,
                win_rate=result.win_rate,
                trade_count=result.trade_count,
                score=total_score
            )
        except Exception:
            return None

    def optimize(
        self,
        codes: List[str] = None,
        days: int = 250,
        parallel: bool = True
    ) -> Dict:
        """
        运行优化

        Args:
            codes: 股票代码列表
            days: 历史数据天数
            parallel: 是否并行计算

        Returns:
            优化结果字典
        """
        codes = codes or self.benchmark_codes
        param_grid = self.generate_param_grid()

        print(f"[BB Optimizer] 开始优化 {len(param_grid)} 组参数...")
        print(f"[BB Optimizer] 周期范围: {self.period_range[0]}-{self.period_range[1]}, 标准差范围: {self.std_dev_range[0]}-{self.std_dev_range[1]}")

        all_results: List[BBOptimizationResult] = []

        if parallel:
            # 并行评估
            with ThreadPoolExecutor(max_workers=min(8, len(param_grid))) as executor:
                futures = []
                for code in codes:
                    for period, std_dev in param_grid:
                        future = executor.submit(
                            self.evaluate_params, code, period, std_dev, days
                        )
                        futures.append((future, code, period, std_dev))

                for future, code, period, std_dev in futures:
                    result = future.result()
                    if result:
                        all_results.append(result)
        else:
            # 串行评估
            for code in codes:
                for period, std_dev in param_grid:
                    result = self.evaluate_params(code, period, std_dev, days)
                    if result:
                        all_results.append(result)

        # 聚合多只股票的结果
        if not all_results:
            return {'status': 'error', 'message': '没有有效的回测结果'}

        # 按参数分组计算平均得分
        param_scores: Dict[Tuple, List[BBOptimizationResult]] = {}
        for r in all_results:
            key = (r.period, r.std_dev)
            if key not in param_scores:
                param_scores[key] = []
            param_scores[key].append(r)

        aggregated = []
        for (period, std_dev), results in param_scores.items():
            avg_return = np.mean([r.total_return for r in results])
            avg_dd = np.mean([r.max_drawdown for r in results])
            avg_sharpe = np.mean([r.sharpe_ratio for r in results])
            avg_win_rate = np.mean([r.win_rate for r in results])
            avg_trade = np.mean([r.trade_count for r in results])
            avg_score = np.mean([r.score for r in results])

            aggregated.append(BBOptimizationResult(
                period=period,
                std_dev=std_dev,
                total_return=avg_return,
                max_drawdown=avg_dd,
                sharpe_ratio=avg_sharpe,
                win_rate=avg_win_rate,
                trade_count=int(avg_trade),
                score=avg_score
            ))

        # 按综合评分排序
        aggregated.sort(key=lambda x: x.score, reverse=True)

        self.results = aggregated
        self.best_params = {
            'period': aggregated[0].period,
            'std_dev': aggregated[0].std_dev
        }

        return {
            'status': 'success',
            'best_params': self.best_params,
            'best_result': aggregated[0].to_dict(),
            'all_results': [r.to_dict() for r in aggregated[:20]],  # 前20名
            'total_combinations': len(param_grid) * len(codes),
            'valid_results': len(all_results)
        }

    def get_recommendation(self) -> Dict:
        """获取最优参数推荐"""
        if not self.best_params:
            return {'status': 'not_optimized'}

        return {
            'period': self.best_params['period'],
            'std_dev': self.best_params['std_dev'],
            'description': (
                f"布林带周期={self.best_params['period']}, "
                f"标准差={self.best_params['std_dev']}, "
                f"适用于趋势明显的股票"
            ),
            'usage': (
                f"strategy = BollingerBandsStrategy("
                f"period={self.best_params['period']}, "
                f"std_dev={self.best_params['std_dev']})"
            )
        }


def demo():
    """演示函数"""
    print("=" * 60)
    print("Bollinger Bands Parameter Optimization Demo")
    print("=" * 60)

    optimizer = BollingerBandsOptimizer(
        period_range=(10, 30, 5),  # 快速测试
        std_dev_range=(1.5, 3.0, 0.5)
    )

    result = optimizer.optimize(codes=['600519', '000858'], days=120)

    if result['status'] == 'success':
        print(f"\n[Best Parameters]")
        print(f"  Period: {result['best_params']['period']}")
        print(f"  Std Dev: {result['best_params']['std_dev']}")
        print(f"  Score: {result['best_result']['score']}")

        print(f"\n[Top 5 Results]")
        for i, r in enumerate(result['all_results'][:5], 1):
            print(f"  {i}. Period={r['period']}, σ={r['std_dev']}: "
                  f"Return={r['total_return']:.1f}%, "
                  f"Sharpe={r['sharpe_ratio']:.2f}, "
                  f"Score={r['score']:.1f}")


if __name__ == '__main__':
    demo()