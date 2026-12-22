"""
Walk-Forward 参数优化框架
支持滚动窗口优化、过拟合检测、多指标评分
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from itertools import product


@dataclass
class OptimizationResult:
    """单次参数优化结果"""
    params: Dict
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    total_return: float
    is_overfit: bool = False
    is_period: str = "unknown"

    @property
    def fitness_score(self) -> float:
        """综合评分: Sharpe主导, 惩罚大回撤和低胜率"""
        score = self.sharpe_ratio
        score -= abs(self.max_drawdown) * 0.5
        score += (self.win_rate - 0.5) * 0.3
        score += (self.profit_factor - 1.0) * 0.2
        return score


class WalkForwardOptimizer:
    """
    Walk-Forward 优化器
    将数据切分为多个 in-sample/out-of-sample 窗口,
    在IS上优化参数, 在OOS上验证泛化能力。
    """

    def __init__(
        self,
        is_window: int = 60,
        oos_window: int = 20,
        min_sharpe: float = 0.5,
        max_overfit_decay: float = 0.30,
    ):
        self.is_window = is_window
        self.oos_window = oos_window
        self.min_sharpe = min_sharpe
        self.max_overfit_decay = max_overfit_decay

    def generate_parameter_grid(self, param_ranges: Dict[str, list]) -> List[Dict]:
        """生成参数网格: 笛卡尔积"""
        keys = list(param_ranges.keys())
        values = list(param_ranges.values())
        grids = []
        for combo in product(*values):
            grids.append(dict(zip(keys, combo)))
        return grids

    def run_backtest(
        self,
        data: pd.DataFrame,
        params: Dict,
        strategy_fn: Callable,
    ) -> OptimizationResult:
        """
        对给定参数在数据上跑回测, 返回优化结果。
        strategy_fn(data, params) -> pd.Series of daily returns
        """
        signals = strategy_fn(data, params)
        if signals.empty or signals.std() == 0:
            return OptimizationResult(
                params=params.copy(), sharpe_ratio=0, max_drawdown=0,
                win_rate=0.5, profit_factor=1.0, total_return=0,
            )

        total_return = float(signals.sum())
        annual_factor = np.sqrt(252)
        sharpe = float(signals.mean() / signals.std() * annual_factor) if signals.std() > 0 else 0

        cumulative = (1 + signals).cumprod()
        rolling_max = cumulative.cummax()
        drawdowns = (cumulative - rolling_max) / rolling_max
        max_dd = float(drawdowns.min())

        wins = (signals > 0).sum()
        total_trades = max((signals != 0).sum(), 1)
        win_rate = float(wins / total_trades)

        gross_profit = float(signals[signals > 0].sum())
        gross_loss = abs(float(signals[signals < 0].sum()))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 99.0

        return OptimizationResult(
            params=params.copy(),
            sharpe_ratio=round(sharpe, 4),
            max_drawdown=round(abs(max_dd), 4),
            win_rate=round(win_rate, 4),
            profit_factor=round(profit_factor, 4),
            total_return=round(total_return, 4),
        )

    def optimize(
        self,
        data: pd.DataFrame,
        param_grid: List[Dict],
        strategy_fn: Callable,
    ) -> Optional[OptimizationResult]:
        """在整段数据上对所有参数组合进行优化, 返回最优结果."""
        best = None
        for params in param_grid:
            result = self.run_backtest(data, params, strategy_fn)
            if best is None or result.fitness_score > best.fitness_score:
                best = result
        return best

    def walk_forward(
        self,
        data: pd.DataFrame,
        param_grid: List[Dict],
        strategy_fn: Callable,
    ) -> Dict[str, List]:
        """
        Walk-Forward 优化: 滚动 IS/OOS 窗口。
        返回 {"in_sample": [...], "out_of_sample": [...]}
        """
        is_results_list = []
        oos_results_list = []

        total_len = len(data)
        start = 0
        while start + self.is_window + self.oos_window <= total_len:
            is_data = data.iloc[start:start + self.is_window]
            oos_data = data.iloc[start + self.is_window:start + self.is_window + self.oos_window]

            best_is = self.optimize(is_data, param_grid, strategy_fn)
            if best_is is not None:
                best_is.is_period = "in-sample"
                oos_result = self.run_backtest(oos_data, best_is.params, strategy_fn)
                oos_result.params = best_is.params.copy()
                oos_result.is_period = "out-of-sample"

                if best_is.fitness_score > 0:
                    decay = (best_is.fitness_score - oos_result.fitness_score) / best_is.fitness_score
                    if decay > self.max_overfit_decay:
                        oos_result.is_overfit = True
                is_results_list.append(best_is)
                oos_results_list.append(oos_result)

            start += self.oos_window

        return {"in_sample": is_results_list, "out_of_sample": oos_results_list}

    def detect_overfitting(
        self, wf_results: Dict[str, List]
    ) -> Dict:
        """
        检测过拟合: 统计OOS中 is_overfit=True 的比例,
        以及 IS/OOS 平均 performance 差异。
        """
        is_results = wf_results.get("in_sample", [])
        oos_results = wf_results.get("out_of_sample", [])

        if not oos_results or not is_results:
            return {"overfit_ratio": 0, "is_mean_sharpe": 0, "oos_mean_sharpe": 0, "status": "insufficient_data"}

        overfit_count = sum(1 for r in oos_results if r.is_overfit)
        overfit_ratio = overfit_count / len(oos_results)

        is_sharpes = [r.sharpe_ratio for r in is_results if r is not None]
        oos_sharpes = [r.sharpe_ratio for r in oos_results if r is not None]

        is_mean = np.mean(is_sharpes) if is_sharpes else 0
        oos_mean = np.mean(oos_sharpes) if oos_sharpes else 0

        decay = (is_mean - oos_mean) / is_mean if is_mean > 0 else 0
        status = "safe" if overfit_ratio < 0.3 else ("warning" if overfit_ratio < 0.6 else "overfit")

        return {
            "overfit_ratio": round(overfit_ratio, 4),
            "is_mean_sharpe": round(float(is_mean), 4),
            "oos_mean_sharpe": round(float(oos_mean), 4),
            "decay": round(float(decay), 4),
            "status": status,
        }
