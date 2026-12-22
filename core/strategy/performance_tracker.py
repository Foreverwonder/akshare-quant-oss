"""
Strategy Performance Tracker
============================
策略绩效追踪器 - 计算、排名、比较各策略的绩效指标

核心功能:
- 计算年化收益率、夏普比率、最大回撤、胜率、盈利因子
- 与沪深300基准对比
- 生成策略排名报告

使用方法:
    from core.strategy.performance_tracker import StrategyPerformanceTracker

    tracker = StrategyPerformanceTracker()
    results = tracker.compute_metrics(equity_curve, benchmark_curve)
    tracker.rank_strategies(all_results)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class StrategyMetrics:
    """单策略绩效指标"""
    strategy_name: str
    total_return: float          # 总收益率 (小数)
    annualized_return: float     # 年化收益率
    sharpe_ratio: float          # 夏普比率 (年化)
    max_drawdown: float         # 最大回撤 (正数, 0~1)
    max_drawdown_duration: int   # 最大回撤持续天数
    win_rate: float             # 胜率 (0~1)
    profit_factor: float        # 盈利因子 (gross profit / gross loss)
    calmar_ratio: float         # 卡玛比率 (年化收益 / 最大回撤)
    daily_return_vol: float      # 日收益波动率
    vs_benchmark: float          # 相对基准收益 (小数)
    benchmark_name: str = "HS300"

    def to_dict(self) -> Dict:
        return {
            "策略名称": self.strategy_name,
            "总收益率": f"{self.total_return:.2%}",
            "年化收益率": f"{self.annualized_return:.2%}",
            "夏普比率": f"{self.sharpe_ratio:.3f}",
            "最大回撤": f"{self.max_drawdown:.2%}",
            "回撤天数": self.max_drawdown_duration,
            "胜率": f"{self.win_rate:.2%}",
            "盈利因子": f"{self.profit_factor:.2f}",
            "卡玛比率": f"{self.calmar_ratio:.3f}",
            "vs基准": f"{self.vs_benchmark:+.2%}",
        }


class StrategyPerformanceTracker:
    """策略绩效追踪器"""

    def __init__(self, risk_free_rate: float = 0.03, trading_days: int = 252):
        self.risk_free_rate = risk_free_rate
        self.trading_days = trading_days
        self.risk_free_daily = risk_free_rate / trading_days

    def compute_metrics(
        self,
        equity_curve: pd.Series,
        benchmark_curve: Optional[pd.Series] = None,
        strategy_name: str = "Strategy"
    ) -> StrategyMetrics:
        if len(equity_curve) < 2:
            raise ValueError(f"资金曲线数据不足: {len(equity_curve)} 条")

        daily_returns = equity_curve.pct_change().dropna()
        if len(daily_returns) == 0:
            daily_returns = pd.Series([0.0], index=[equity_curve.index[-1]])

        total_return = float(equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1.0
        n_years = len(equity_curve) / self.trading_days
        annualized_return = (1 + total_return) ** (1 / n_years) - 1.0 if n_years > 0 else 0.0

        sharpe_ratio = self._compute_sharpe(daily_returns)
        max_dd, dd_duration = self._compute_max_drawdown(equity_curve)
        win_rate = self._compute_win_rate(daily_returns)
        profit_factor = self._compute_profit_factor(daily_returns)
        calmar_ratio = annualized_return / max_dd if max_dd > 0 else 0.0

        vs_benchmark = 0.0
        if benchmark_curve is not None and len(benchmark_curve) > 1:
            bm_total = float(benchmark_curve.iloc[-1] / benchmark_curve.iloc[0]) - 1.0
            vs_benchmark = total_return - bm_total

        return StrategyMetrics(
            strategy_name=strategy_name,
            total_return=round(total_return, 6),
            annualized_return=round(annualized_return, 6),
            sharpe_ratio=sharpe_ratio,
            max_drawdown=round(max_dd, 4),
            max_drawdown_duration=dd_duration,
            win_rate=round(win_rate, 4),
            profit_factor=round(profit_factor, 2),
            calmar_ratio=round(calmar_ratio, 3),
            daily_return_vol=float(daily_returns.std()),
            vs_benchmark=round(vs_benchmark, 6),
        )

    def _compute_sharpe(self, daily_returns: pd.Series) -> float:
        if len(daily_returns) < 2:
            return 0.0
        excess = daily_returns - self.risk_free_daily
        std = float(excess.std(ddof=0))
        if std < 1e-10 or math.isnan(std):
            return 0.0
        sharpe = excess.mean() / std * math.sqrt(self.trading_days)
        return round(sharpe, 3)

    def _compute_max_drawdown(self, equity: pd.Series) -> Tuple[float, int]:
        if len(equity) < 2:
            return 0.0, 0

        running_max = equity.cummax()
        drawdown = (equity - running_max) / running_max
        drawdown = drawdown.fillna(0.0)

        max_dd = abs(float(drawdown.min()))

        is_dd = drawdown < -1e-10
        dd_duration = 0
        max_dd_duration = 0
        for val in is_dd:
            if val:
                dd_duration += 1
                max_dd_duration = max(max_dd_duration, dd_duration)
            else:
                dd_duration = 0

        return round(max_dd, 4), max_dd_duration

    def _compute_win_rate(self, daily_returns: pd.Series) -> float:
        if len(daily_returns) == 0:
            return 0.0
        wins = (daily_returns > 0).sum()
        return round(float(wins / len(daily_returns)), 4)

    def _compute_profit_factor(self, daily_returns: pd.Series) -> float:
        gains = float(daily_returns[daily_returns > 0].sum())
        losses = abs(float(daily_returns[daily_returns < 0].sum()))
        if losses == 0:
            return round(gains, 2) if gains > 0 else 0.0
        return round(gains / losses, 2)

    def rank_strategies(self, results: List[StrategyMetrics]) -> pd.DataFrame:
        if not results:
            return pd.DataFrame(columns=[
                "策略", "年化收益", "夏普比率", "最大回撤", "胜率", "盈利因子", "卡玛比率", "vs基准", "总收益"
            ])
        rows = []
        for r in results:
            rows.append({
                "策略": r.strategy_name,
                "年化收益": r.annualized_return,
                "夏普比率": r.sharpe_ratio,
                "最大回撤": r.max_drawdown,
                "胜率": r.win_rate,
                "盈利因子": r.profit_factor,
                "卡玛比率": r.calmar_ratio,
                "vs基准": r.vs_benchmark,
                "总收益": r.total_return,
            })
        df = pd.DataFrame(rows)
        df = df.sort_values("夏普比率", ascending=False).reset_index(drop=True)
        df.index = df.index + 1
        return df

    def generate_report(self, results: List[StrategyMetrics], title: str = "策略绩效基准报告") -> str:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        df = self.rank_strategies(results)

        lines = [
            f"# {title}",
            f"",
            f"生成时间: {timestamp}",
            "",
            "## 策略排名 (按夏普比率)",
            "",
            "| 排名 | 策略 | 年化收益 | 夏普比率 | 最大回撤 | 胜率 | 盈利因子 | 卡玛比率 | vs基准 |",
            "|------|------|----------|----------|----------|------|----------|----------|--------|",
        ]

        for idx, row in df.iterrows():
            lines.append(
                f"| {idx} | {row['策略']} | "
                f"{row['年化收益']:.2%} | {row['夏普比率']:.3f} | "
                f"{row['最大回撤']:.2%} | {row['胜率']:.2%} | "
                f"{row['盈利因子']:.2f} | {row['卡玛比率']:.3f} | "
                f"{row['vs基准']:+.2%} |"
            )

        if results:
            avg_sharpe = np.mean([r.sharpe_ratio for r in results])
            avg_return = np.mean([r.annualized_return for r in results])
            best = max(results, key=lambda r: r.sharpe_ratio)
            worst = min(results, key=lambda r: r.sharpe_ratio)
            lines.extend([
                "",
                "## 汇总统计",
                "",
                f"- 策略总数: {len(results)}",
                f"- 平均夏普比率: {avg_sharpe:.3f}",
                f"- 平均年化收益: {avg_return:.2%}",
                f"- 最佳策略: **{best.strategy_name}** (Sharpe={best.sharpe_ratio:.3f})",
                f"- 最差策略: **{worst.strategy_name}** (Sharpe={worst.sharpe_ratio:.3f})",
                f"- 跑赢基准策略数: {sum(1 for r in results if r.vs_benchmark > 0)}/{len(results)}",
                "",
                "## 评分标准参考",
                "",
                "| 夏普比率 | 评级 | 说明 |",
                "|----------|------|------|",
                "| > 2.0 | ⭐⭐⭐⭐⭐ | 卓越,顶级量化策略 |",
                "| 1.5~2.0 | ⭐⭐⭐⭐ | 优秀,明显优于大盘 |",
                "| 1.0~1.5 | ⭐⭐⭐ | 良好,稳定跑赢基准 |",
                "| 0.5~1.0 | ⭐⭐ | 一般,勉强跑赢基准 |",
                "| < 0.5 | ⭐ | 较差,需要优化或替换 |",
            ])

        return "\n".join(lines)

    def save_report(self, content: str, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
