"""
Walk-Forward Analysis Module
=============================
Walk-Forward 分析模块 — 策略稳健性与过拟合检测

功能:
- 滚动训练/测试交叉验证, 模拟真实交易中的持续优化
- 样本内 vs 样本外表现对比, 检测过拟合
- 过拟合系数计算 (PBO: Probability of Backtest Overfitting)
- 自动生成 Walk-Forward 分析报告

使用方法:
    from core.strategy.walk_forward import WalkForwardAnalyzer
    analyzer = WalkForwardAnalyzer()
    result = analyzer.run_walk_forward(strategy_cls, df, param_grid)
    print(analyzer.generate_report(result))
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional, Type, Any
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np
import pandas as pd


@dataclass
class WFSegmentResult:
    """单个Walk-Forward窗口的回测结果"""
    window_index: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    best_params: Dict[str, Any]
    in_sample_return: float      # 样本内收益率
    out_of_sample_return: float  # 样本外收益率
    in_sample_sharpe: float
    out_of_sample_sharpe: float
    in_sample_trades: int
    out_of_sample_trades: int


@dataclass
class WalkForwardResult:
    """完整Walk-Forward分析结果"""
    segments: List[WFSegmentResult]
    avg_in_sample_return: float
    avg_out_of_sample_return: float
    avg_in_sample_sharpe: float
    avg_out_of_sample_sharpe: float
    overfit_ratio: float           # 过拟合系数 = 1 - OOS/IS
    consistency_ratio: float       # OOS方向一致性 (%的窗口OOS与IS方向相同)
    oos_win_rate: float            # OOS窗口盈利比例
    total_oos_trades: int
    avg_oos_sharpe: float
    oos_sharpe_std: float
    pbo_score: float               # 近似过拟合概率 (0-1)
    overall_robustness: float      # 综合稳健性评分 (0-100)


class WalkForwardAnalyzer:
    """
    Walk-Forward 分析器
    
    将历史数据切分为多个训练/测试交替的滚动窗口,
    在每个窗口内优化参数并在样本外验证,
    从而评估策略的真实泛化能力。
    """
    
    def __init__(
        self,
        minimum_trades: int = 5,
        min_train_length: int = 60,
        min_test_length: int = 20,
    ):
        self.minimum_trades = minimum_trades
        self.min_train_length = min_train_length
        self.min_test_length = min_test_length
    
    def run_walk_forward(
        self,
        strategy_class: Type,
        df: pd.DataFrame,
        param_grid: Dict[str, List],
        train_length: int = 120,
        test_length: int = 30,
        n_splits: int = 5,
    ) -> WalkForwardResult:
        """
        执行 Walk-Forward 分析
        
        Args:
            strategy_class: 策略类 (需有 generate_signals 和 name)
            df: OHLCV 完整数据
            param_grid: 参数网格 {"param_name": [value1, value2, ...]}
            train_length: 训练窗口长度 (交易日)
            test_length: 测试窗口长度 (交易日)
            n_splits: 窗口数量
        
        Returns:
            WalkForwardResult
        """
        from itertools import product
        from core.strategy.strategy_benchmark import StrategyBenchmark
        
        benchmark = StrategyBenchmark()
        segments: List[WFSegmentResult] = []
        
        total_length = train_length + test_length
        max_start = len(df) - test_length - 60  # 预留60天最小回看
        
        if max_start < train_length:
            raise ValueError(f"数据不足: 需要至少 {train_length + test_length + 60} 条, 当前 {len(df)} 条")
        
        for i in range(min(n_splits, max_start // test_length)):
            # 滚动窗口: 每个窗口的训练集向前推进
            window_size = train_length + test_length + (train_length // 2) * i
            start_idx = max(0, window_size - train_length - test_length)
            test_start = min(train_length + (train_length // 2) * i, len(df) - test_length)
            test_end = test_start + test_length
            train_start = max(0, test_start - train_length)
            train_end = test_start
            
            if train_end - train_start < self.min_train_length:
                continue
            if test_end - test_start < self.min_test_length:
                continue
            
            train_df = df.iloc[train_start:train_end].copy()
            test_df = df.iloc[test_start:test_end].copy()
            
            if len(train_df) < 60 or len(test_df) < 20:
                continue
            
            # 样本内参数优化
            best_sharpe = -999
            best_params = {}
            best_train_return = 0
            
            param_names = list(param_grid.keys())
            param_values = list(param_grid.values())
            
            for combo in product(*param_values):
                params = dict(zip(param_names, combo))
                try:
                    strategy = strategy_class(**params)
                    # 简化回测: 用 benchmark 对训练集回测
                    result = benchmark.run_backtest(strategy, train_df)
                    if result.sharpe_ratio > best_sharpe:
                        best_sharpe = result.sharpe_ratio
                        best_params = params
                        best_train_return = result.total_return
                except Exception:
                    continue
            
            if not best_params:
                continue
            
            # 样本外验证
            try:
                strategy_oos = strategy_class(**best_params)
                oos_result = benchmark.run_backtest(strategy_oos, test_df)
                oos_return = oos_result.total_return
                oos_sharpe = oos_result.sharpe_ratio
                oos_trades = oos_result.num_trades
            except Exception:
                oos_return = 0
                oos_sharpe = 0
                oos_trades = 0
            
            segments.append(WFSegmentResult(
                window_index=i,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                best_params=best_params,
                in_sample_return=best_train_return,
                out_of_sample_return=oos_return,
                in_sample_sharpe=best_sharpe,
                out_of_sample_sharpe=oos_sharpe,
                in_sample_trades=0,
                out_of_sample_trades=oos_trades,
            ))
        
        if not segments:
            return WalkForwardResult(
                segments=[],
                avg_in_sample_return=0, avg_out_of_sample_return=0,
                avg_in_sample_sharpe=0, avg_out_of_sample_sharpe=0,
                overfit_ratio=1.0, consistency_ratio=0,
                oos_win_rate=0, total_oos_trades=0,
                avg_oos_sharpe=0, oos_sharpe_std=0,
                pbo_score=1.0, overall_robustness=0,
            )
        
        # 汇总统计
        is_returns = [s.in_sample_return for s in segments]
        oos_returns = [s.out_of_sample_return for s in segments]
        is_sharpes = [s.in_sample_sharpe for s in segments]
        oos_sharpes = [s.out_of_sample_sharpe for s in segments]
        
        avg_is_return = np.mean(is_returns)
        avg_oos_return = np.mean(oos_returns)
        avg_is_sharpe = np.mean(is_sharpes)
        avg_oos_sharpe = np.mean(oos_sharpes)
        
        # 过拟合系数
        if avg_is_return != 0:
            overfit_ratio = round(max(0, 1 - avg_oos_return / avg_is_return), 4)
        else:
            overfit_ratio = 1.0 if avg_oos_return <= 0 else 0.0
        
        # 方向一致性
        same_direction = sum(
            1 for s in segments
            if (s.in_sample_return > 0 and s.out_of_sample_return > 0) or
               (s.in_sample_return < 0 and s.out_of_sample_return < 0) or
               (abs(s.in_sample_return) < 0.5 and abs(s.out_of_sample_return) < 0.5)
        )
        consistency_ratio = round(same_direction / len(segments) * 100, 1)
        
        # OOS 胜率
        profitable_oos = sum(1 for r in oos_returns if r > 0)
        oos_win_rate = round(profitable_oos / len(oos_returns) * 100, 1)
        
        total_oos = sum(s.out_of_sample_trades for s in segments)
        oos_sharpe_std = round(float(np.std(oos_sharpes)), 4)
        
        # PBO 近似: 基于 combinatorial 方法简化版
        n_profitable = sum(1 for s in segments if s.out_of_sample_return > s.in_sample_return * 0.5)
        pbo_score = round(max(0, 1 - n_profitable / len(segments)), 4)
        
        # 综合稳健性评分 (0-100)
        robustness = 0.0
        # OOS/IS Sharpe 比率 (权重30)
        if avg_is_sharpe > 0:
            sharpe_ratio_score = min(100, max(0, (avg_oos_sharpe / avg_is_sharpe) * 100))
        else:
            sharpe_ratio_score = 50
        robustness += sharpe_ratio_score * 0.30
        
        # OOS 胜率 (权重25)
        robustness += min(100, oos_win_rate) * 0.25
        
        # 方向一致性 (权重20)
        robustness += consistency_ratio * 0.20
        
        # OOS Sharpe 稳定性 (权重15) — std越小越好
        sharpe_stability = max(0, 100 - oos_sharpe_std * 200)
        robustness += sharpe_stability * 0.15
        
        # 过fitting 惩罚 (权重10)
        robustness += max(0, 100 - overfit_ratio * 200) * 0.10
        
        return WalkForwardResult(
            segments=segments,
            avg_in_sample_return=round(avg_is_return, 2),
            avg_out_of_sample_return=round(avg_oos_return, 2),
            avg_in_sample_sharpe=round(avg_is_sharpe, 3),
            avg_out_of_sample_sharpe=round(avg_oos_sharpe, 3),
            overfit_ratio=overfit_ratio,
            consistency_ratio=consistency_ratio,
            oos_win_rate=oos_win_rate,
            total_oos_trades=total_oos,
            avg_oos_sharpe=round(avg_oos_sharpe, 3),
            oos_sharpe_std=oos_sharpe_std,
            pbo_score=pbo_score,
            overall_robustness=round(robustness, 1),
        )
    
    def generate_report(self, result: WalkForwardResult) -> str:
        """生成 Walk-Forward 分析报告"""
        lines = [
            "=" * 70,
            "Walk-Forward 分析报告",
            "=" * 70,
            f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"窗口数量: {len(result.segments)}",
            "",
            "--- 综合指标 ---",
            f"样本内平均收益率:   {result.avg_in_sample_return:>8.2f}%",
            f"样本外平均收益率:   {result.avg_out_of_sample_return:>8.2f}%",
            f"样本内平均夏普:     {result.avg_in_sample_sharpe:>8.3f}",
            f"样本外平均夏普:     {result.avg_out_of_sample_sharpe:>8.3f}",
            f"过拟合系数:         {result.overfit_ratio:>8.4f}",
            f"方向一致性:         {result.consistency_ratio:>7.1f}%",
            f"样本外胜率:         {result.oos_win_rate:>7.1f}%",
            f"总样本外交易数:     {result.total_oos_trades:>8d}",
            f"PBO评分:            {result.pbo_score:>8.4f}",
            f"综合稳健性:         {result.overall_robustness:>7.1f}/100",
            "",
        ]
        
        if result.segments:
            lines.append("--- 逐窗口详情 ---")
            lines.append(f"{'窗口':<4} {'IS收益%':<10} {'OOS收益%':<10} {'IS夏普':<8} {'OOS夏普':<8} {'OOS交易':<8}")
            lines.append("-" * 60)
            for seg in result.segments:
                lines.append(
                    f"{seg.window_index:<4} {seg.in_sample_return:<10.2f} "
                    f"{seg.out_of_sample_return:<10.2f} {seg.in_sample_sharpe:<8.3f} "
                    f"{seg.out_of_sample_sharpe:<8.3f} {seg.out_of_sample_trades:<8d}"
                )
        
        lines.append("")
        lines.append("=" * 70)
        
        # 评估结论
        if result.overall_robustness >= 70:
            lines.append("✅ 评估: 策略稳健, 可考虑实盘")
        elif result.overall_robustness >= 50:
            lines.append("⚠️  评估: 策略尚可, 建议进一步优化参数")
        else:
            lines.append("❌ 评估: 策略可能过拟合, 不建议使用")
        
        return "\n".join(lines)
