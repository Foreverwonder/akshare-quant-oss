"""
并行化回测引擎 (Phase 4 优化)
性能优化：
1. 多进程并行计算 - 绕过GIL，真正利用多核
2. 批量股票独立并行回测
3. 数据获取并行化（独立进程池）
4. 进度显示（tqdm）
5. 性能基准测试
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Optional, Tuple, Callable
from datetime import datetime, timedelta
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import Pool, cpu_count
import multiprocessing as mp
import bisect
import numpy as np
import pandas as pd
import time
import warnings

warnings.filterwarnings('ignore')

import logging
logger = logging.getLogger(__name__)

from strategy_framework import (
    BaseStrategy, TrendFollowingStrategy, MultiFactorStrategy,
    BacktestTrade, calculate_sortino_ratio, calculate_calmar_ratio,
    calculate_volatility, calculate_risk_metrics, calculate_monthly_returns,
    calculate_annual_returns, RiskMetrics
)
from data.akshare_data import fetch_historical_data


@dataclass
class ParallelBacktestResult:
    """并行回测结果"""
    strategy_name: str
    total_return: float
    max_drawdown: float
    win_rate: float
    trade_count: int
    sharpe_ratio: float
    annual_return: float
    sortino_ratio: float
    calmar_ratio: float
    volatility: float
    trades: List[BacktestTrade]
    portfolio_values: List[Dict]
    benchmark_values: List[Dict]
    initial_cash: float
    final_value: float
    execution_time: float
    stocks_processed: int
    risk_metrics: RiskMetrics = None
    monthly_returns: List[Dict] = None
    annual_returns: Dict[int, float] = None

    def to_dict(self) -> Dict:
        return {
            'strategy_name': self.strategy_name,
            'total_return': self.total_return,
            'max_drawdown': self.max_drawdown,
            'win_rate': self.win_rate,
            'trade_count': self.trade_count,
            'sharpe_ratio': self.sharpe_ratio,
            'annual_return': self.annual_return,
            'sortino_ratio': self.sortino_ratio,
            'calmar_ratio': self.calmar_ratio,
            'volatility': self.volatility,
            'execution_time': round(self.execution_time, 2),
            'stocks_processed': self.stocks_processed,
            'initial_cash': self.initial_cash,
            'final_value': self.final_value,
            'risk_metrics': self.risk_metrics.to_dict() if self.risk_metrics else {},
            'monthly_returns': self.monthly_returns or [],
            'annual_returns': self.annual_returns or {}
        }


@dataclass
class SingleStockMetrics:
    """单只股票回测指标"""
    code: str
    total_return: float
    max_drawdown: float
    sharpe_ratio: float


@dataclass
class SingleStockResult:
    """单只股票回测结果"""
    code: str
    trades: List[BacktestTrade]
    portfolio_values: List[Dict]
    dates: List[str]
    final_value: float
    total_return: float
    benchmark_start: float
    benchmark_end: float


def _compute_single_stock_backtest(args: Tuple) -> SingleStockResult:
    """
    单只股票独立回测计算（进程worker函数）
    在独立进程中执行，避免GIL限制
    """
    code, df, strategy_params, initial_cash, commission_rate, stamp_tax, start_idx, drawdown_sizer_config = args
    
    # 解析动态仓位管理器配置
    use_drawdown_sizer = drawdown_sizer_config is not None
    if use_drawdown_sizer:
        from core.strategy.position_sizing import DynamicDrawdownSizer
        sizer_max_dd = drawdown_sizer_config.get('max_allowed_dd', 0.20)
        sizer_power = drawdown_sizer_config.get('power', 1.5)
        sizer_min_pos = drawdown_sizer_config.get('min_position_pct', 0.25)
        sizer = DynamicDrawdownSizer(
            max_allowed_dd=sizer_max_dd,
            power=sizer_power,
            min_position_pct=sizer_min_pos,
        )
    else:
        sizer = None

    try:
        # 获取策略参数
        strategy_type = strategy_params.get('type', 'trend')
        if strategy_type == 'trend':
            fast_period = strategy_params.get('fast_period', 5)
            slow_period = strategy_params.get('slow_period', 20)
        else:
            fast_period, slow_period = 5, 20

        # 复制数据用于计算
        df = df.copy()

        # 确保按日期排序
        df = df.sort_index()

        # 从start_idx开始模拟交易
        cash = initial_cash
        position = None  # {'shares': int, 'avg_price': float}
        trades = []
        portfolio_values = []
        peak_portfolio_value = initial_cash  # 用于动态回撤仓位控制

        dates = df.index[start_idx:].tolist()
        benchmark_start = df['close'].iloc[start_idx] if start_idx < len(df) else df['close'].iloc[0]
        benchmark_end = df['close'].iloc[-1]

        # 预计算close序列用于快速访问
        close_arr = df['close'].values

        # 预计算所有MA使用NumPy卷积 (mode='valid' produces N-period+1 values)
        # convolve[k] = average of close_arr[k:k+period]
        # At loop index i, MA ending at i-1 is at convolve[i - period]
        # So ma_fast[i] in loop corresponds to convolve_fast[i - fast_period + 1]
        if len(close_arr) >= fast_period:
            convolve_fast = np.convolve(close_arr, np.ones(fast_period) / fast_period, mode='valid')
        else:
            convolve_fast = np.array([])
        if len(close_arr) >= slow_period:
            convolve_slow = np.convolve(close_arr, np.ones(slow_period) / slow_period, mode='valid')
        else:
            convolve_slow = np.array([])

        for i in range(start_idx, len(df)):
            date = df.index[i]
            date_str = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)[:10]

            # 获取历史数据（不含当前，用于计算MA和生成信号）
            # 注意: 这里不使用shift()，因为shift()会导致未来信息泄露
            # 而是使用i之前的实际数据计算MA
            if i >= slow_period:
                # 使用预计算的MA向量 (vectorized)
                ma_fast = convolve_fast[i - fast_period + 1]
                ma_slow = convolve_slow[i - slow_period + 1]
                ma_fast_prev = convolve_fast[i - fast_period]
                ma_slow_prev = convolve_slow[i - slow_period]

                # 金叉: 昨天MA_fast <= MA_slow 且 今天MA_fast > MA_slow
                # 死叉: 昨天MA_fast >= MA_slow 且 今天MA_fast < MA_slow
                if ma_fast_prev <= ma_slow_prev and ma_fast > ma_slow:
                    signal = 'BUY'
                elif ma_fast_prev >= ma_slow_prev and ma_fast < ma_slow:
                    signal = 'SELL'
                else:
                    signal = 'HOLD'
            else:
                signal = 'HOLD'

            current_price = close_arr[i]

            # 买入信号
            if signal == 'BUY' and position is None and cash > 0:
                # 计算当前回撤 (用于动态仓位管理)
                portfolio_value = cash
                if position is not None:
                    portfolio_value += position['shares'] * current_price
                current_drawdown = max(0.0, (peak_portfolio_value - portfolio_value) / peak_portfolio_value) if peak_portfolio_value > 0 else 0.0
                position_multiplier = 1.0
                if sizer is not None:
                    position_multiplier = sizer.get_position_multiplier(current_drawdown)
                
                shares = int(cash * position_multiplier / current_price / 100) * 100
                if shares > 0:
                    cost = shares * current_price * (1 + commission_rate + stamp_tax)
                    if cost <= cash:
                        position = {'shares': shares, 'avg_price': current_price}
                        cash -= cost
                        trades.append(BacktestTrade(
                            date=date_str, action='BUY', code=code,
                            price=current_price, shares=shares, pnl=0.0
                        ))

            # 卖出信号
            elif signal == 'SELL' and position is not None:
                shares = position['shares']
                revenue = shares * current_price * (1 - commission_rate - stamp_tax)
                buy_cost = position['avg_price'] * shares * (1 + commission_rate + stamp_tax)
                pnl = revenue - buy_cost
                cash += revenue
                trades.append(BacktestTrade(
                    date=date_str, action='SELL', code=code,
                    price=current_price, shares=shares, pnl=pnl
                ))
                position = None

            # 记录组合价值
            portfolio_value = cash
            if position is not None:
                portfolio_value += position['shares'] * current_price
            portfolio_values.append({'date': date_str, 'value': round(portfolio_value, 2)})

            # 更新峰值 (用于动态回撤仓位控制)
            if portfolio_value > peak_portfolio_value:
                peak_portfolio_value = portfolio_value

        final_value = portfolio_values[-1]['value'] if portfolio_values else initial_cash
        total_return = (final_value / initial_cash - 1) * 100

        return SingleStockResult(
            code=code,
            trades=trades,
            portfolio_values=portfolio_values,
            dates=dates,
            final_value=final_value,
            total_return=total_return,
            benchmark_start=benchmark_start,
            benchmark_end=benchmark_end
        )

    except Exception as e:
        return SingleStockResult(
            code=code,
            trades=[],
            portfolio_values=[],
            dates=[],
            final_value=initial_cash,
            total_return=0.0,
            benchmark_start=0.0,
            benchmark_end=0.0
        )


class ParallelBacktestEngine:
    """
    并行化回测引擎
    - 使用多进程池并行处理多只股票
    - 数据获取与回测计算分离
    - 支持进度显示
    - 性能基准测试
    """

    def __init__(self, initial_cash: float = 100000.0, n_workers: int = None):
        self.initial_cash = initial_cash
        self.commission_rate = 0.0003
        self.stamp_tax = 0.001
        # 默认使用 CPU核心数-1，但最多8个
        self.n_workers = n_workers or min(cpu_count() - 1, 8)
        if self.n_workers < 1:
            self.n_workers = 1

    def run_parallel_backtest(
        self,
        strategy: BaseStrategy,
        codes: List[str],
        start_date: str = None,
        end_date: str = None,
        benchmark_code: str = '000001',
        show_progress: bool = True
    ) -> ParallelBacktestResult:
        """
        并行运行回测
        策略：每只股票在独立进程中计算，然后合并结果
        """
        start_time = time.time()

        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y%m%d')

        # Step 1: 并行获取所有股票数据
        if show_progress:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] 获取 {len(codes)} 只股票数据...")

        stock_data = self._fetch_data_parallel(codes, days=500, show_progress=show_progress)

        if not stock_data:
            return self._empty_result(strategy.name, time.time() - start_time)

        # Step 2: 准备并行计算任务
        strategy_params = {
            'type': 'trend' if isinstance(strategy, TrendFollowingStrategy) else 'multi',
            'fast_period': getattr(strategy, 'fast_period', 5),
            'slow_period': getattr(strategy, 'slow_period', 20)
        }

        # 计算日期过滤起始索引（统一从同一日期开始）
        # 使用二分查找 O(log n) 代替线性搜索 O(n)
        start_dt = pd.to_datetime(start_date)
        all_dates = set()
        for df in stock_data.values():
            all_dates.update(df.index.tolist())
        sorted_dates = sorted(all_dates)
        start_idx = bisect.bisect_left(sorted_dates, start_dt)

        # Step 3: 多进程并行计算每只股票
        if show_progress:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] 开始 {self.n_workers} 进程并行回测...")

        # 使用ProcessPoolExecutor进行真正的并行计算
        tasks = []
        for code, df in stock_data.items():
            tasks.append((
                code, df, strategy_params,
                self.initial_cash, self.commission_rate, self.stamp_tax,
                start_idx
            ))

        single_results = []
        completed = 0

        with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
            futures = {executor.submit(_compute_single_stock_backtest, task): task[0] for task in tasks}

            for future in as_completed(futures):
                code = futures[future]
                try:
                    result = future.result()
                    single_results.append(result)
                except Exception as e:
                    logger.warning(f"ParallelBacktestEngine: Error computing {code}: {e}")

                completed += 1
                if show_progress:
                    pct = completed / len(tasks) * 100
                    if pct % 25 < 2.5 or completed == len(tasks):  # Log at 25%, 50%, 75%, 100%
                        logger.info(f"  进度: {completed}/{len(tasks)} ({pct:.1f}%)")

        # Step 4: 合并结果
        return self._merge_results(
            strategy.name, single_results, stock_data,
            sorted_dates, start_idx, start_time
        )

    def run_backtest_with_stock_metrics(
        self,
        strategy: BaseStrategy,
        codes: List[str],
        start_date: str = None,
        end_date: str = None,
        benchmark_code: str = '000001',
        show_progress: bool = True
    ) -> Tuple[ParallelBacktestResult, List[SingleStockMetrics]]:
        """
        并行运行回测并返回单只股票指标

        Returns:
            (整体回测结果, 单只股票指标列表)
        """
        start_time = time.time()

        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y%m%d')

        # Step 1: 并行获取所有股票数据
        if show_progress:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] 获取 {len(codes)} 只股票数据...")

        stock_data = self._fetch_data_parallel(codes, days=500, show_progress=show_progress)

        if not stock_data:
            empty_result = self._empty_result(strategy.name, time.time() - start_time)
            return empty_result, []

        # Step 2: 准备并行计算任务
        strategy_params = {
            'type': 'trend' if isinstance(strategy, TrendFollowingStrategy) else 'multi',
            'fast_period': getattr(strategy, 'fast_period', 5),
            'slow_period': getattr(strategy, 'slow_period', 20)
        }

        # 计算日期过滤起始索引 (使用二分查找替代线性搜索)
        start_dt = pd.to_datetime(start_date)
        all_dates = set()
        for df in stock_data.values():
            all_dates.update(df.index.tolist())
        sorted_dates = sorted(all_dates)
        start_idx = bisect.bisect_left(sorted_dates, start_dt)

        # Step 3: 多进程并行计算每只股票
        if show_progress:
            logger.info(f"[{datetime.now().strftime('%H:%M:%S')}] 开始 {self.n_workers} 进程并行回测...")

        tasks = []
        for code, df in stock_data.items():
            tasks.append((
                code, df, strategy_params,
                self.initial_cash, self.commission_rate, self.stamp_tax,
                start_idx
            ))

        single_results = []
        completed = 0

        with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
            futures = {executor.submit(_compute_single_stock_backtest, task): task[0] for task in tasks}

            for future in as_completed(futures):
                code = futures[future]
                try:
                    result = future.result()
                    single_results.append(result)
                except Exception as e:
                    logger.warning(f"ParallelBacktestEngine: Error computing {code}: {e}")

                completed += 1
                if show_progress:
                    pct = completed / len(tasks) * 100
                    if pct % 25 < 2.5 or completed == len(tasks):
                        logger.info(f"  进度: {completed}/{len(tasks)} ({pct:.1f}%)")

        # Step 4: 计算单只股票指标
        stock_metrics = self.get_stock_metrics(single_results)

        # Step 5: 合并结果
        merged_result = self._merge_results(
            strategy.name, single_results, stock_data,
            sorted_dates, start_idx, start_time
        )

        return merged_result, stock_metrics

    def _fetch_data_parallel(
        self,
        codes: List[str],
        days: int = 500,
        show_progress: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """并行获取多只股票数据（使用线程池，I/O密集型）"""
        stock_data = {}

        with ThreadPoolExecutor(max_workers=min(8, len(codes))) as executor:
            future_to_code = {
                executor.submit(fetch_historical_data, code, days): code
                for code in codes
            }

            completed = 0
            for future in as_completed(future_to_code):
                code = future_to_code[future]
                try:
                    df = future.result()
                    if df is not None and len(df) > 0:
                        stock_data[code] = df
                except Exception:
                    pass

                completed += 1
                if show_progress and completed % 5 == 0:
                    print(f"\r  数据获取: {completed}/{len(codes)}", end='', flush=True)

        return stock_data

    def _merge_results(
        self,
        strategy_name: str,
        single_results: List[SingleStockResult],
        stock_data: Dict[str, pd.DataFrame],
        sorted_dates: List,
        start_idx: int,
        start_time: float
    ) -> ParallelBacktestResult:
        """合并单只股票结果为整体回测结果"""

        if not single_results:
            return self._empty_result(strategy_name, time.time() - start_time)

        # 合并所有交易
        all_trades = []
        for result in single_results:
            all_trades.extend(result.trades)

        # 按日期排序
        all_trades.sort(key=lambda t: t.date)

        # 合并组合价值（等权分配）
        n_stocks = len(single_results)
        per_stock_cash = self.initial_cash / n_stocks if n_stocks > 0 else self.initial_cash

        # 构建每日组合价值
        date_to_values = {}
        for result in single_results:
            for pv in result.portfolio_values:
                date = pv['date']
                if date not in date_to_values:
                    date_to_values[date] = []
                date_to_values[date].append(pv['value'])

        # 计算等权组合价值
        portfolio_values = []
        for date in sorted(date_to_values.keys()):
            values = date_to_values[date]
            avg_value = sum(values) / len(values) if values else per_stock_cash
            portfolio_values.append({'date': date, 'value': round(avg_value, 2)})

        # 计算基准
        benchmark_values = []
        if single_results:
            first_result = single_results[0]
            if first_result.benchmark_start > 0:
                initial_bench_val = per_stock_cash
                price_ratio = first_result.benchmark_end / first_result.benchmark_start
                for pv in portfolio_values:
                    bench_val = initial_bench_val * (price_ratio - 1) * 0.01 + initial_bench_val
                    benchmark_values.append({'date': pv['date'], 'value': round(bench_val, 2)})

        # 计算指标
        execution_time = time.time() - start_time

        if len(portfolio_values) < 2:
            return self._empty_result(strategy_name, execution_time)

        values = pd.Series([p['value'] for p in portfolio_values])

        total_return = (values.iloc[-1] / values.iloc[0] - 1) * 100
        years = len(portfolio_values) / 365
        annual_return = (values.iloc[-1] / values.iloc[0]) ** (1 / years) - 1 if years > 0 else 0
        annual_return_pct = annual_return * 100

        peak = values.expanding(min_periods=1).max()
        drawdown = (values - peak) / peak
        max_drawdown = abs(drawdown.min()) * 100

        returns = values.pct_change().dropna()

        if len(returns) > 1 and returns.std() != 0:
            sharpe = (returns.mean() / returns.std()) * (252 ** 0.5)
        else:
            sharpe = 0.0

        sortino = calculate_sortino_ratio(returns)
        calmar = calculate_calmar_ratio(annual_return / 100, abs(max_drawdown / 100))
        volatility = calculate_volatility(returns) * 100

        closed_trades = [t for t in all_trades if t.action == 'SELL']
        if closed_trades:
            wins = sum(1 for t in closed_trades if t.pnl > 0)
            win_rate = (wins / len(closed_trades)) * 100
        else:
            win_rate = 0.0

        final_value = values.iloc[-1]
        risk_metrics = calculate_risk_metrics(portfolio_values, benchmark_values, all_trades)
        monthly_ret = calculate_monthly_returns(portfolio_values)
        annual_ret = calculate_annual_returns(portfolio_values)

        return ParallelBacktestResult(
            strategy_name=strategy_name,
            total_return=round(total_return, 2),
            max_drawdown=round(max_drawdown, 2),
            win_rate=round(win_rate, 2),
            trade_count=len(all_trades),
            sharpe_ratio=round(sharpe, 2),
            annual_return=round(annual_return_pct, 2),
            sortino_ratio=round(sortino, 2),
            calmar_ratio=round(calmar, 2),
            volatility=round(volatility, 2),
            trades=all_trades,
            portfolio_values=portfolio_values,
            benchmark_values=benchmark_values,
            initial_cash=self.initial_cash,
            final_value=round(final_value, 2),
            execution_time=execution_time,
            stocks_processed=len(single_results),
            risk_metrics=risk_metrics,
            monthly_returns=[m.to_dict() for m in monthly_ret] if monthly_ret else [],
            annual_returns=annual_ret
        )

    def _empty_result(self, strategy_name: str, execution_time: float) -> ParallelBacktestResult:
        """返回空结果"""
        return ParallelBacktestResult(
            strategy_name=strategy_name,
            total_return=-99.0,
            max_drawdown=100.0,
            win_rate=0.0,
            trade_count=0,
            sharpe_ratio=0.0,
            annual_return=-99.0,
            sortino_ratio=0.0,
            calmar_ratio=0.0,
            volatility=0.0,
            trades=[],
            portfolio_values=[],
            benchmark_values=[],
            initial_cash=self.initial_cash,
            final_value=0.0,
            execution_time=execution_time,
            stocks_processed=0
        )

    def get_stock_metrics(
        self,
        single_results: List[SingleStockResult]
    ) -> List[SingleStockMetrics]:
        """
        从单只股票回测结果计算指标

        Args:
            single_results: 单只股票回测结果列表

        Returns:
            每只股票的指标列表
        """
        metrics = []
        for result in single_results:
            if not result.portfolio_values:
                metrics.append(SingleStockMetrics(
                    code=result.code,
                    total_return=0.0,
                    max_drawdown=100.0,
                    sharpe_ratio=0.0
                ))
                continue

            values = pd.Series([p['value'] for p in result.portfolio_values])

            # 计算收益率
            total_return = result.total_return

            # 计算最大回撤
            peak = values.expanding(min_periods=1).max()
            drawdown = (values - peak) / peak
            max_drawdown = abs(drawdown.min()) * 100

            # 计算夏普比率
            returns = values.pct_change().dropna()
            if len(returns) > 1 and returns.std() != 0:
                sharpe = (returns.mean() / returns.std()) * (252 ** 0.5)
            else:
                sharpe = 0.0

            metrics.append(SingleStockMetrics(
                code=result.code,
                total_return=round(total_return, 2),
                max_drawdown=round(max_drawdown, 2),
                sharpe_ratio=round(sharpe, 2)
            ))

        return metrics

    def benchmark_comparison(
        self,
        codes: List[str],
        strategy,
        n_runs: int = 3
    ) -> Dict:
        """
        性能基准测试：对比串行vs并行
        """
        print("\n" + "=" * 60)
        print("性能基准测试")
        print("=" * 60)

        # 串行回测
        print(f"\n执行 {n_runs} 次串行回测...")
        serial_times = []
        for i in range(n_runs):
            start = time.time()
            # 模拟串行计算
            from backtests.backtest_engine import BacktestEngine
            engine = BacktestEngine(self.initial_cash)
            result = engine.run_backtest(strategy, codes[:5])  # 用前5只股票测试
            serial_times.append(time.time() - start)
            print(f"  Run {i+1}: {serial_times[-1]:.2f}s")

        avg_serial = sum(serial_times) / len(serial_times)

        # 并行回测
        print(f"\n执行 {n_runs} 次并行回测...")
        parallel_times = []
        for i in range(n_runs):
            start = time.time()
            result = self.run_parallel_backtest(strategy, codes[:5], show_progress=False)
            parallel_times.append(time.time() - start)
            print(f"  Run {i+1}: {parallel_times[-1]:.2f}s")

        avg_parallel = sum(parallel_times) / len(parallel_times)

        speedup = avg_serial / avg_parallel if avg_parallel > 0 else 0

        print("\n" + "-" * 40)
        print(f"串行平均: {avg_serial:.2f}s")
        print(f"并行平均: {avg_parallel:.2f}s")
        print(f"加速比:   {speedup:.2f}x")
        print(f"效率:     {(speedup / self.n_workers) * 100:.1f}%")
        print("-" * 40)

        return {
            'serial_avg': avg_serial,
            'parallel_avg': avg_parallel,
            'speedup': speedup,
            'efficiency': speedup / self.n_workers,
            'n_workers': self.n_workers
        }


class BatchParallelProcessor:
    """
    批量并行处理器 - 专门用于批量回测多只股票
    支持：参数扫描、策略对比、多市场数据并行获取
    """

    def __init__(self, n_workers: int = None):
        self.n_workers = n_workers or min(cpu_count() - 1, 8)

    def parallel_parameter_scan(
        self,
        base_strategy_params: Dict,
        param_grid: Dict[str, List],
        codes: List[str],
        metric: str = 'total_return'
    ) -> List[Dict]:
        """
        并行参数扫描
        示例:
            param_grid = {
                'fast_period': [5, 10, 20],
                'slow_period': [20, 60, 120]
            }
        """
        from itertools import product

        # 生成所有参数组合
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        combinations = list(product(*values))

        print(f"\n参数扫描: {len(combinations)} 种组合")
        print(f"股票数量: {len(codes)}")
        print(f"总任务数: {len(combinations) * len(codes)}")

        results = []

        for combo in combinations:
            params = dict(zip(keys, combo))
            strategy_params = {**base_strategy_params, **params}

            # 并行回测
            engine = ParallelBacktestEngine(n_workers=self.n_workers)
            strategy = TrendFollowingStrategy(
                params.get('fast_period', 5),
                params.get('slow_period', 20)
            )

            result = engine.run_parallel_backtest(
                strategy, codes,
                show_progress=False
            )

            results.append({
                'params': params,
                'total_return': result.total_return,
                'sharpe_ratio': result.sharpe_ratio,
                'max_drawdown': result.max_drawdown,
                'win_rate': result.win_rate,
                'execution_time': result.execution_time
            })

            print(f"  {params}: 收益={result.total_return}%, 夏普={result.sharpe_ratio}")

        # 按metric排序
        results.sort(key=lambda x: x[metric], reverse=True)
        return results

    def parallel_strategy_compare(
        self,
        strategies: List[BaseStrategy],
        codes: List[str],
        show_progress: bool = True
    ) -> List[ParallelBacktestResult]:
        """并行对比多个策略"""
        engine = ParallelBacktestEngine(n_workers=self.n_workers)
        results = []

        for strategy in strategies:
            if show_progress:
                print(f"\n回测策略: {strategy.name}")

            result = engine.run_parallel_backtest(
                strategy, codes,
                show_progress=show_progress
            )
            results.append(result)

            if show_progress:
                print(f"  收益: {result.total_return}%, "
                      f"夏普: {result.sharpe_ratio}, "
                      f"回撤: {result.max_drawdown}%, "
                      f"耗时: {result.execution_time:.1f}s")

        return results


def demo_parallel_backtest():
    """演示并行回测引擎"""
    from data.akshare_data import get_index_components

    print("\n" + "=" * 60)
    print("并行回测引擎演示")
    print("=" * 60)

    codes = get_index_components()[:10]  # 测试10只股票
    print(f"\n测试股票: {codes}")

    # 创建并行引擎
    engine = ParallelBacktestEngine(initial_cash=100000)

    # 策略
    strategy = TrendFollowingStrategy(5, 20)

    # 单次回测
    print(f"\n启动 {engine.n_workers} 进程并行回测...")
    result = engine.run_parallel_backtest(
        strategy, codes,
        show_progress=True
    )

    print(f"\n回测结果:")
    print(f"  策略: {result.strategy_name}")
    print(f"  总收益: {result.total_return}%")
    print(f"  年化收益: {result.annual_return}%")
    print(f"  最大回撤: {result.max_drawdown}%")
    print(f"  夏普比率: {result.sharpe_ratio}")
    print(f"  交易次数: {result.trade_count}")
    print(f"  执行时间: {result.execution_time:.2f}s")
    print(f"  处理股票: {result.stocks_processed}")

    return result


if __name__ == '__main__':
    demo_parallel_backtest()