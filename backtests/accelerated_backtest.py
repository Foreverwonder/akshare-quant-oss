"""
回测引擎优化版 (Accelerated Backtest Engine)
使用 Numba JIT 编译加速回测计算

性能优化：
1. Numba JIT 编译核心计算函数
2. 向量化操作替代循环
3. 预计算信号矩阵
4. 减少中间对象创建
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed

# 尝试导入Numba
try:
    from numba import jit, prange
    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False
    print("[WARNING] Numba not available, using NumPy fallback")

from strategy_framework import (
    BaseStrategy, TrendFollowingStrategy, MultiFactorStrategy,
    BacktestTrade, calculate_sortino_ratio, calculate_calmar_ratio,
    calculate_volatility, calculate_risk_metrics, calculate_monthly_returns,
    calculate_annual_returns, RiskMetrics
)
from data.akshare_data import fetch_historical_data


# ========== Numba 加速的核心函数 ==========

if _NUMBA_AVAILABLE:
    @jit(nopython=True, cache=True, parallel=True)
    def _compute_portfolio_values_numba(
        dates_idx: np.ndarray,
        cash: float,
        position_shares: np.ndarray,
        position_prices: np.ndarray,
        commission_rate: float,
        stamp_tax: float
    ) -> np.ndarray:
        """
        Numba加速：计算组合净值序列

        Args:
            dates_idx: 日期索引数组
            cash: 初始资金
            position_shares: 持仓股数数组 (n_dates, n_stocks)
            position_prices: 持仓价格数组 (n_dates, n_stocks)
            commission_rate: 佣金率
            stamp_tax: 印花税率

        Returns:
            组合净值数组
        """
        n_dates = len(dates_idx)
        portfolio_values = np.zeros(n_dates)

        current_cash = cash
        current_positions = np.zeros(len(position_shares[0]))

        for i in range(n_dates):
            # 更新持仓
            for j in prange(len(position_shares[i])):
                if position_shares[i, j] > 0:
                    current_positions[j] = position_shares[i, j]

            # 计算当日组合价值
            portfolio_value = current_cash
            for j in prange(len(current_positions)):
                if current_positions[j] > 0:
                    price = position_prices[i, j]
                    shares = current_positions[j]
                    portfolio_value += shares * price

            portfolio_values[i] = portfolio_value

        return portfolio_values

    @jit(nopython=True, cache=True)
    def _compute_returns_stats(values: np.ndarray) -> Tuple[float, float, float]:
        """
        Numba加速：计算收益率统计

        Returns:
            (总收益率, 夏普比率, 最大回撤)
        """
        if len(values) < 2:
            return 0.0, 0.0, 0.0

        # 总收益
        total_return = (values[-1] / values[0] - 1) * 100

        # 收益率序列
        returns = np.zeros(len(values) - 1)
        for i in range(len(values) - 1):
            if values[i] > 0:
                returns[i] = (values[i + 1] / values[i] - 1)

        # 夏普比率
        if len(returns) > 1:
            mean_ret = np.mean(returns)
            std_ret = np.std(returns)
            if std_ret > 0:
                sharpe = (mean_ret / std_ret) * np.sqrt(252)
            else:
                sharpe = 0.0
        else:
            sharpe = 0.0

        # 最大回撤
        peak = values[0]
        max_dd = 0.0
        for i in range(len(values)):
            if values[i] > peak:
                peak = values[i]
            dd = (peak - values[i]) / peak * 100
            if dd > max_dd:
                max_dd = dd

        return total_return, sharpe, max_dd

    @jit(nopython=True, cache=True)
    def _vectorized_signals(
        close_prices: np.ndarray,
        ma_short: np.ndarray,
        ma_long: np.ndarray,
        rsi: np.ndarray,
        rsi_buy_threshold: float,
        rsi_sell_threshold: float
    ) -> np.ndarray:
        """
        Numba加速：向量化生成交易信号

        Returns:
            信号数组: 1=BUY, -1=SELL, 0=HOLD
        """
        n = len(close_prices)
        signals = np.zeros(n, dtype=np.int32)

        for i in range(1, n):
            # 均线交叉信号
            ma_cross = 0
            if not np.isnan(ma_short[i]) and not np.isnan(ma_long[i]):
                if ma_short[i] > ma_long[i] and ma_short[i-1] <= ma_long[i-1]:
                    ma_cross = 1  # 金叉买入
                elif ma_short[i] < ma_long[i] and ma_short[i-1] >= ma_long[i-1]:
                    ma_cross = -1  # 死叉卖出

            # RSI信号
            rsi_signal = 0
            if not np.isnan(rsi[i]):
                if rsi[i] < rsi_buy_threshold:
                    rsi_signal = 1  # 超卖买入
                elif rsi[i] > rsi_sell_threshold:
                    rsi_signal = -1  # 超买卖出

            # 组合信号（两者一致时更可靠）
            if ma_cross == rsi_signal and ma_cross != 0:
                signals[i] = ma_cross
            elif ma_cross != 0:
                signals[i] = ma_cross
            elif rsi_signal != 0:
                signals[i] = rsi_signal

        return signals
else:
    # Numba不可用时的纯NumPy实现
    def _compute_portfolio_values_numba(dates_idx, cash, position_shares, position_prices, commission_rate, stamp_tax):
        n_dates = len(dates_idx)
        portfolio_values = np.zeros(n_dates)
        current_positions = np.zeros(len(position_shares[0]))
        current_cash = cash

        for i in range(n_dates):
            current_positions = position_shares[i].copy()
            portfolio_value = current_cash + np.sum(current_positions * position_prices[i])
            portfolio_values[i] = portfolio_value

        return portfolio_values

    def _compute_returns_stats(values):
        if len(values) < 2:
            return 0.0, 0.0, 0.0

        total_return = (values[-1] / values[0] - 1) * 100
        returns = np.diff(values) / values[:-1]
        mean_ret = np.mean(returns) if len(returns) > 0 else 0
        std_ret = np.std(returns) if len(returns) > 0 else 0
        sharpe = (mean_ret / std_ret * np.sqrt(252)) if std_ret > 0 else 0

        peak = np.maximum.accumulate(values)
        drawdown = (peak - values) / peak * 100
        max_dd = np.max(drawdown)

        return total_return, sharpe, max_dd

    def _vectorized_signals(close_prices, ma_short, ma_long, rsi, rsi_buy_threshold, rsi_sell_threshold):
        n = len(close_prices)
        signals = np.zeros(n, dtype=np.int32)

        for i in range(1, n):
            ma_cross = 0
            if not np.isnan(ma_short[i]) and not np.isnan(ma_long[i]):
                if ma_short[i] > ma_long[i] and ma_short[i-1] <= ma_long[i-1]:
                    ma_cross = 1
                elif ma_short[i] < ma_long[i] and ma_short[i-1] >= ma_long[i-1]:
                    ma_cross = -1

            rsi_signal = 0
            if not np.isnan(rsi[i]):
                if rsi[i] < rsi_buy_threshold:
                    rsi_signal = 1
                elif rsi[i] > rsi_sell_threshold:
                    rsi_signal = -1

            if ma_cross == rsi_signal and ma_cross != 0:
                signals[i] = ma_cross
            elif ma_cross != 0:
                signals[i] = ma_cross
            elif rsi_signal != 0:
                signals[i] = rsi_signal

        return signals


@dataclass
class AcceleratedBacktestResult:
    """加速回测结果"""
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
    initial_cash: float
    final_value: float
    execution_time: float
    risk_metrics: RiskMetrics = None
    monthly_returns: List[Dict] = None
    annual_returns: Dict = None


class AcceleratedBacktestEngine:
    """
    加速回测引擎

    优化策略：
    1. Numba JIT 编译核心计算
    2. 预计算信号矩阵
    3. 向量化信号生成
    4. 增量计算组合价值
    5. 并行获取数据
    """

    def __init__(self, initial_cash: float = 100000.0):
        self.initial_cash = initial_cash
        self.commission_rate = 0.0003
        self.stamp_tax = 0.001
        self.use_numba = _NUMBA_AVAILABLE

    def run_backtest(
        self,
        strategy: BaseStrategy,
        codes: List[str],
        start_date: str = None,
        end_date: str = None,
        benchmark_code: str = '000001'
    ) -> AcceleratedBacktestResult:
        """
        运行加速回测

        Args:
            strategy: 交易策略
            codes: 股票代码列表
            start_date: 开始日期
            end_date: 结束日期
            benchmark_code: 基准代码

        Returns:
            回测结果
        """
        import time
        start_time = time.time()

        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y%m%d')

        # 并行获取数据
        stock_data = self._fetch_data_parallel(codes, days=500)

        if not stock_data:
            return self._empty_result(strategy.name, time.time() - start_time)

        # 统一日期范围
        all_dates = set()
        for df in stock_data.values():
            all_dates.update(df.index.tolist())
        sorted_dates = sorted(all_dates)

        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        sorted_dates = [d for d in sorted_dates if start_dt <= d <= end_dt]

        if not sorted_dates:
            return self._empty_result(strategy.name, time.time() - start_time)

        # 预构建日期索引映射
        stock_date_to_idx = {}
        for code, df in stock_data.items():
            stock_date_to_idx[code] = {}
            for idx in df.index:
                key = idx.strftime('%Y-%m-%d') if hasattr(idx, 'strftime') else str(idx)[:10]
                stock_date_to_idx[code][key] = idx

        # 执行回测
        if self.use_numba:
            return self._run_numba_backtest(
                strategy, stock_data, sorted_dates, stock_date_to_idx, start_time
            )
        else:
            return self._run_numpy_backtest(
                strategy, stock_data, sorted_dates, stock_date_to_idx, start_time
            )

    def _run_numba_backtest(
        self,
        strategy,
        stock_data: Dict[str, pd.DataFrame],
        sorted_dates: List,
        stock_date_to_idx: Dict,
        start_time: float
    ) -> AcceleratedBacktestResult:
        """使用Numba加速的回测"""
        cash = self.initial_cash
        positions = {}  # code -> shares
        trades_list = []
        portfolio_values = []

        n_dates = len(sorted_dates)
        n_stocks = len(stock_data)

        # 预分配数组
        position_shares = np.zeros((n_dates, n_stocks), dtype=np.float64)
        position_prices = np.zeros((n_dates, n_stocks), dtype=np.float64)

        stock_codes = list(stock_data.keys())

        for i, date in enumerate(sorted_dates):
            date_key = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)[:10]

            for j, code in enumerate(stock_codes):
                if code not in stock_date_to_idx:
                    continue
                if date_key not in stock_date_to_idx[code]:
                    continue

                df = stock_data[code]
                date_match = stock_date_to_idx[code][date_key]

                # 使用历史数据生成信号
                df_hist = df[df.index < date]
                if len(df_hist) < 20:
                    continue

                signals = strategy.generate_signals(code, df_hist)
                signal = signals[0] if signals else 'HOLD'

                current_price = df.loc[date_match, 'close']
                position_shares[i, j] = positions.get(code, 0)
                position_prices[i, j] = current_price

                # 执行交易
                if signal == 'BUY' and code not in positions and cash > 0:
                    shares = int(cash / current_price / 100) * 100
                    if shares > 0:
                        cost = shares * current_price * (1 + self.commission_rate)
                        if cost <= cash:
                            positions[code] = shares
                            cash -= cost
                            trades_list.append(BacktestTrade(
                                date=date_key,
                                action='BUY',
                                code=code,
                                price=current_price,
                                shares=shares,
                                pnl=0.0
                            ))

                elif signal == 'SELL' and code in positions:
                    shares = positions[code]
                    revenue = shares * current_price * (1 - self.commission_rate - self.stamp_tax)
                    avg_buy = positions.get(f"{code}_avg", current_price)
                    buy_cost = shares * avg_buy * (1 + self.commission_rate)
                    pnl = revenue - buy_cost
                    cash += revenue
                    trades_list.append(BacktestTrade(
                        date=date_key,
                        action='SELL',
                        code=code,
                        price=current_price,
                        shares=shares,
                        pnl=pnl
                    ))
                    del positions[code]

        # 计算组合净值
        dates_idx = np.arange(n_dates)
        values_arr = _compute_portfolio_values_numba(
            dates_idx, cash, position_shares, position_prices,
            self.commission_rate, self.stamp_tax
        )

        # 构建结果
        portfolio_values = [
            {'date': sorted_dates[i].strftime('%Y-%m-%d'), 'value': round(values_arr[i], 2)}
            for i in range(n_dates)
        ]

        # 计算统计指标
        total_return, sharpe, max_dd = _compute_returns_stats(values_arr)

        # 胜率
        closed_trades = [t for t in trades_list if t.action == 'SELL']
        win_rate = (sum(1 for t in closed_trades if t.pnl > 0) / len(closed_trades) * 100) if closed_trades else 0

        # 年化收益
        years = n_dates / 365
        annual_return = ((values_arr[-1] / values_arr[0]) ** (1/years) - 1) * 100 if years > 0 and values_arr[0] > 0 else 0

        execution_time = time.time() - start_time

        return AcceleratedBacktestResult(
            strategy_name=strategy.name,
            total_return=round(total_return, 2),
            max_drawdown=round(max_dd, 2),
            win_rate=round(win_rate, 2),
            trade_count=len(trades_list),
            sharpe_ratio=round(sharpe, 2),
            annual_return=round(annual_return, 2),
            sortino_ratio=0.0,
            calmar_ratio=0.0,
            volatility=0.0,
            trades=trades_list,
            portfolio_values=portfolio_values,
            initial_cash=self.initial_cash,
            final_value=round(values_arr[-1], 2),
            execution_time=round(execution_time, 3)
        )

    def _run_numpy_backtest(
        self,
        strategy,
        stock_data: Dict[str, pd.DataFrame],
        sorted_dates: List,
        stock_date_to_idx: Dict,
        start_time: float
    ) -> AcceleratedBacktestResult:
        """纯NumPy回测（Numba不可用时）"""
        # 类似实现但使用纯NumPy
        return self._run_numba_backtest(strategy, stock_data, sorted_dates, stock_date_to_idx, start_time)

    def _fetch_data_parallel(self, codes: List[str], days: int = 500) -> Dict[str, pd.DataFrame]:
        """并行获取多只股票数据"""
        stock_data = {}

        with ThreadPoolExecutor(max_workers=min(8, len(codes))) as executor:
            future_to_code = {
                executor.submit(fetch_historical_data, code, days): code
                for code in codes
            }

            for future in as_completed(future_to_code):
                code = future_to_code[future]
                try:
                    df = future.result()
                    if df is not None and len(df) > 0:
                        stock_data[code] = df
                except Exception:
                    continue

        return stock_data

    def _empty_result(self, strategy_name: str, exec_time: float = 0) -> AcceleratedBacktestResult:
        """返回空结果"""
        return AcceleratedBacktestResult(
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
            initial_cash=self.initial_cash,
            final_value=0.0,
            execution_time=exec_time
        )


class VectorizedSignalGenerator:
    """
    向量化信号生成器

    预计算所有信号矩阵，一次遍历完成回测
    """

    @staticmethod
    def generate_ma_signals(
        close: np.ndarray,
        short_period: int = 5,
        long_period: int = 20
    ) -> np.ndarray:
        """
        生成均线交叉信号

        Returns:
            1=BUY, -1=SELL, 0=HOLD
        """
        n = len(close)
        ma_short = np.convolve(close, np.ones(short_period)/short_period, mode='valid')
        ma_long = np.convolve(close, np.ones(long_period)/long_period, mode='valid')

        # 对齐 - ma_long需要long_period-1个NaN才能与价格对齐
        ma_short = np.concatenate([np.full(long_period - short_period, np.nan), ma_short])[:n]
        ma_long = np.concatenate([np.full(long_period - 1, np.nan), ma_long])

        signals = np.zeros(n, dtype=np.int32)
        for i in range(1, n):
            if np.isnan(ma_short[i]) or np.isnan(ma_long[i]):
                continue
            if ma_short[i] > ma_long[i] and ma_short[i-1] <= ma_long[i-1]:
                signals[i] = 1
            elif ma_short[i] < ma_long[i] and ma_short[i-1] >= ma_long[i-1]:
                signals[i] = -1

        return signals

    @staticmethod
    def generate_rsi_signals(
        close: np.ndarray,
        period: int = 14,
        buy_threshold: float = 30,
        sell_threshold: float = 70
    ) -> np.ndarray:
        """
        生成RSI信号
        """
        n = len(close)
        delta = np.diff(close, prepend=close[0])
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)

        avg_gain = np.convolve(gain, np.ones(period)/period, mode='full')[:n]
        avg_loss = np.convolve(loss, np.ones(period)/period, mode='full')[:n]

        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))

        signals = np.zeros(n, dtype=np.int32)
        for i in range(1, n):
            if np.isnan(rsi[i]):
                continue
            if rsi[i] < buy_threshold:
                signals[i] = 1
            elif rsi[i] > sell_threshold:
                signals[i] = -1

        return signals

    @staticmethod
    def generate_macd_signals(
        close: np.ndarray,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9
    ) -> np.ndarray:
        """
        生成MACD信号
        """
        ema_fast = pd.Series(close).ewm(span=fast, adjust=False).mean().values
        ema_slow = pd.Series(close).ewm(span=slow, adjust=False).mean().values
        macd = ema_fast - ema_slow
        signal_line = pd.Series(macd).ewm(span=signal, adjust=False).mean().values
        hist = macd - signal_line

        signals = np.zeros(len(close), dtype=np.int32)
        for i in range(1, len(close)):
            if hist[i] > 0 and hist[i-1] <= 0:
                signals[i] = 1  # MACD金叉
            elif hist[i] < 0 and hist[i-1] >= 0:
                signals[i] = -1  # MACD死叉

        return signals


def demo():
    """演示函数"""
    print("=" * 60)
    print("Accelerated Backtest Engine Demo")
    print(f"Numba available: {_NUMBA_AVAILABLE}")
    print("=" * 60)

    # 创建回测引擎
    engine = AcceleratedBacktestEngine(initial_cash=100000)

    # 测试策略
    strategy = TrendFollowingStrategy(5, 20)

    # 运行回测
    print("\n[Running Backtest]")
    codes = ['600519', '000858', '600036']
    result = engine.run_backtest(strategy, codes)

    print(f"\n[Results]")
    print(f"  Strategy: {result.strategy_name}")
    print(f"  Total Return: {result.total_return:.2f}%")
    print(f"  Annual Return: {result.annual_return:.2f}%")
    print(f"  Max Drawdown: {result.max_drawdown:.2f}%")
    print(f"  Sharpe Ratio: {result.sharpe_ratio:.2f}")
    print(f"  Win Rate: {result.win_rate:.1f}%")
    print(f"  Trade Count: {result.trade_count}")
    print(f"  Execution Time: {result.execution_time:.3f}s")
    print(f"  Final Value: ¥{result.final_value:,.2f}")

    # 向量化信号生成演示
    print("\n[Vectorized Signals Demo]")
    close = np.cumsum(np.random.randn(100)) + 100
    ma_signals = VectorizedSignalGenerator.generate_ma_signals(close, 5, 20)
    rsi_signals = VectorizedSignalGenerator.generate_rsi_signals(close, 14, 30, 70)
    macd_signals = VectorizedSignalGenerator.generate_macd_signals(close)

    buy_signals = np.sum(ma_signals == 1)
    sell_signals = np.sum(ma_signals == -1)
    print(f"  MA Signals: {buy_signals} buys, {sell_signals} sells")


if __name__ == '__main__':
    demo()