"""
系统性能基准测试 (Performance Benchmark Suite)
==============================================

测试以下性能维度:
1. 回测性能 - 单股回测耗时, 多股并行加速比, 数据加载性能
2. 信号生成性能 - 策略信号生成, SignalAggregator 聚合, TapeBridge 记录
3. 内存使用 - 并行回测内存, 预计算数据内存爆炸风险(P1-1)
4. CircuitBreaker 性能 - can_buy/can_sell 延迟

运行方式:
    pytest tests/test_performance_benchmark.py -v --no-header
    pytest tests/test_performance_benchmark.py::test_backtest_engine_single_stock -v -s
"""

import sys
import os
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime, timedelta

import pytest
import numpy as np
import pandas as pd

# 确保项目路径可用
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================================
# Helper: Generate realistic synthetic stock data (no network needed)
# ============================================================================

def generate_synthetic_data(n_days: int = 500, seed: int = 42) -> pd.DataFrame:
    """生成模拟股票数据用于基准测试"""
    np.random.seed(seed)
    dates = pd.bdate_range(end=datetime.now().date(), periods=n_days)
    
    # 生成价格序列 (几何布朗运动)
    returns = np.random.normal(0.0004, 0.02, n_days)
    close = 100 * np.exp(np.cumsum(returns))
    
    high = close * (1 + np.abs(np.random.normal(0, 0.01, n_days)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, n_days)))
    volume = np.random.randint(100000, 10000000, n_days)
    open_price = close + np.random.normal(0, 0.5, n_days)
    
    df = pd.DataFrame({
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume,
    }, index=dates)
    return df


def generate_stock_data_dict(n_stocks: int = 5, n_days: int = 500) -> Dict[str, pd.DataFrame]:
    """生成多只虚拟股票数据"""
    data = {}
    codes = [f"{600000 + i}" for i in range(n_stocks)]
    for i, code in enumerate(codes):
        data[code] = generate_synthetic_data(n_days=n_days, seed=42 + i)
    return data


# ============================================================================
# Benchmark Results Collector
# ============================================================================

class BenchmarkResults:
    """收集基准测试结果用于报告"""
    _results: Dict[str, Any] = {}
    
    @classmethod
    def add(cls, name: str, duration_ms: float, **extra):
        cls._results[name] = {'duration_ms': round(duration_ms, 2), **extra}
    
    @classmethod
    def report(cls) -> str:
        lines = ["\n" + "=" * 70]
        lines.append("          量化系统性能基准测试报告")
        lines.append("=" * 70)
        lines.append(f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"  Python:   {sys.version.split()[0]}")
        lines.append(f"  Pandas:   {pd.__version__}")
        lines.append(f"  NumPy:    {np.__version__}")
        lines.append("-" * 70)
        
        categories = {}
        for name, data in cls._results.items():
            parts = name.split('/')
            cat = parts[0] if parts else 'other'
            if cat not in categories:
                categories[cat] = []
            categories[cat].append((name.split('/')[-1], data))
        
        cat_names = {
            'backtest': '📊 回测性能',
            'signal': '📡 信号处理',
            'memory': '💾 内存使用',
            'circuit': '⚡ 熔断器',
            'tape': '📼 纸带记录',
            'indicators': '📈 指标计算',
            'registry': '📋 策略注册',
        }
        
        for cat, items in categories.items():
            label = cat_names.get(cat, cat)
            lines.append(f"\n  {label}")
            lines.append("  " + "-" * 66)
            for name, data in sorted(items):
                duration = data.get('duration_ms', 0)
                details = {k: v for k, v in data.items() if k != 'duration_ms'}
                detail_str = ", ".join(f"{k}={v}" for k, v in details.items())
                if detail_str:
                    lines.append(f"    {name:40s} {duration:10.2f}ms  ({detail_str})")
                else:
                    lines.append(f"    {name:40s} {duration:10.2f}ms")
        
        lines.append("\n" + "=" * 70)
        return "\n".join(lines)


# ============================================================================
# 1. 回测性能 (Backtest Performance)
# ============================================================================

class TestBacktestPerformance:
    """回测引擎性能基准"""
    
    def test_backtest_engine_single_stock(self):
        """单股回测耗时 (BacktestEngine)"""
        from core.backtest.engine import BacktestEngine
        from core.strategy.trend import TrendFollowingStrategy
        
        # 用100天数据测试
        df = generate_synthetic_data(n_days=100)
        engine = BacktestEngine(initial_cash=100000)
        strategy = TrendFollowingStrategy(short_ma=5, long_ma=20)
        
        # Warm up
        strategy.generate_signals("test", df)
        
        # Benchmark
        n_runs = 3
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            result = engine.run_backtest(strategy, ["600000"], start_date="2024-01-01", end_date="2024-06-01")
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
        
        avg_ms = np.mean(times)
        BenchmarkResults.add("backtest/single_stock_100d", avg_ms, 
                           runs=n_runs, trade_count=result.trade_count)

    def test_backtest_engine_multi_stock_5(self):
        """5股回测耗时"""
        from core.backtest.engine import BacktestEngine
        from core.strategy.trend import TrendFollowingStrategy
        
        stock_data = generate_stock_data_dict(n_stocks=5, n_days=200)
        engine = BacktestEngine(initial_cash=100000)
        strategy = TrendFollowingStrategy(short_ma=5, long_ma=20)
        
        # Benchmark
        codes = list(stock_data.keys())[:5]
        start = time.perf_counter()
        result = engine.run_backtest(strategy, codes, start_date="2024-01-01", end_date="2024-08-01")
        elapsed = (time.perf_counter() - start) * 1000
        
        BenchmarkResults.add("backtest/multi_stock_5_200d", elapsed, 
                           trade_count=result.trade_count)

    def test_backtest_optimized_vs_original(self):
        """原始引擎 vs 优化引擎对比"""
        from core.backtest.engine import BacktestEngine
        from core.backtest.parallel import OptimizedBacktestEngine
        from core.strategy.trend import TrendFollowingStrategy
        
        stock_data = generate_stock_data_dict(n_stocks=3, n_days=200)
        codes = list(stock_data.keys())
        strategy = TrendFollowingStrategy(short_ma=5, long_ma=20)
        
        # 原始引擎
        start = time.perf_counter()
        engine1 = BacktestEngine(initial_cash=100000)
        engine1.run_backtest(strategy, codes, start_date="2024-01-01", end_date="2024-08-01")
        elapsed1 = (time.perf_counter() - start) * 1000
        
        # 优化引擎
        start = time.perf_counter()
        engine2 = OptimizedBacktestEngine(initial_cash=100000)
        engine2.run_backtest(strategy, codes, start_date="2024-01-01", end_date="2024-08-01")
        elapsed2 = (time.perf_counter() - start) * 1000
        
        BenchmarkResults.add("backtest/original_engine", elapsed1)
        BenchmarkResults.add("backtest/optimized_engine", elapsed2)
        BenchmarkResults.add("backtest/speedup_original_vs_optimized", 
                           elapsed1 - elapsed2, 
                           speedup=f"{elapsed1/max(elapsed2,0.1):.2f}x")


# ============================================================================
# 2. 信号生成性能 (Signal Generation Performance)
# ============================================================================

class TestSignalGenerationPerformance:
    """信号生成性能基准"""
    
    def test_strategy_signal_generation(self):
        """策略信号生成耗时 - 单股"""
        from core.strategy.trend import TrendFollowingStrategy
        from core.strategy.momentum import MomentumStrategy
        from core.strategy.macd import MACDStrategy
        
        df = generate_synthetic_data(n_days=500)
        n_runs = 100
        
        for name, strategy_class, params in [
            ("trend", TrendFollowingStrategy, {'short_ma': 5, 'long_ma': 20}),
            ("momentum", MomentumStrategy, {'rsi_period': 14}),
            ("macd", MACDStrategy, {'fast': 12, 'slow': 26, 'signal': 9}),
        ]:
            strategy = strategy_class(**params)
            
            start = time.perf_counter()
            for _ in range(n_runs):
                strategy.generate_signals("test", df)
            elapsed = (time.perf_counter() - start) * 1000 / n_runs
            
            BenchmarkResults.add(f"signal/generate_{name}", elapsed)

    def test_signal_aggregator_batch(self):
        """SignalAggregator 批量处理耗时"""
        from signal_aggregator import SignalAggregator, TradingSignal
        
        aggregator = SignalAggregator(dedup_window=300)
        
        # 生成模拟信号
        def make_signal(code, signal_type, strategy, confidence):
            return TradingSignal(
                code=code,
                name=f"Test_{code}",
                signal_type=signal_type,
                price=100.0,
                strength=70.0,
                reason=f"Test signal for {code}",
                strategy=strategy,
                confidence=confidence,
            )
        
        batch_sizes = [10, 50, 100]
        
        for batch_size in batch_sizes:
            signals = []
            for i in range(batch_size):
                code = f"600{i % 5:03d}"
                stype = "BUY" if i % 3 != 0 else "SELL"
                strategy = ["trend", "momentum", "macd"][i % 3]
                signals.append(make_signal(code, stype, strategy, 0.5 + 0.01 * (i % 50)))
            
            n_runs = 50
            start = time.perf_counter()
            for _ in range(n_runs):
                result = aggregator.process(signals)
            elapsed = (time.perf_counter() - start) * 1000 / n_runs
            
            BenchmarkResults.add(f"signal/aggregator_batch{batch_size}", elapsed,
                               dedup_count=result.dedup_count)

    def test_tape_bridge_record_latency(self):
        """TapeBridge 单次记录延迟"""
        from core.trading.tape_integration import TapeBridge
        from signal_notification import TradingSignal
        import tempfile
        import os
        
        # 使用临时文件
        with tempfile.TemporaryDirectory() as tmpdir:
            tape_path = os.path.join(tmpdir, "test_tape.json")
            bridge = TapeBridge(tape_path=tape_path)
            
            sig = TradingSignal(
                code="600000",
                name="测试",
                signal_type="BUY",
                price=100.0,
                strength=75.0,
                reason="Test signal",
                strategy="trend",
                confidence=0.7,
            )
            
            n_runs = 50
            start = time.perf_counter()
            for _ in range(n_runs):
                # 需要不同timestamp来避免去重
                sig2 = TradingSignal(
                    code="600000",
                    name="测试",
                    signal_type="BUY",
                    price=100.0 + _,
                    strength=75.0,
                    reason="Test signal",
                    strategy="trend",
                    confidence=0.7,
                    timestamp=f"2024-01-{(_ % 28) + 1:02d}",
                )
                bridge.record_signal(sig2, prev_close=99.0)
            elapsed = (time.perf_counter() - start) * 1000 / n_runs
            
            BenchmarkResults.add("tape/record_latency", elapsed,
                               total_records=len(bridge.recorder.entries))


# ============================================================================
# 3. 内存使用 (Memory Usage)
# ============================================================================

class TestMemoryUsage:
    """内存使用基准"""
    
    def test_indicator_cache_memory(self):
        """IndicatorCache 预计算内存占用"""
        from core.backtest.parallel import IndicatorCache
        
        df = generate_synthetic_data(n_days=500)
        
        tracemalloc.start()
        cache = IndicatorCache()
        cache.precompute_all(df)
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        BenchmarkResults.add("memory/indicator_cache_peak", peak / 1024,
                           unit="KB")
    
    def test_backtest_engine_memory_leak(self):
        """检查回测引擎是否有内存泄漏"""
        from core.backtest.engine import BacktestEngine
        from core.strategy.trend import TrendFollowingStrategy
        
        df = generate_synthetic_data(n_days=200)
        engine = BacktestEngine(initial_cash=100000)
        strategy = TrendFollowingStrategy(short_ma=5, long_ma=20)
        
        tracemalloc.start()
        # 多次运行回测，观察内存增长
        memory_usage = []
        for i in range(5):
            engine.run_backtest(strategy, ["600000"], start_date="2024-01-01", end_date="2024-08-01")
            current, _ = tracemalloc.get_traced_memory()
            memory_usage.append(current)
        
        tracemalloc.stop()
        
        growth = memory_usage[-1] - memory_usage[0] if len(memory_usage) > 1 else 0
        BenchmarkResults.add("memory/backtest_leak_check", growth / 1024,
                           unit="KB", 
                           first_mb=memory_usage[0]/1024/1024,
                           last_mb=memory_usage[-1]/1024/1024 if memory_usage else 0)

    def test_optimizer_stock_indicator_slices_memory(self):
        """
        OptimizedBacktestEngine 预计算指标切片内存 (P1-1 审计项)
        验证: 在大量股票×大量天数下, stock_indicator_slices 是否导致内存爆炸
        """
        from core.strategy.trend import TrendFollowingStrategy
        from core.strategy.data_models import BacktestTrade
        
        # 模拟 stock_indicator_slices 的行为
        n_stocks = 10
        n_days = 400
        stock_data = generate_stock_data_dict(n_stocks=n_stocks, n_days=n_days)
        strategy = TrendFollowingStrategy(short_ma=5, long_ma=20)
        
        # 计算日期到索引映射
        all_dates = set()
        for df in stock_data.values():
            all_dates.update(df.index.tolist())
        sorted_dates = sorted(all_dates)
        
        stock_date_to_idx = {}
        for code, df in stock_data.items():
            stock_date_to_idx[code] = {}
            for idx in df.index:
                key = idx.strftime('%Y-%m-%d') if hasattr(idx, 'strftime') else str(idx)[:10]
                stock_date_to_idx[code][key] = idx
        
        tracemalloc.start()
        
        # 模拟 stock_indicator_slices 构建 (这是导致内存爆炸的关键)
        slices_size = 0
        for code, df in stock_data.items():
            for date in sorted_dates:
                date_key = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)[:10]
                if date_key not in stock_date_to_idx[code]:
                    continue
                df_hist = df[df.index < date]  # 每次创建新的 DataFrame slice
                if len(df_hist) < 20:
                    continue
                # 这里模拟了 OptimizedBacktestEngine 中每只股票每天存一份数据
                slices_size += df_hist.memory_usage(deep=True).sum()
        
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        total_mb = peak / 1024 / 1024
        slices_mb = slices_size / 1024 / 1024
        
        BenchmarkResults.add("memory/opt_slices_total_peak", total_mb,
                           unit="MB", slices_mb=round(slices_mb, 2))


# ============================================================================
# 4. CircuitBreaker 性能 (Circuit Breaker Performance)
# ============================================================================

class TestCircuitBreakerPerformance:
    """熔断器性能基准"""
    
    def test_circuit_breaker_can_buy_latency(self):
        """can_buy 调用延迟"""
        from core.risk.circuit_breaker import MarketCircuitBreaker, CircuitBreakerConfig
        
        config = CircuitBreakerConfig(enabled=True)
        breaker = MarketCircuitBreaker(config=config)
        
        n_runs = 1000
        start = time.perf_counter()
        for _ in range(n_runs):
            breaker.can_buy("600000")
        elapsed = (time.perf_counter() - start) * 1000 / n_runs
        
        BenchmarkResults.add("circuit/can_buy_latency", elapsed,
                           unit="ms/call")
    
    def test_circuit_breaker_update_latency(self):
        """update_market_data 调用延迟"""
        from core.risk.circuit_breaker import MarketCircuitBreaker, CircuitBreakerConfig
        
        config = CircuitBreakerConfig(enabled=True)
        breaker = MarketCircuitBreaker(config=config)
        
        n_runs = 1000
        start = time.perf_counter()
        for _ in range(n_runs):
            breaker.update_market_data("600000", 100.0 + _ * 0.01, 100.0, 100.0, 101.0, 99.0)
        elapsed = (time.perf_counter() - start) * 1000 / n_runs
        
        BenchmarkResults.add("circuit/update_market_data_latency", elapsed,
                           unit="ms/call")


# ============================================================================
# 5. 指标计算性能 (Indicator Computation Performance)
# ============================================================================

class TestIndicatorPerformance:
    """技术指标计算性能基准"""
    
    def test_indicator_computation_speed(self):
        """各种指标计算耗时"""
        from core.indicators.trend import sma, ema, macd
        from core.indicators.volatility import atr, bollinger_bands
        from core.indicators.momentum import rsi
        
        df = generate_synthetic_data(n_days=500)
        n_runs = 100
        
        indicators = [
            ("sma_20", lambda: sma(df['close'], 20)),
            ("ema_12", lambda: ema(df['close'], 12)),
            ("macd", lambda: macd(df['close'])),
            ("atr_14", lambda: atr(df, 14)),
            ("bollinger", lambda: bollinger_bands(df['close'], 20, 2.0)),
            ("rsi_14", lambda: rsi(df['close'], 14)),
        ]
        
        for name, func in indicators:
            start = time.perf_counter()
            for _ in range(n_runs):
                func()
            elapsed = (time.perf_counter() - start) * 1000 / n_runs
            BenchmarkResults.add(f"indicators/{name}", elapsed,
                               unit="μs", runs=n_runs)


# ============================================================================
# 6. 策略注册表性能 (Strategy Registry Performance)
# ============================================================================

class TestRegistryPerformance:
    """策略注册表性能基准"""
    
    def test_registry_operations(self):
        """策略注册表操作耗时"""
        from core.strategy.registry import StrategyRegistry
        from core.strategy.config import StrategyConfig, MarketState, RiskLevel
        from core.strategy.trend import TrendFollowingStrategy
        
        n_runs = 1000
        
        registry = StrategyRegistry()
        
        # register 操作
        start = time.perf_counter()
        for _ in range(n_runs):
            reg = StrategyRegistry()
            cfg = StrategyConfig(
                name=f"test_strategy_{_}",
                strategy_class=TrendFollowingStrategy,
                description="Test strategy",
                market_states=[MarketState.TRENDING_UP],
                risk_level=RiskLevel.MEDIUM,
                priority=5,
                params={"short_ma": 5, "long_ma": 20},
            )
            reg.register(TrendFollowingStrategy, cfg)
        elapsed = (time.perf_counter() - start) * 1000 / n_runs
        
        BenchmarkResults.add("registry/register_operation", elapsed,
                           unit="μs/op")
        
        # get_instance 操作
        reg = StrategyRegistry()
        for i in range(100):
            cfg = StrategyConfig(
                name=f"strategy_{i}",
                strategy_class=TrendFollowingStrategy,
                description=f"Strategy {i}",
                market_states=[MarketState.TRENDING_UP],
                risk_level=RiskLevel.MEDIUM,
                priority=i,
                params={"short_ma": 5, "long_ma": 20},
            )
            reg.register(TrendFollowingStrategy, cfg)
        
        start = time.perf_counter()
        for _ in range(n_runs):
            cfg = reg.get(f"strategy_{_ % 100}")
        elapsed = (time.perf_counter() - start) * 1000 / n_runs
        
        BenchmarkResults.add("registry/get_operation", elapsed,
                           unit="μs/op")


# ============================================================================
# 7. 并行回测性能 (Parallel Backtest Performance)
# ============================================================================

class TestParallelBacktestPerformance:
    """并行回测性能基准"""
    
    def test_parallel_single_stock_latency(self):
        """单股回测在并行引擎中的耗时 (含进程启动开销)"""
        from backtests.parallel_backtest_engine import ParallelBacktestEngine
        from core.strategy.trend import TrendFollowingStrategy
        
        stock_data = generate_stock_data_dict(n_stocks=1, n_days=100)
        engine = ParallelBacktestEngine(initial_cash=100000, n_workers=2)
        strategy = TrendFollowingStrategy(short_ma=5, long_ma=20)
        
        start = time.perf_counter()
        result = engine.run_parallel_backtest(
            strategy, list(stock_data.keys()),
            start_date="2024-01-01", end_date="2024-06-01",
            show_progress=False
        )
        elapsed = (time.perf_counter() - start) * 1000
        
        BenchmarkResults.add("backtest/parallel_single_stock_100d", elapsed,
                           trades=result.trade_count,
                           time=result.execution_time)


# ============================================================================
# 8. Data Loading Performance
# ============================================================================

class TestDataLoadingPerformance:
    """数据加载性能基准 (使用本地缓存)"""
    
    def test_data_loading_from_cache(self):
        """从已有缓存加载数据的性能 (网络不可用时的行为)"""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        # 测纯 DataFrame 操作性能 (不依赖网络)
        n_stocks = 10
        stock_data = generate_stock_data_dict(n_stocks=n_stocks, n_days=500)
        
        # 测试 date-range alignment 性能 (这是 load 后的关键操作)
        start = time.perf_counter()
        all_dates = set()
        for df in stock_data.values():
            all_dates.update(df.index.tolist())
        sorted_dates = sorted(all_dates)
        
        # date 到 index 映射构建
        stock_date_to_idx = {}
        for code, df in stock_data.items():
            stock_date_to_idx[code] = {}
            for idx in df.index:
                key = idx.strftime('%Y-%m-%d') if hasattr(idx, 'strftime') else str(idx)[:10]
                stock_date_to_idx[code][key] = idx
        
        elapsed = (time.perf_counter() - start) * 1000
        
        BenchmarkResults.add("backtest/date_alignment_10s_500d", elapsed,
                           n_stocks=n_stocks, n_dates=len(sorted_dates))


# ============================================================================
# 9. Optimization Comparison (Optimization P10-27)
# ============================================================================

class TestOptimizationComparison:
    """优化前后对比测试"""

    def test_vectorized_signal_vs_original(self):
        """向量化信号生成 vs 原始趋势策略信号生成"""
        from core.backtest.vectorized_engine import VectorizedSignalEngine
        from core.strategy.trend import TrendFollowingStrategy

        df = generate_synthetic_data(n_days=500)
        close = df['close'].values
        n_runs = 200

        # 原始: 趋势策略逐次调用 generate_signals (内部重复计算MA)
        strategy = TrendFollowingStrategy(short_ma=5, long_ma=20)
        start = time.perf_counter()
        for _ in range(n_runs):
            strategy.generate_signals("test", df)
        orig_elapsed = (time.perf_counter() - start) * 1000 / n_runs

        # 优化: 向量化一次生成 (纯NumPy卷积)
        start = time.perf_counter()
        for _ in range(n_runs):
            VectorizedSignalEngine.generate_trend_signals(close, 5, 20)
        vec_elapsed = (time.perf_counter() - start) * 1000 / n_runs

        speedup = orig_elapsed / max(vec_elapsed, 0.0001)
        BenchmarkResults.add("opt/vectorized_signal_vs_original", vec_elapsed,
                           speedup=f"{speedup:.1f}x",
                           original_ms=round(orig_elapsed, 3))

    def test_tapebridge_batch_vs_immediate(self):
        """TapeBridge batch模式 vs 立即保存模式"""
        from signal_notification import TradingSignal
        from core.trading.tape_integration import TapeBridge
        import tempfile, os

        def make_signals(n):
            return [TradingSignal(
                code="600000", name="测试", signal_type="BUY",
                price=100.0 + i, strength=75.0, reason="Test",
                strategy="trend", confidence=0.7,
                timestamp=f"2024-01-{(i % 28) + 1:02d} 10:00:00",
            ) for i in range(n)]

        n_signals = 30
        signals = make_signals(n_signals)

        # 立即保存模式 (默认)
        with tempfile.TemporaryDirectory() as tmpdir1:
            bridge1 = TapeBridge(tape_path=os.path.join(tmpdir1, "tape1.json"),
                                batch_save=False)
            start = time.perf_counter()
            for sig in signals:
                bridge1.record_signal(sig, prev_close=99.0)
            immediate_ms = (time.perf_counter() - start) * 1000

        # 批量保存模式
        with tempfile.TemporaryDirectory() as tmpdir2:
            bridge2 = TapeBridge(tape_path=os.path.join(tmpdir2, "tape2.json"),
                                batch_save=True, batch_size=50)
            start = time.perf_counter()
            for sig in signals:
                bridge2.record_signal(sig, prev_close=99.0)
            bridge2.flush()  # 一次性保存
            batch_ms = (time.perf_counter() - start) * 1000

        speedup = immediate_ms / max(batch_ms, 0.001)
        BenchmarkResults.add("opt/tapebridge_batch_vs_immediate", batch_ms,
                           speedup=f"{speedup:.1f}x",
                           immediate_ms=round(immediate_ms, 3))

    def test_vectorized_backtest_vs_original(self):
        """向量化回测引擎 vs 原始回测引擎 (3股200天)"""
        from core.backtest.engine import BacktestEngine
        from core.backtest.vectorized_engine import VectorizedBacktestEngine
        from core.strategy.trend import TrendFollowingStrategy

        stock_data = generate_stock_data_dict(n_stocks=3, n_days=200)
        codes = list(stock_data.keys())
        strategy = TrendFollowingStrategy(short_ma=5, long_ma=20)

        # 原始引擎
        start = time.perf_counter()
        engine1 = BacktestEngine(initial_cash=100000)
        engine1.run_backtest(strategy, codes, start_date="2024-01-01", end_date="2024-08-01")
        orig_ms = (time.perf_counter() - start) * 1000

        # 向量化引擎
        start = time.perf_counter()
        engine2 = VectorizedBacktestEngine(initial_cash=100000, limit_filter_enabled=False)
        result2 = engine2.run_backtest(strategy, codes, start_date="2024-01-01", end_date="2024-08-01")
        vec_ms = (time.perf_counter() - start) * 1000

        speedup = orig_ms / max(vec_ms, 0.001)
        BenchmarkResults.add("opt/vectorized_backtest_3s_200d", vec_ms,
                           speedup=f"{speedup:.1f}x",
                           original_ms=round(orig_ms, 2),
                           trades=result2.trade_count)

    def test_memory_vectorized_vs_optimized_slices(self):
        """向量化信号 vs Optimization stock_indicator_slices 内存对比"""
        from core.backtest.vectorized_engine import VectorizedSignalEngine

        n_stocks = 10
        n_days = 400
        stock_data = generate_stock_data_dict(n_stocks=n_stocks, n_days=n_days)

        tracemalloc.start()
        for code, df in stock_data.items():
            close = df['close'].values
            VectorizedSignalEngine.generate_trend_signals(close, 5, 20)
        _, vec_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        baseline_mb = 33.41  # 从 opt_slices_total_peak 获取
        vec_mb = vec_peak / 1024 / 1024
        saving_percent = (1 - vec_mb / baseline_mb) * 100 if baseline_mb > 0 else 0

        BenchmarkResults.add("memory/vectorized_signal_peak", vec_mb,
                           unit="MB",
                           baseline_mb=baseline_mb,
                           saving=f"{saving_percent:.0f}%")


# ============================================================================
# TearDown: Print Report
# ============================================================================

@pytest.fixture(scope="session", autouse=True)
def print_benchmark_report(request):
    """在测试结束后打印基准测试报告"""
    yield
    report = BenchmarkResults.report()
    print(report)
    
    # 保存报告到文件
    report_path = PROJECT_ROOT / "docs" / "PERFORMANCE_BENCHMARK_REPORT.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding='utf-8')
    
    # 也保存到根目录
    root_report = PROJECT_ROOT / "PERFORMANCE_BENCHMARK_REPORT.txt"
    root_report.write_text(report, encoding='utf-8')
