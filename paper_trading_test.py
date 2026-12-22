"""
模拟盘验证测试脚本
测试: 600519贵州茅台, 000858五粮液
验证: 信号生成 → 回测 → 交易执行 → 性能监控 完整流程
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from datetime import datetime
import json
import time

# 导入核心模块
from paper_trading import PaperTrader, OrderSide, Signal as PaperSignal
from trading_executor import TradingExecutor, TradingMode, TradingSignal, SignalAggregator
from performance_monitor import PerformanceMonitor, LatencyTracker, SystemMonitor
from backtests.backtest_engine import BacktestEngine, OptimizedBacktestEngine
from strategy_framework import TrendFollowingStrategy, MultiFactorStrategy
from data.akshare_data import fetch_realtime_quotes, fetch_stock_names, fetch_historical_data
from signals.signal_monitor import SignalMonitor


class TestResult:
    def __init__(self, name: str):
        self.name = name
        self.passed = False
        self.error = ""
        self.data = {}
        self.start_time = time.time()
        self.end_time = 0

    def complete(self, passed: bool = True, error: str = "", **kwargs):
        self.passed = passed
        self.error = error
        self.data = kwargs
        self.end_time = time.time()

    @property
    def duration_ms(self) -> float:
        return (self.end_time - self.start_time) * 1000


class PaperTradingTester:
    """模拟盘测试器"""

    def __init__(self):
        self.results = []
        self.report_data = {}
        self.test_codes = ['600519', '000858']
        self.initial_cash = 100000.0

    def log(self, msg: str):
        timestamp = datetime.now().strftime('%H:%M:%S')
        # Use ASCII-compatible symbols
        msg = msg.replace('✓', '[OK]').replace('✗', '[FAIL]')
        print(f"[{timestamp}] {msg}")

    def test_signal_generation(self) -> TestResult:
        """测试1: 信号生成"""
        result = TestResult("信号生成测试 (600519, 000858)")
        self.log("=" * 50)
        self.log("测试1: 信号生成")
        self.log("=" * 50)

        try:
            # 初始化信号监控器
            monitor = SignalMonitor()

            # 获取股票名称
            names = fetch_stock_names(self.test_codes)
            self.log(f"股票: {', '.join([f'{c}{names.get(c,'')}' for c in self.test_codes])}")

            # 检查买入信号
            buy_signals = monitor.check_buy_signals(self.test_codes)
            self.log(f"买入信号数量: {len(buy_signals)}")
            for sig in buy_signals[:5]:
                self.log(f"  BUY {sig['code']} {sig.get('name', '')} @ {sig['price']:.2f} 强度:{sig['strength']:.1f}")

            # 测试PaperTrader信号生成
            trader = PaperTrader(initial_cash=self.initial_cash)
            trader_signals = trader.generate_signals(self.test_codes)
            self.log(f"Trader信号数量: {len(trader_signals)}")

            result.complete(
                passed=True,
                buy_signals_count=len(buy_signals),
                trader_signals_count=len(trader_signals),
                signals=[s.to_dict() if hasattr(s, 'to_dict') else s for s in trader_signals]
            )
            self.log(f"✓ 信号生成测试通过")

        except Exception as e:
            result.complete(passed=False, error=str(e))
            self.log(f"✗ 信号生成测试失败: {e}")

        self.results.append(result)
        return result

    def test_backtest_flow(self) -> TestResult:
        """测试2: 回测流程"""
        result = TestResult("回测流程测试")
        self.log("=" * 50)
        self.log("测试2: 回测流程")
        self.log("=" * 50)

        try:
            engine = BacktestEngine(initial_cash=self.initial_cash)

            # 使用趋势跟踪策略
            strategy = TrendFollowingStrategy(5, 20)

            self.log(f"运行回测: {strategy.name}")
            backtest_result = engine.run_backtest(
                strategy=strategy,
                codes=self.test_codes,
                start_date=None,
                end_date=None
            )

            self.log(f"回测结果:")
            self.log(f"  总收益率: {backtest_result.total_return:.2f}%")
            self.log(f"  最大回撤: {backtest_result.max_drawdown:.2f}%")
            self.log(f"  夏普比率: {backtest_result.sharpe_ratio:.2f}")
            self.log(f"  胜率: {backtest_result.win_rate:.2f}%")
            self.log(f"  交易次数: {backtest_result.trade_count}")
            self.log(f"  最终价值: ¥{backtest_result.final_value:,.2f}")

            # 检查是否有交易
            has_trades = backtest_result.trade_count > 0

            result.complete(
                passed=True,
                total_return=backtest_result.total_return,
                max_drawdown=backtest_result.max_drawdown,
                sharpe_ratio=backtest_result.sharpe_ratio,
                win_rate=backtest_result.win_rate,
                trade_count=backtest_result.trade_count,
                final_value=backtest_result.final_value,
                has_trades=has_trades
            )
            self.log(f"✓ 回测流程测试通过")

        except Exception as e:
            result.complete(passed=False, error=str(e))
            self.log(f"✗ 回测流程测试失败: {e}")

        self.results.append(result)
        return result

    def test_trading_executor(self) -> TestResult:
        """测试3: TradingExecutor模拟交易"""
        result = TestResult("TradingExecutor测试")
        self.log("=" * 50)
        self.log("测试3: TradingExecutor模拟交易")
        self.log("=" * 50)

        try:
            # 创建模拟交易执行器
            executor = TradingExecutor(
                initial_cash=self.initial_cash,
                mode=TradingMode.PAPER
            )

            self.log(f"初始资金: ¥{self.initial_cash:,.2f}")

            # 模拟手动下单
            trader = executor.trader

            # 买入贵州茅台
            self.log("下单买入 600519 贵州茅台...")
            order1 = trader.place_order('600519', OrderSide.BUY, 100, 1800)
            self.log(f"  订单状态: {order1.status.value}")
            if order1.status.value == 'filled':
                self.log(f"  成交价格: ¥{order1.filled_price:.2f}")

            # 买入五粮液
            self.log("下单买入 000858 五粮液...")
            order2 = trader.place_order('000858', OrderSide.BUY, 200, 150)
            self.log(f"  订单状态: {order2.status.value}")
            if order2.status.value == 'filled':
                self.log(f"  成交价格: ¥{order2.filled_price:.2f}")

            # 获取账户摘要
            summary = trader.get_account_summary()
            self.log(f"\n账户摘要:")
            self.log(f"  现金: ¥{summary['cash']:,.2f}")
            self.log(f"  持仓市值: ¥{summary['market_value']:,.2f}")
            self.log(f"  总资产: ¥{summary['total_assets']:,.2f}")
            self.log(f"  持仓数量: {summary['position_count']}")

            # 获取持仓
            positions = trader.get_positions()
            self.log(f"\n当前持仓:")
            for p in positions:
                self.log(f"  {p.code} {p.name}: {p.quantity}股, 均价¥{p.avg_cost:.2f}, 现价¥{p.current_price:.2f}, 浮盈¥{p.unrealized_pnl:.2f}({p.unrealized_pnl_pct:.1f}%)")

            # 交易记录
            self.log(f"\n成交记录数: {len(trader.trades)}")

            result.complete(
                passed=True,
                cash=summary['cash'],
                market_value=summary['market_value'],
                total_assets=summary['total_assets'],
                position_count=summary['position_count'],
                trade_count=len(trader.trades),
                positions=[p.to_dict() for p in positions]
            )
            self.log(f"✓ TradingExecutor测试通过")

        except Exception as e:
            result.complete(passed=False, error=str(e))
            self.log(f"✗ TradingExecutor测试失败: {e}")

        self.results.append(result)
        return result

    def test_performance_monitor(self) -> TestResult:
        """测试4: 性能监控"""
        result = TestResult("性能监控测试")
        self.log("=" * 50)
        self.log("测试4: 性能监控")
        self.log("=" * 50)

        try:
            # 创建性能监控器
            monitor = PerformanceMonitor()

            # 记录模拟交易延迟
            self.log("记录模拟交易延迟...")
            import random
            for i in range(50):
                latency = random.gauss(50, 15)
                success = random.random() > 0.05
                monitor.record_trade_latency(f"ORD{i:04d}", latency, success)

            # 获取性能报告
            report = monitor.get_performance_report()
            self.log(f"\n性能报告:")
            self.log(f"  总操作数: {report.total_operations}")
            self.log(f"  成功率: {report.success_rate:.2%}")
            self.log(f"  平均延迟: {report.avg_latency_ms:.2f}ms")
            self.log(f"  P50延迟: {report.p50_latency_ms:.2f}ms")
            self.log(f"  P95延迟: {report.p95_latency_ms:.2f}ms")
            self.log(f"  P99延迟: {report.p99_latency_ms:.2f}ms")
            self.log(f"  最大延迟: {report.max_latency_ms:.2f}ms")
            self.log(f"  吞吐量: {report.ops_per_second:.2f} ops/s")

            # 系统监控
            sys_monitor = SystemMonitor()
            metrics = sys_monitor.get_metrics()
            self.log(f"\n系统指标:")
            self.log(f"  CPU: {metrics.cpu_percent:.1f}%")
            self.log(f"  内存: {metrics.memory_percent:.1f}% ({metrics.memory_used_mb:.1f}MB)")
            self.log(f"  磁盘: {metrics.disk_percent:.1f}%")

            result.complete(
                passed=True,
                total_operations=report.total_operations,
                success_rate=report.success_rate,
                avg_latency_ms=report.avg_latency_ms,
                p95_latency_ms=report.p95_latency_ms,
                ops_per_second=report.ops_per_second,
                cpu_percent=metrics.cpu_percent,
                memory_percent=metrics.memory_percent
            )
            self.log(f"✓ 性能监控测试通过")

        except Exception as e:
            result.complete(passed=False, error=str(e))
            self.log(f"✗ 性能监控测试失败: {e}")

        self.results.append(result)
        return result

    def test_complete_flow(self) -> TestResult:
        """测试5: 完整流程测试"""
        result = TestResult("完整流程测试")
        self.log("=" * 50)
        self.log("测试5: 完整流程 (信号→回测→执行)")
        self.log("=" * 50)

        try:
            # 1. 信号生成
            self.log("Step 1: 生成交易信号...")
            monitor = SignalMonitor()
            signals = monitor.check_buy_signals(self.test_codes)
            self.log(f"  生成 {len(signals)} 个买入信号")

            # 2. 回测验证
            self.log("Step 2: 回测验证...")
            engine = BacktestEngine(initial_cash=self.initial_cash)
            strategy = TrendFollowingStrategy(5, 20)
            backtest_result = engine.run_backtest(strategy, self.test_codes)
            self.log(f"  回测收益率: {backtest_result.total_return:.2f}%")

            # 3. 模拟执行
            self.log("Step 3: 模拟交易执行...")
            executor = TradingExecutor(
                initial_cash=self.initial_cash,
                mode=TradingMode.PAPER
            )

            # 执行扫描
            scan_result = executor.scan_opportunities(
                self.test_codes,
                strategies=[strategy],
                min_confidence=30.0
            )
            self.log(f"  扫描到 {len(scan_result)} 个交易机会")

            # 干跑执行
            dry_run_result = executor.execute_signals(scan_result[:2], dry_run=True)
            self.log(f"  干跑执行 {len(dry_run_result)} 个信号")

            # 4. 账户状态
            status = executor.get_account_status()
            self.log(f"\n最终账户状态:")
            self.log(f"  总资产: ¥{status['account']['total_assets']:,.2f}")
            self.log(f"  持仓数: {status['positions_count']}")
            self.log(f"  成交单数: {status['filled_orders']}")

            result.complete(
                passed=True,
                signals_generated=len(signals),
                backtest_return=backtest_result.total_return,
                opportunities_found=len(scan_result),
                dry_run_executions=len(dry_run_result),
                final_assets=status['account']['total_assets'],
                positions=status['positions_count']
            )
            self.log(f"✓ 完整流程测试通过")

        except Exception as e:
            result.complete(passed=False, error=str(e))
            self.log(f"✗ 完整流程测试失败: {e}")

        self.results.append(result)
        return result

    def generate_report(self) -> str:
        """生成测试报告"""
        self.log("\n" + "=" * 60)
        self.log("生成测试报告")
        self.log("=" * 60)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # 汇总结果
        total_tests = len(self.results)
        passed_tests = sum(1 for r in self.results if r.passed)
        failed_tests = total_tests - passed_tests

        report = {
            'test_timestamp': timestamp,
            'test_codes': self.test_codes,
            'initial_cash': self.initial_cash,
            'summary': {
                'total_tests': total_tests,
                'passed': passed_tests,
                'failed': failed_tests,
                'pass_rate': f"{passed_tests/total_tests*100:.1f}%" if total_tests > 0 else "0%"
            },
            'test_results': []
        }

        for r in self.results:
            test_entry = {
                'name': r.name,
                'passed': r.passed,
                'duration_ms': round(r.duration_ms, 2),
                'error': r.error,
                'data': r.data
            }
            report['test_results'].append(test_entry)

        # 保存JSON报告
        report_path = f"quant_reports/paper_trading_test_{timestamp}.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        self.log(f"JSON报告已保存: {report_path}")

        # 生成Markdown报告
        md_report = f"""# 模拟盘验证测试报告

**测试时间**: {timestamp}
**测试股票**: {', '.join(self.test_codes)}
**初始资金**: ¥{self.initial_cash:,.2f}

## 测试汇总

| 测试项 | 结果 | 耗时 |
|--------|------|------|
"""

        for r in self.results:
            status = "✓ 通过" if r.passed else f"✗ 失败: {r.error}"
            md_report += f"| {r.name} | {status} | {r.duration_ms:.0f}ms |\n"

        md_report += f"""
**汇总**: {passed_tests}/{total_tests} 通过 (通过率: {report['summary']['pass_rate']})

## 详细结果

"""

        for r in self.results:
            md_report += f"### {r.name}\n\n"
            if r.passed:
                for key, value in r.data.items():
                    if isinstance(value, float):
                        md_report += f"- **{key}**: {value:.2f}\n"
                    else:
                        md_report += f"- **{key}**: {value}\n"
            else:
                md_report += f"**错误**: {r.error}\n"
            md_report += "\n"

        md_report += """
## 结论

"""

        if passed_tests == total_tests:
            md_report += "✓ **所有测试通过** - 量化系统模拟盘验证成功\n"
        else:
            md_report += f"⚠ **{failed_tests}个测试失败** - 需要修复后重新测试\n"

        md_report += f"""
---
*报告自动生成: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""

        md_path = f"quant_reports/paper_trading_test_{timestamp}.md"
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(md_report)
        self.log(f"Markdown报告已保存: {md_path}")

        # 打印汇总
        self.log(f"\n{'='*50}")
        self.log(f"测试汇总")
        self.log(f"{'='*50}")
        self.log(f"总测试数: {total_tests}")
        self.log(f"通过: {passed_tests}")
        self.log(f"失败: {failed_tests}")
        self.log(f"通过率: {report['summary']['pass_rate']}")

        return md_path

    def run_all_tests(self):
        """运行所有测试"""
        self.log("\n" + "#" * 60)
        self.log("# 量化系统模拟盘验证测试")
        self.log(f"# 测试股票: {', '.join(self.test_codes)}")
        self.log("#" * 60 + "\n")

        # 测试1: 信号生成
        self.test_signal_generation()

        # 测试2: 回测流程
        self.test_backtest_flow()

        # 测试3: TradingExecutor
        self.test_trading_executor()

        # 测试4: 性能监控
        self.test_performance_monitor()

        # 测试5: 完整流程
        self.test_complete_flow()

        # 生成报告
        report_path = self.generate_report()

        return report_path


if __name__ == '__main__':
    tester = PaperTradingTester()
    report_path = tester.run_all_tests()
    print(f"\n测试完成! 报告: {report_path}")