"""
模拟盘实操脚本
整合股票池、选股、并行回测、信号生成、模拟交易
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import json
import pandas as pd

from stock_pool import StockPool, get_tradeable_codes
from stock_selectors.stock_selector import StockSelector
from strategy_framework import (
    TrendFollowingStrategy, MACDStrategy, MomentumStrategy,
    BollingerBandsStrategy, MultiFactorStrategy, BaseStrategy
)
from backtests.parallel_backtest_engine import ParallelBacktestEngine
from paper_trading import PaperTrader, OrderSide, Signal
from data.akshare_data import fetch_realtime_quotes, fetch_stock_names


class SimTradingRunner:
    """
    模拟盘实操运行器

    功能：
    1. 股票池管理 (蓝筹+ETF)
    2. 选股策略 (趋势/成交量/动量)
    3. 多股票并行回测
    4. 信号生成与评估
    5. 模拟交易执行
    6. 持仓管理与风控
    7. 绩效报告生成
    """

    def __init__(
        self,
        initial_cash: float = 100000.0,
        max_positions: int = 5,
        position_size_pct: float = 0.2,
        save_path: str = None
    ):
        self.initial_cash = initial_cash
        self.max_positions = max_positions
        self.position_size_pct = position_size_pct

        # 核心组件
        self.stock_pool = StockPool()
        self.stock_selector = StockSelector(top_n=50)
        self.backtest_engine = ParallelBacktestEngine(initial_cash=initial_cash)
        self.paper_trader = PaperTrader(
            initial_cash=initial_cash,
            save_path=save_path
        )

        # 策略
        self.strategies = {
            'trend': TrendFollowingStrategy(5, 20),
            'macd': MACDStrategy(),
            'momentum': MomentumStrategy(),
            'bollinger': BollingerBandsStrategy(),
            'multi': MultiFactorStrategy(),
        }
        self.current_strategy = 'trend'

        # 状态
        self.trade_history = []
        self.performance_history = []

    def set_strategy(self, strategy_name: str):
        """设置交易策略"""
        if strategy_name in self.strategies:
            self.current_strategy = strategy_name
            print(f"策略切换: {strategy_name}")
        else:
            print(f"未知策略: {strategy_name}, 使用默认trend")

    def select_stocks(
        self,
        method: str = 'trend',
        top_n: int = 10,
        stock_type: str = 'tradeable'
    ) -> List[Dict]:
        """
        选股

        Args:
            method: 选股方法 (trend/volume/momentum)
            top_n: 返回前N只
            stock_type: 股票池类型

        Returns:
            选股结果列表
        """
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 开始选股...")
        print(f"  方法: {method}, 池: {stock_type}, 数量: {top_n}")

        # 获取候选股票
        if stock_type == 'all':
            codes = self.stock_pool.get_codes()
        else:
            codes = self.stock_pool.get_codes(stock_type)

        # 选股
        if method == 'trend':
            candidates = self.stock_selector.select_by_trend(codes)
        elif method == 'volume':
            candidates = self.stock_selector.select_by_volume(codes)
        elif method == 'momentum':
            candidates = self.stock_selector.select_by_momentum(codes)
        else:
            candidates = self.stock_selector.select_by_trend(codes)

        result = candidates[:top_n]
        print(f"  选出 {len(result)} 只股票:")
        for i, s in enumerate(result, 1):
            print(f"    {i}. {s['code']} {s['name']} (强度:{s.get('strength', s.get('volume_ratio', s.get('momentum', 'N/A')))}")

        return result

    def backtest_stocks(
        self,
        codes: List[str],
        strategy_name: str = None,
        days: int = 365
    ) -> Dict:
        """
        并行回测多只股票

        Args:
            codes: 股票代码列表
            strategy_name: 策略名称
            days: 回测天数

        Returns:
            回测结果
        """
        if strategy_name is None:
            strategy_name = self.current_strategy

        strategy = self.strategies.get(strategy_name, self.strategies['trend'])

        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 开始并行回测...")
        print(f"  策略: {strategy.name}")
        print(f"  股票: {len(codes)} 只")
        print(f"  天数: {days}")

        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y%m%d')
        end_date = datetime.now().strftime('%Y%m%d')

        result = self.backtest_engine.run_parallel_backtest(
            strategy=strategy,
            codes=codes,
            start_date=start_date,
            end_date=end_date,
            show_progress=True
        )

        # 打印结果
        print(f"\n回测结果:")
        print(f"  总收益: {result.total_return:.2f}%")
        print(f"  年化收益: {result.annual_return:.2f}%")
        print(f"  最大回撤: {result.max_drawdown:.2f}%")
        print(f"  夏普比率: {result.sharpe_ratio:.2f}")
        print(f"  胜率: {result.win_rate:.2f}%")
        print(f"  交易次数: {result.trade_count}")
        print(f"  处理股票: {result.stocks_processed}")
        print(f"  耗时: {result.execution_time:.2f}s")

        return result.to_dict()

    def filter_by_backtest(
        self,
        candidates: List[Dict],
        min_return: float = -10,
        max_drawdown: float = 30,
        min_sharpe: float = 0
    ) -> List[Dict]:
        """
        根据回测结果过滤股票

        Args:
            candidates: 候选股票
            min_return: 最小收益率
            max_drawdown: 最大回撤
            min_sharpe: 最小夏普比率

        Returns:
            过滤后的股票
        """
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 回测过滤...")
        print(f"  阈值: 收益>{min_return}%, 回撤<{max_drawdown}%, 夏普>{min_sharpe}")

        codes = [c['code'] for c in candidates]

        # 批量回测并获取单只股票指标
        strategy = self.strategies.get(self.current_strategy, self.strategies['trend'])
        start_date = (datetime.now() - timedelta(days=365)).strftime('%Y%m%d')
        end_date = datetime.now().strftime('%Y%m%d')

        _, stock_metrics = self.backtest_engine.run_backtest_with_stock_metrics(
            strategy=strategy,
            codes=codes,
            start_date=start_date,
            end_date=end_date,
            show_progress=True
        )

        # 构建股票代码到指标的映射
        metrics_map = {m.code: m for m in stock_metrics}

        # 根据阈值过滤
        filtered = []
        for candidate in candidates:
            code = candidate['code']
            if code not in metrics_map:
                continue
            m = metrics_map[code]
            if (m.total_return >= min_return and
                m.max_drawdown <= max_drawdown and
                m.sharpe_ratio >= min_sharpe):
                filtered.append(candidate)

        print(f"  通过: {len(filtered)}/{len(candidates)}")

        return filtered

    def generate_signals(
        self,
        codes: List[str],
        strategy_name: str = None
    ) -> List[Signal]:
        """
        生成交易信号

        Args:
            codes: 股票代码列表
            strategy_name: 策略名称

        Returns:
            信号列表
        """
        if strategy_name is None:
            strategy_name = self.current_strategy

        strategy = self.strategies.get(strategy_name, self.strategies['trend'])

        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 生成信号...")
        print(f"  策略: {strategy.name}")
        print(f"  股票: {len(codes)} 只")

        signals = self.paper_trader.generate_signals(codes, strategy)

        buy_signals = [s for s in signals if s.signal_type == 'BUY']
        sell_signals = [s for s in signals if s.signal_type == 'SELL']

        print(f"  买入信号: {len(buy_signals)}")
        print(f"  卖出信号: {len(sell_signals)}")

        for s in signals:
            print(f"    {s.signal_type}: {s.code} {s.name} @ {s.price} (强度:{s.strength:.0f})")

        return signals

    def execute_signals(self, signals: List[Signal]) -> List:
        """
        执行信号

        Args:
            signals: 信号列表

        Returns:
            订单列表
        """
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 执行信号...")

        orders = self.paper_trader.execute_signals(signals)

        for order in orders:
            status = "✓" if order.status.value == "filled" else "✗"
            print(f"  {status} {order.side.value.upper()}: {order.code} {order.quantity}@{order.price}")

        return orders

    def run_trading_cycle(self, codes: List[str] = None) -> Dict:
        """
        运行完整交易周期

        Args:
            codes: 股票代码列表，None则使用股票池

        Returns:
            交易周期结果
        """
        if codes is None:
            codes = self.stock_pool.get_codes('tradeable')

        print("\n" + "=" * 60)
        print(f"模拟交易周期 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 60)

        # 1. 生成信号
        signals = self.generate_signals(codes)

        # 2. 执行信号
        orders = self.execute_signals(signals)

        # 3. 获取最新报价
        quotes = fetch_realtime_quotes(codes)
        prices = {code: q.get('price', 0) for code, q in quotes.items() if q}

        # 4. 获取账户状态
        account = self.paper_trader.get_account_summary(prices)
        positions = self.paper_trader.get_positions(prices)

        print(f"\n账户状态:")
        print(f"  现金: {account['cash']:.2f}")
        print(f"  持仓: {account['market_value']:.2f}")
        print(f"  总资产: {account['total_assets']:.2f}")
        print(f"  收益率: {account['total_pnl_pct']:.2f}%")

        print(f"\n持仓 ({len(positions)}只):")
        for p in positions:
            print(f"  {p.code} {p.name}: {p.quantity}股 @ {p.current_price} (盈亏:{p.unrealized_pnl:.2f})")

        # 保存结果
        result = {
            'timestamp': datetime.now().isoformat(),
            'account': account,
            'signals': [s.to_dict() for s in signals],
            'orders': [o.to_dict() for o in orders],
            'positions': [p.to_dict() for p in positions]
        }

        self.performance_history.append(result)

        return result

    def parallel_backtest_multi_stocks(
        self,
        stock_type: str = 'blue_chip',
        strategy_name: str = None
    ) -> Dict:
        """
        多股票并行回测测试

        Args:
            stock_type: 股票池类型
            strategy_name: 策略名称

        Returns:
            回测结果
        """
        if strategy_name is None:
            strategy_name = self.current_strategy

        codes = self.stock_pool.get_codes(stock_type)

        print("\n" + "=" * 60)
        print("多股票并行回测")
        print("=" * 60)
        print(f"  股票池: {stock_type}")
        print(f"  股票数量: {len(codes)}")
        print(f"  策略: {strategy_name}")

        result = self.backtest_stocks(codes, strategy_name)

        return result

    def optimize_strategy(self, codes: List[str] = None) -> Dict:
        """
        策略参数优化

        Args:
            codes: 股票代码列表

        Returns:
            最优参数
        """
        if codes is None:
            codes = self.stock_pool.get_codes('blue_chip')[:5]

        print("\n" + "=" * 60)
        print("策略参数优化")
        print("=" * 60)

        # 趋势策略参数扫描
        param_grid = {
            'fast_period': [5, 10, 15],
            'slow_period': [20, 30, 60]
        }

        results = []
        for fast in param_grid['fast_period']:
            for slow in param_grid['slow_period']:
                if fast >= slow:
                    continue

                strategy = TrendFollowingStrategy(fast, slow)
                result = self.backtest_engine.run_parallel_backtest(
                    strategy=strategy,
                    codes=codes,
                    show_progress=False
                )

                results.append({
                    'fast_period': fast,
                    'slow_period': slow,
                    'total_return': result.total_return,
                    'sharpe_ratio': result.sharpe_ratio,
                    'max_drawdown': result.max_drawdown,
                    'win_rate': result.win_rate
                })

                print(f"  MA({fast},{slow}): 收益={result.total_return:.2f}%, 夏普={result.sharpe_ratio:.2f}")

        # 排序
        results.sort(key=lambda x: x['sharpe_ratio'], reverse=True)

        print(f"\n最优参数:")
        best = results[0]
        print(f"  MA({best['fast_period']},{best['slow_period']})")
        print(f"  夏普比率: {best['sharpe_ratio']:.2f}")
        print(f"  收益率: {best['total_return']:.2f}%")

        return best

    def generate_report(self) -> str:
        """生成绩效报告"""
        print("\n" + "=" * 60)
        print("模拟盘绩效报告")
        print("=" * 60)

        # 获取当前状态
        quotes = fetch_realtime_quotes(self.stock_pool.get_codes('tradeable'))
        prices = {code: q.get('price', 0) for code, q in quotes.items() if q}

        account = self.paper_trader.get_account_summary(prices)
        positions = self.paper_trader.get_positions(prices)

        report = f"""
模拟盘绩效报告
生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

=== 账户概览 ===
初始资金: {account['initial_cash']:.2f}
当前现金: {account['cash']:.2f}
持仓市值: {account['market_value']:.2f}
总资产: {account['total_assets']:.2f}
总盈亏: {account['total_pnl']:.2f} ({account['total_pnl_pct']:.2f}%)

=== 持仓明细 ===
持仓数量: {len(positions)}
"""
        for p in positions:
            report += f"  {p.code} {p.name}: {p.quantity}股\n"
            report += f"    成本: {p.avg_cost:.2f}, 当前: {p.current_price:.2f}\n"
            report += f"    盈亏: {p.unrealized_pnl:.2f} ({p.unrealized_pnl_pct:.2f}%)\n"

        report += f"""
=== 交易统计 ===
成交次数: {account['order_count']}

=== 当前策略 ===
策略名称: {self.current_strategy}
最大持仓: {self.max_positions}
单只仓位: {self.position_size_pct*100}%
"""

        print(report)
        return report

    def save_state(self, path: str):
        """保存状态"""
        quotes = fetch_realtime_quotes(self.stock_pool.get_codes('tradeable'))
        prices = {code: q.get('price', 0) for code, q in quotes.items() if q}

        state = {
            'timestamp': datetime.now().isoformat(),
            'initial_cash': self.initial_cash,
            'current_strategy': self.current_strategy,
            'account': self.paper_trader.get_account_summary(prices),
            'positions': [p.to_dict() for p in self.paper_trader.get_positions(prices)],
            'trades': self.paper_trader.export_trade_history()
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

        print(f"状态已保存: {path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='模拟盘实操')
    parser.add_argument('--mode', '-m', default='select',
                        choices=['select', 'backtest', 'trade', 'optimize', 'report'],
                        help='运行模式')
    parser.add_argument('--cash', '-c', type=float, default=100000,
                        help='初始资金')
    parser.add_argument('--strategy', '-s', default='trend',
                        choices=['trend', 'macd', 'momentum', 'bollinger', 'multi'],
                        help='交易策略')
    parser.add_argument('--pool', '-p', default='blue_chip',
                        choices=['blue_chip', 'etf', 'tradeable', 'all'],
                        help='股票池')
    parser.add_argument('--top', '-t', type=int, default=10,
                        help='选股数量')
    parser.add_argument('--days', '-d', type=int, default=365,
                        help='回测天数')
    parser.add_argument('--save', default=None,
                        help='状态保存路径')

    args = parser.parse_args()

    # 创建运行器
    runner = SimTradingRunner(
        initial_cash=args.cash,
        save_path=args.save
    )
    runner.set_strategy(args.strategy)

    if args.mode == 'select':
        # 选股
        runner.select_stocks(
            method='trend',
            top_n=args.top,
            stock_type=args.pool
        )

    elif args.mode == 'backtest':
        # 并行回测
        runner.parallel_backtest_multi_stocks(
            stock_type=args.pool
        )

    elif args.mode == 'trade':
        # 交易周期
        codes = runner.stock_pool.get_codes(args.pool)
        runner.run_trading_cycle(codes)

    elif args.mode == 'optimize':
        # 策略优化
        codes = runner.stock_pool.get_codes('blue_chip')[:10]
        runner.optimize_strategy(codes)

    elif args.mode == 'report':
        # 生成报告
        runner.generate_report()


if __name__ == '__main__':
    main()
