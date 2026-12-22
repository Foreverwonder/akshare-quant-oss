"""
Phase 5: 实盘交易执行器 (Live Trading Executor)
连接并行回测引擎到实盘/模拟交易

功能:
1. 基于并行回测信号的自动交易执行
2. 多策略信号聚合与置信度评估
3. 自动交易调度器
4. 交易日志和绩效追踪
5. 与LiveCapitalManager/PaperTrader集成
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
import json
import os
import time

from backtests.parallel_backtest_engine import ParallelBacktestEngine
from strategy_framework import TrendFollowingStrategy, MultiFactorStrategy, BaseStrategy
from data.akshare_data import fetch_historical_data, fetch_realtime_quotes, fetch_stock_names, get_index_components
from live_trading import LiveCapitalManager
from paper_trading import PaperTrader, OrderSide, Signal as TradingSignal
from broker_implementations import BrokerAdapter
from core.utils.validators import validate_positive, validate_range


class TradingMode(Enum):
    """交易模式"""
    PAPER = "paper"      # 模拟交易
    LIVE = "live"        # 实盘（需券商接口）


@dataclass
class TradingSignal:
    """交易信号"""
    code: str
    name: str
    signal_type: str           # 'BUY' or 'SELL'
    source: str                 # 信号来源（策略名）
    confidence: float            # 置信度 0-100
    price: float               # 当前价格
    target_price: float         # 目标价格（限价单）
    quantity: int               # 建议数量
    reason: str                 # 信号原因
    timestamp: str
    priority: int = 0          # 优先级（数值越大优先级越高）

    def to_dict(self) -> Dict:
        return {
            'code': self.code,
            'name': self.name,
            'signal_type': self.signal_type,
            'source': self.source,
            'confidence': round(self.confidence, 2),
            'price': self.price,
            'target_price': self.target_price,
            'quantity': self.quantity,
            'reason': self.reason,
            'timestamp': self.timestamp,
            'priority': self.priority
        }


@dataclass
class TradeExecution:
    """交易执行记录"""
    order_id: str
    timestamp: str
    code: str
    name: str
    signal_type: str
    price: float
    quantity: int
    amount: float
    commission: float
    status: str                # 'pending', 'filled', 'cancelled', 'rejected'
    signal_confidence: float
    execution_time_ms: float


@dataclass
class DailyPerformance:
    """每日绩效"""
    date: str
    initial_value: float
    final_value: float
    day_return: float
    day_return_pct: float
    trades_count: int
    win_count: int
    loss_count: int
    win_rate: float
    largest_win: float
    largest_loss: float


class SignalAggregator:
    """
    多策略信号聚合器
    从多个策略收集信号，计算综合置信度
    """

    def __init__(self, min_confidence: float = 60.0):
        self.min_confidence = min_confidence
        self.signal_history: List[TradingSignal] = []

    def aggregate_signals(
        self,
        signals: List[TradingSignal]
    ) -> List[TradingSignal]:
        """
        聚合多个来源的信号
        - 合并同一股票的多个信号
        - 计算加权置信度
        - 按优先级排序
        """
        # 按股票分组
        code_signals: Dict[str, List[TradingSignal]] = {}
        for sig in signals:
            if sig.code not in code_signals:
                code_signals[sig.code] = []
            code_signals[sig.code].append(sig)

        # 聚合每只股票的信号
        aggregated = []
        for code, sigs in code_signals.items():
            # BUY信号聚合
            buy_sigs = [s for s in sigs if s.signal_type == 'BUY']
            sell_sigs = [s for s in sigs if s.signal_type == 'SELL']

            if buy_sigs:
                # 加权平均置信度
                total_weight = sum(s.confidence for s in buy_sigs)
                weighted_conf = sum(s.confidence * s.confidence for s in buy_sigs) / total_weight
                best_sig = max(buy_sigs, key=lambda x: x.confidence)

                aggregated.append(TradingSignal(
                    code=code,
                    name=best_sig.name,
                    signal_type='BUY',
                    source=' + '.join(set(s.source for s in buy_sigs)),
                    confidence=min(weighted_conf, 100),
                    price=best_sig.price,
                    target_price=best_sig.target_price,
                    quantity=best_sig.quantity,
                    reason=f"综合{len(buy_sigs)}个买入信号，置信度{weighted_conf:.1f}%",
                    timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    priority=len(buy_sigs)
                ))

            if sell_sigs:
                total_weight = sum(s.confidence for s in sell_sigs)
                weighted_conf = sum(s.confidence * s.confidence for s in sell_sigs) / total_weight
                best_sig = max(sell_sigs, key=lambda x: x.confidence)

                aggregated.append(TradingSignal(
                    code=code,
                    name=best_sig.name,
                    signal_type='SELL',
                    source=' + '.join(set(s.source for s in sell_sigs)),
                    confidence=min(weighted_conf, 100),
                    price=best_sig.price,
                    target_price=best_sig.target_price,
                    quantity=best_sig.quantity,
                    reason=f"综合{len(sell_sigs)}个卖出信号，置信度{weighted_conf:.1f}%",
                    timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    priority=len(sell_sigs)
                ))

        # 过滤低置信度信号
        filtered = [s for s in aggregated if s.confidence >= self.min_confidence]

        # 按优先级排序
        filtered.sort(key=lambda x: (x.priority, x.confidence), reverse=True)

        self.signal_history.extend(filtered)
        return filtered

    def get_active_signals(self) -> List[TradingSignal]:
        """获取活跃信号（最近1小时内）"""
        cutoff = datetime.now() - timedelta(hours=1)
        cutoff_str = cutoff.strftime('%Y-%m-%d %H:%M:%S')

        active = [s for s in self.signal_history if s.timestamp >= cutoff_str]

        # 去重：同一股票同一方向只保留最新
        seen = {}
        for sig in active:
            key = (sig.code, sig.signal_type)
            if key not in seen or sig.confidence > seen[key].confidence:
                seen[key] = sig

        return list(seen.values())


class TradingExecutor:
    """
    交易执行器
    连接回测引擎和实盘交易系统

    支持两种模式:
    - PAPER: 模拟交易，使用PaperTrader
    - LIVE: 实盘交易，通过BrokerAdapter连接真实券商
    """

    def __init__(
        self,
        initial_cash: float = 100000.0,
        mode: TradingMode = TradingMode.PAPER,
        save_path: str = None,
        broker=None,
        min_confidence_threshold: float = 0.30
    ):
        # 输入验证
        validate_positive(initial_cash, "initial_cash")
        validate_range(min_confidence_threshold, 0.0, 1.0, "min_confidence_threshold")

        self.initial_cash = initial_cash
        self.mode = mode
        self.min_confidence_threshold = min_confidence_threshold

        # Broker适配器（用于实盘）
        self.broker = broker

        # 交易系统
        if mode == TradingMode.PAPER:
            self.trader = PaperTrader(
                initial_cash=initial_cash,
                save_path=save_path
            )
        else:
            # 实盘模式：优先使用传入的broker，否则创建模拟broker
            if broker is not None:
                self.capital_manager = LiveCapitalManager(
                    initial_cash=initial_cash
                )
                self.broker_adapter = BrokerAdapter(broker)
            else:
                # 无broker时降级为模拟交易
                print(f"[WARNING] LIVE模式但未提供broker，降级为PAPER模式")
                self.mode = TradingMode.PAPER
                self.trader = PaperTrader(
                    initial_cash=initial_cash,
                    save_path=save_path
                )

        # 始终创建LiveCapitalManager用于置信度加权仓位计算（两种模式都需要）
        self.capital_manager = LiveCapitalManager(
            initial_cash=initial_cash
        )

        # 并行回测引擎
        self.backtest_engine = ParallelBacktestEngine(initial_cash=initial_cash)

        # 信号聚合器
        self.signal_aggregator = SignalAggregator(min_confidence=50.0)

        # 交易执行记录
        self.executions: List[TradeExecution] = []

        # 绩效记录
        self.performance_history: List[DailyPerformance] = []

        # 保存路径
        self.save_path = save_path or os.path.join(
            os.path.dirname(__file__),
            'trading_state.json'
        )

    def scan_opportunities(
        self,
        codes: List[str],
        strategies: List[BaseStrategy] = None,
        min_confidence: float = 50.0
    ) -> List[TradingSignal]:
        """
        扫描交易机会
        1. 并行回测多只股票
        2. 从回测结果中提取交易信号
        3. 聚合多策略信号
        """
        if strategies is None:
            strategies = [
                TrendFollowingStrategy(5, 20),
                TrendFollowingStrategy(10, 60),
                MultiFactorStrategy()
            ]

        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 扫描 {len(codes)} 只股票交易机会...")

        # 获取实时价格
        quotes = fetch_realtime_quotes(codes)
        names = fetch_stock_names(codes)

        all_signals = []

        for strategy in strategies:
            print(f"  分析策略: {strategy.name}")
            result = self.backtest_engine.run_parallel_backtest(
                strategy, codes, show_progress=False
            )

            # 从回测结果生成信号
            if result.trades:
                # 分析最近的交易
                recent_trades = result.trades[-5:] if len(result.trades) > 5 else result.trades

                for trade in recent_trades:
                    if trade.action == 'BUY':
                        # 买入信号
                        price = quotes.get(trade.code, {}).get('price', trade.price)
                        confidence = self._calculate_signal_confidence(result, trade.code, 'BUY')

                        if confidence >= min_confidence:
                            all_signals.append(TradingSignal(
                                code=trade.code,
                                name=names.get(trade.code, trade.code),
                                signal_type='BUY',
                                source=strategy.name,
                                confidence=confidence,
                                price=price,
                                target_price=price * 1.01,  # 略高于现价
                                quantity=int(self.initial_cash * 0.1 / price / 100) * 100,
                                reason=f"回测信号: {strategy.name}, 历史胜率{result.win_rate:.1f}%",
                                timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                                priority=1
                            ))

                    elif trade.action == 'SELL':
                        # 卖出信号
                        price = quotes.get(trade.code, {}).get('price', trade.price)
                        confidence = self._calculate_signal_confidence(result, trade.code, 'SELL')

                        if confidence >= min_confidence:
                            all_signals.append(TradingSignal(
                                code=trade.code,
                                name=names.get(trade.code, trade.code),
                                signal_type='SELL',
                                source=strategy.name,
                                confidence=confidence,
                                price=price,
                                target_price=price * 0.99,  # 略低于现价
                                quantity=0,  # 卖出全部
                                reason=f"回测信号: {strategy.name}, 盈亏¥{trade.pnl:.2f}",
                                timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                                priority=1
                            ))

        # 聚合信号
        aggregated = self.signal_aggregator.aggregate_signals(all_signals)

        print(f"  生成 {len(aggregated)} 个有效信号")
        for sig in aggregated[:5]:
            print(f"    {sig.signal_type} {sig.code} {sig.name}: 置信度{sig.confidence:.1f}%")

        return aggregated

    def _calculate_signal_confidence(
        self,
        result,
        code: str,
        signal_type: str
    ) -> float:
        """计算信号置信度"""
        # 基于策略表现计算置信度
        base_conf = 50.0

        # 夏普比率加成
        if result.sharpe_ratio > 1:
            base_conf += min(result.sharpe_ratio * 10, 20)
        elif result.sharpe_ratio < 0:
            base_conf += max(result.sharpe_ratio * 10, -20)

        # 胜率加成
        base_conf += (result.win_rate - 50) * 0.3

        # 最大回撤惩罚
        if result.max_drawdown > 20:
            base_conf -= (result.max_drawdown - 20) * 0.5

        return max(0, min(100, base_conf))

    def execute_signals(
        self,
        signals: List[TradingSignal],
        dry_run: bool = True
    ) -> List[TradeExecution]:
        """
        执行交易信号

        Args:
            signals: 信号列表
            dry_run: 是否仅模拟执行（不真实下单）
        """
        executions = []

        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 执行 {len(signals)} 个信号 (dry_run={dry_run}, mode={self.mode.value})...")

        for sig in signals:
            # ========== 置信度加权仓位计算 ==========
            # 将信号置信度(0-100)转换为(0.0-1.0)供LiveCapitalManager使用
            confidence_norm = sig.confidence / 100.0
            effective_shares = sig.quantity  # 默认使用信号原始数量
            effective_pct = 0.0

            if sig.signal_type == 'BUY':
                # 使用LiveCapitalManager计算置信度加权的建议仓位
                calc_shares, effective_pct, reason = self.capital_manager.calculate_confidence_position(
                    price=sig.price,
                    confidence=confidence_norm,
                    min_confidence=self.min_confidence_threshold
                )
                if calc_shares > 0:
                    effective_shares = calc_shares
                    sig.reason = f"{sig.reason} | {reason}"
                else:
                    # 置信度过低，跳过此信号
                    print(f"  [SKIP] {sig.code} {sig.name}: {reason} (置信度{sig.confidence:.1f}%)")
                    continue

            # ========== 风险控制检查 ==========
            if sig.signal_type == 'BUY':
                # 获取账户信息检查资金
                if not dry_run:
                    account = self.broker.get_account_info() if self.broker else None
                    if account and sig.price * effective_shares > account.cash:
                        print(f"  [SKIP] {sig.code} {sig.name}: 资金不足 (需要¥{sig.price * effective_shares:,.0f}, 可用¥{account.cash:,.0f})")
                        continue

                # 执行买入
                if self.mode == TradingMode.PAPER:
                    ok, msg = self.trader.place_order(
                        sig.code,
                        OrderSide.BUY,
                        effective_shares,
                        sig.price
                    )
                else:
                    # 实盘模式：使用broker
                    if self.broker:
                        result = self.broker.place_order(
                            code=sig.code,
                            side='buy',
                            price=sig.price,
                            shares=effective_shares
                        )
                        ok = type('obj', (object,), {'order_id': result.get('order_id', 'N/A')})()
                        msg = result.get('message', '')
                    else:
                        continue

                executions.append(TradeExecution(
                    order_id=ok.order_id if hasattr(ok, 'order_id') else 'N/A',
                    timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    code=sig.code,
                    name=sig.name,
                    signal_type=sig.signal_type,
                    price=sig.price,
                    quantity=effective_shares,
                    amount=sig.price * effective_shares,
                    commission=0.0,
                    status='dry_run' if dry_run else msg,
                    signal_confidence=sig.confidence,
                    execution_time_ms=0.0
                ))

                status = "Dry Run" if dry_run else msg
                pct_str = f", 有效仓位{effective_pct:.1%}" if effective_pct > 0 else ""
                print(f"  {'[Dry Run]' if dry_run else '[LIVE]'} BUY {sig.code} {sig.name}: {effective_shares}@{sig.price}{pct_str} -> {status}")

            elif sig.signal_type == 'SELL':
                # 置信度过低的SELL信号也应跳过，保持与BUY信号一致的过滤逻辑
                if sig.confidence < self.min_confidence_threshold * 100:
                    print(f"  [SKIP] {sig.code} {sig.name}: SELL信号置信度{sig.confidence:.1f}%低于阈值{self.min_confidence_threshold:.1%}")
                    continue

                # 获取持仓数量
                if self.mode == TradingMode.PAPER:
                    positions = self.trader.get_positions()
                else:
                    positions = self.broker.get_positions() if self.broker else []

                pos = next((p for p in positions if p.code == sig.code), None)

                if pos:
                    if self.mode == TradingMode.PAPER:
                        ok, msg, pnl = self.trader.execute_sell(
                            sig.code,
                            sig.price,
                            pos.quantity
                        )
                    else:
                        # 实盘模式：使用broker
                        if self.broker:
                            result = self.broker.place_order(
                                code=sig.code,
                                side='sell',
                                price=sig.price,
                                shares=min(sig.quantity, pos.available_shares) if hasattr(pos, 'available_shares') else sig.quantity
                            )
                            ok = type('obj', (object,), {'order_id': result.get('order_id', 'N/A')})()
                            msg = result.get('message', '')
                            pnl = 0.0
                        else:
                            continue

                    executions.append(TradeExecution(
                        order_id=ok.order_id if hasattr(ok, 'order_id') else 'N/A',
                        timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        code=sig.code,
                        name=sig.name,
                        signal_type=sig.signal_type,
                        price=sig.price,
                        quantity=pos.quantity,
                        amount=sig.price * pos.quantity,
                        commission=0.0,
                        status='dry_run' if dry_run else msg,
                        signal_confidence=sig.confidence,
                        execution_time_ms=0.0
                    ))

                    status = "Dry Run" if dry_run else msg
                    print(f"  {'[Dry Run]' if dry_run else '[LIVE]'} SELL {sig.code} {sig.name}: {pos.quantity}@{sig.price} -> {status}")
                else:
                    print(f"  [Skip] {sig.code} {sig.name}: 无持仓可卖")

        self.executions.extend(executions)
        return executions

    def get_account_status(self) -> Dict:
        """获取账户状态"""
        if self.mode == TradingMode.PAPER:
            prices = {}
            if hasattr(self, 'trader') and hasattr(self.trader, 'positions'):
                quotes = fetch_realtime_quotes(list(self.trader.positions.keys()))
                for code, quote in quotes.items():
                    prices[code] = quote.get('price', 0)
            summary = self.trader.get_account_summary(prices) if hasattr(self, 'trader') else {}

            return {
                'mode': self.mode.value,
                'account': summary,
                'positions_count': len(self.trader.positions) if hasattr(self, 'trader') else 0,
                'pending_orders': len(self.trader.pending_orders) if hasattr(self, 'trader') else 0,
                'filled_orders': len(self.trader.filled_orders) if hasattr(self, 'trader') else 0,
                'signal_history_count': len(self.signal_aggregator.signal_history),
                'executions_today': len([e for e in self.executions
                                         if e.timestamp.startswith(datetime.now().strftime('%Y-%m-%d'))])
            }
        else:
            # 实盘模式
            if self.broker:
                account = self.broker.get_account_info()
                positions = self.broker.get_positions()
                return {
                    'mode': self.mode.value,
                    'account': {
                        'cash': account.cash,
                        'total_assets': account.total_assets,
                        'market_value': account.market_value,
                        'total_pnl': account.total_pnl,
                        'total_pnl_pct': account.total_pnl_pct
                    },
                    'positions_count': len(positions),
                    'pending_orders': len([o for o in self.broker.get_orders() if o.status == 'submitted']),
                    'filled_orders': len([o for o in self.broker.get_orders() if o.status == 'filled']),
                    'signal_history_count': len(self.signal_aggregator.signal_history),
                    'executions_today': len([e for e in self.executions
                                             if e.timestamp.startswith(datetime.now().strftime('%Y-%m-%d'))])
                }
            else:
                return {
                    'mode': self.mode.value,
                    'account': {},
                    'positions_count': 0,
                    'pending_orders': 0,
                    'filled_orders': 0,
                    'signal_history_count': len(self.signal_aggregator.signal_history),
                    'executions_today': 0
                }

    def run_trading_cycle(
        self,
        codes: List[str] = None,
        strategies: List[BaseStrategy] = None,
        dry_run: bool = True
    ) -> Dict:
        """
        运行完整交易周期
        1. 扫描机会
        2. 聚合信号
        3. 执行交易
        4. 返回状态
        """
        if codes is None:
            codes = get_index_components()[:10]

        print("\n" + "=" * 60)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] 交易周期开始")
        print("=" * 60)

        # Step 1: 扫描机会
        signals = self.scan_opportunities(codes, strategies)

        # Step 2: 执行信号
        executions = self.execute_signals(signals, dry_run=dry_run)

        # Step 3: 获取状态
        status = self.get_account_status()

        # 汇总
        print("\n" + "-" * 40)
        print(f"交易周期完成:")
        print(f"  模式: {'模拟' if self.mode == TradingMode.PAPER else '实盘'}")
        print(f"  信号数: {len(signals)}")
        print(f"  执行数: {len(executions)}")
        print(f"  总资产: ¥{status['account']['total_assets']:,.2f}")
        print(f"  持仓数: {status['positions_count']}")
        print(f"  累计收益: ¥{status['account']['total_pnl']:,.2f} ({status['account']['total_pnl_pct']:.2f}%)")

        return {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'signals': [s.to_dict() for s in signals],
            'executions': [e.__dict__ for e in executions],
            'account_status': status
        }


class TradingScheduler:
    """
    自动交易调度器
    按计划执行交易任务
    """

    def __init__(self, executor: TradingExecutor):
        self.executor = executor
        self.running = False
        self.scheduled_tasks: Dict[str, Dict] = {}
        self.last_run: Dict[str, str] = {}

    def add_task(
        self,
        task_id: str,
        task_type: str,         # 'scan', 'execute', 'both'
        schedule: str,           # 'daily', 'hourly', 'manual'
        hour: int = 9,          # 每日执行的小时（收盘后）
        codes: List[str] = None
    ):
        """添加调度任务"""
        self.scheduled_tasks[task_id] = {
            'type': task_type,
            'schedule': schedule,
            'hour': hour,
            'codes': codes,
            'enabled': True
        }
        print(f"调度任务已添加: {task_id} ({schedule})")

    def should_run(self, task_id: str) -> bool:
        """检查任务是否应该运行"""
        if task_id not in self.scheduled_tasks:
            return False

        task = self.scheduled_tasks[task_id]
        if not task['enabled']:
            return False

        now = datetime.now()

        # 获取上次执行时间
        last = self.last_run.get(task_id, '1970-01-01')

        if task['schedule'] == 'daily':
            # 每天只在指定小时执行一次
            if now.hour == task['hour'] and not last.startswith(now.strftime('%Y-%m-%d')):
                return True

        elif task['schedule'] == 'hourly':
            # 每小时执行一次
            last_dt = datetime.strptime(last, '%Y-%m-%d %H:%M:%S')
            if (now - last_dt).total_seconds() >= 3600:
                return True

        return False

    def run_scheduled_tasks(self):
        """运行所有到期的调度任务"""
        for task_id in list(self.scheduled_tasks.keys()):
            if self.should_run(task_id):
                print(f"\n执行调度任务: {task_id}")

                task = self.scheduled_tasks[task_id]
                codes = task['codes']

                if task['type'] in ['scan', 'both']:
                    self.executor.scan_opportunities(codes)

                if task['type'] in ['execute', 'both']:
                    signals = self.executor.signal_aggregator.get_active_signals()
                    self.executor.execute_signals(signals, dry_run=True)

                self.last_run[task_id] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    def start(self, interval_seconds: int = 300):
        """启动调度器"""
        self.running = True
        print(f"调度器已启动 (检查间隔: {interval_seconds}秒)")

        try:
            while self.running:
                self.run_scheduled_tasks()
                time.sleep(interval_seconds)
        except KeyboardInterrupt:
            self.stop()

    def stop(self):
        """停止调度器"""
        self.running = False
        print("调度器已停止")


def demo():
    """演示"""
    print("\n" + "=" * 60)
    print("Phase 5: 实盘交易执行器演示")
    print("=" * 60)

    # 创建执行器
    executor = TradingExecutor(
        initial_cash=100000,
        mode=TradingMode.PAPER
    )

    # 测试股票
    codes = ['600519', '000858', '601318', '000333', '600036']

    # 运行交易周期
    result = executor.run_trading_cycle(codes, dry_run=True)

    # 账户状态
    status = executor.get_account_status()
    print(f"\n账户状态:")
    print(f"  总资产: ¥{status['account']['total_assets']:,.2f}")
    print(f"  持仓数: {status['positions_count']}")

    return result


if __name__ == '__main__':
    demo()