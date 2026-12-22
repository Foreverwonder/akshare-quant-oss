"""
模拟交易模块 (Paper Trading)
支持实时模拟交易、风控集成、信号提醒
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import pandas as pd
import numpy as np
import json
import os

from strategy_framework import (
    BaseStrategy, MACDStrategy, MomentumStrategy,
    BollingerBandsStrategy, TrendFollowingStrategy,
    RiskManager, StockData
)
from data.akshare_data import fetch_historical_data, fetch_realtime_quotes, fetch_stock_names


class OrderStatus(Enum):
    """订单状态"""
    PENDING = "pending"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class OrderSide(Enum):
    """订单方向"""
    BUY = "buy"
    SELL = "sell"


@dataclass
class Order:
    """订单"""
    order_id: str
    timestamp: str
    code: str
    side: OrderSide
    price: float
    quantity: int
    status: OrderStatus = OrderStatus.PENDING
    filled_price: float = 0.0
    filled_time: str = None
    reason: str = ""

    def to_dict(self) -> Dict:
        return {
            'order_id': self.order_id,
            'timestamp': self.timestamp,
            'code': self.code,
            'side': self.side.value,
            'price': self.price,
            'quantity': self.quantity,
            'status': self.status.value,
            'filled_price': self.filled_price,
            'filled_time': self.filled_time,
            'reason': self.reason
        }


@dataclass
class Position:
    """持仓"""
    code: str
    name: str
    quantity: int
    avg_cost: float
    current_price: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float

    def to_dict(self) -> Dict:
        return {
            'code': self.code,
            'name': self.name,
            'quantity': self.quantity,
            'avg_cost': round(self.avg_cost, 2),
            'current_price': round(self.current_price, 2),
            'market_value': round(self.market_value, 2),
            'unrealized_pnl': round(self.unrealized_pnl, 2),
            'unrealized_pnl_pct': round(self.unrealized_pnl_pct, 2)
        }


@dataclass
class Trade:
    """成交记录"""
    trade_id: str
    timestamp: str
    order_id: str
    code: str
    name: str
    side: OrderSide
    price: float
    quantity: int
    amount: float
    commission: float

    def to_dict(self) -> Dict:
        return {
            'trade_id': self.trade_id,
            'timestamp': self.timestamp,
            'order_id': self.order_id,
            'code': self.code,
            'name': self.name,
            'side': self.side.value,
            'price': self.price,
            'quantity': self.quantity,
            'amount': round(self.amount, 2),
            'commission': round(self.commission, 2)
        }


@dataclass
class Signal:
    """交易信号"""
    code: str
    name: str
    signal_type: str  # 'BUY' or 'SELL'
    strategy: str
    price: float
    strength: float  # 0-100
    timestamp: str
    reason: str = ""

    def to_dict(self) -> Dict:
        return {
            'code': self.code,
            'name': self.name,
            'signal_type': self.signal_type,
            'strategy': self.strategy,
            'price': self.price,
            'strength': round(self.strength, 2),
            'timestamp': self.timestamp,
            'reason': self.reason
        }


class JournalRotation:
    """
    交易日志轮转管理器
    防止 trading_journal.json 文件无限增长
    
    功能:
    1. 保留最近N个交易日的快照
    2. 归档旧日志到带时间戳的文件
    3. 自动清理过旧的归档日志
    """
    
    def __init__(
        self,
        journal_path: str,
        max_days: int = 30,
        archive_dir: str = None
    ):
        self.journal_path = journal_path
        self.max_days = max_days
        self.archive_dir = archive_dir or os.path.join(
            os.path.dirname(journal_path),
            'journal_archive'
        )
        os.makedirs(self.archive_dir, exist_ok=True)
    
    def should_rotate(self, state: Dict) -> bool:
        """检查是否需要轮转日志"""
        if not os.path.exists(self.journal_path):
            return False
        
        # 检查文件大小
        file_size = os.path.getsize(self.journal_path)
        max_size = 10 * 1024 * 1024  # 10MB
        
        if file_size > max_size:
            return True
        
        # 检查快照数量（如果超过 max_days * 2 则需要）
        snapshots = state.get('snapshots', [])
        trades = state.get('trades', [])
        
        if len(snapshots) > self.max_days * 2 or len(trades) > self.max_days * 5:
            return True
        
        return False
    
    def rotate(self, state: Dict) -> bool:
        """
        执行日志轮转
        1. 备份当前日志到归档目录
        2. 清理过旧的快照和交易记录
        3. 返回清理后的状态
        """
        if not os.path.exists(self.journal_path):
            return False
        
        try:
            # 1. 归档当前日志
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            archive_path = os.path.join(
                self.archive_dir,
                f'journal_{timestamp}.json'
            )
            
            with open(self.journal_path, 'r', encoding='utf-8') as f:
                archived_content = f.read()
            
            with open(archive_path, 'w', encoding='utf-8') as f:
                f.write(archived_content)
            
            # 2. 清理过旧数据
            cutoff_date = datetime.now() - timedelta(days=self.max_days)
            cutoff_str = cutoff_date.strftime('%Y-%m-%d %H:%M:%S')
            
            # 过滤快照
            cleaned_snapshots = [
                s for s in state.get('snapshots', [])
                if s.get('timestamp', '') >= cutoff_str
            ]
            
            # 过滤交易
            cleaned_trades = [
                t for t in state.get('trades', [])
                if t.get('timestamp', '') >= cutoff_str
            ]
            
            # 3. 更新状态
            state['snapshots'] = cleaned_snapshots
            state['trades'] = cleaned_trades
            
            # 4. 清理旧归档文件（保留最近30个）
            self._cleanup_old_archives()
            
            return True
            
        except Exception:
            return False
    
    def _cleanup_old_archives(self):
        """清理过旧的归档文件，保留最近30个"""
        try:
            archives = []
            for f in os.listdir(self.archive_dir):
                if f.startswith('journal_') and f.endswith('.json'):
                    full_path = os.path.join(self.archive_dir, f)
                    archives.append((full_path, os.path.getctime(full_path)))
            
            # 按时间排序
            archives.sort(key=lambda x: x[1], reverse=True)
            
            # 删除超过30个的旧归档
            for path, _ in archives[30:]:
                try:
                    os.remove(path)
                except Exception:
                    pass
                    
        except Exception:
            pass


class PaperTrader:
    """
    模拟交易执行器

    功能:
    - 订单管理 (下单/成交/撤销)
    - 持仓追踪
    - 风险检查 (止损/止盈/仓位限制)
    - 交易成本计算 (佣金+印花税)
    - 历史记录保存
    """

    def __init__(
        self,
        initial_cash: float = 100000.0,
        commission_rate: float = 0.0003,
        stamp_tax: float = 0.001,
        save_path: str = None
    ):
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.commission_rate = commission_rate
        self.stamp_tax = stamp_tax

        # 持仓
        self.positions: Dict[str, Dict] = {}  # code -> {quantity, avg_cost, ...}

        # 订单和成交
        self.pending_orders: List[Order] = []
        self.filled_orders: List[Order] = []
        self.trades: List[Trade] = []

        # 信号
        self.active_signals: List[Signal] = []
        self.signal_history: List[Signal] = []

        # 风控
        self.risk_manager = RiskManager()

        # 保存路径
        self.save_path = save_path
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # 日志轮转管理器
        self.journal_rotation = None
        if save_path:
            self.journal_rotation = JournalRotation(
                journal_path=save_path,
                max_days=30
            )
        
        # 订单计数器
        self.order_counter = 0

    def _generate_order_id(self) -> str:
        """生成订单ID"""
        self.order_counter += 1
        return f"ORD{datetime.now().strftime('%Y%m%d%H%M%S')}{self.order_counter:04d}"

    def _generate_trade_id(self) -> str:
        """生成成交ID"""
        return f"TRD{datetime.now().strftime('%Y%m%d%H%M%S')}{len(self.trades):04d}"

    def get_quote(self, code: str) -> Optional[Dict]:
        """获取最新报价"""
        quotes = fetch_realtime_quotes([code])
        return quotes.get(code)

    def get_positions(self, prices: Dict[str, float] = None) -> List[Position]:
        """获取当前持仓列表"""
        positions = []
        names = fetch_stock_names(list(self.positions.keys()))

        for code, pos in self.positions.items():
            current_price = prices.get(code, pos['avg_cost']) if prices else pos['avg_cost']
            market_value = pos['quantity'] * current_price
            cost = pos['quantity'] * pos['avg_cost']
            pnl = market_value - cost
            pnl_pct = pnl / cost * 100 if cost > 0 else 0

            positions.append(Position(
                code=code,
                name=names.get(code, code),
                quantity=pos['quantity'],
                avg_cost=pos['avg_cost'],
                current_price=current_price,
                market_value=market_value,
                unrealized_pnl=pnl,
                unrealized_pnl_pct=pnl_pct
            ))

        return positions

    def get_account_summary(self, prices: Dict[str, float] = None) -> Dict:
        """获取账户摘要"""
        positions = self.get_positions(prices)
        total_market_value = sum(p.market_value for p in positions)
        total_pnl = sum(p.unrealized_pnl for p in positions)

        return {
            'cash': round(self.cash, 2),
            'market_value': round(total_market_value, 2),
            'total_assets': round(self.cash + total_market_value, 2),
            'initial_cash': self.initial_cash,
            'total_pnl': round(total_pnl, 2),
            'total_pnl_pct': round((total_pnl / self.initial_cash) * 100, 2),
            'position_count': len(self.positions),
            'order_count': len(self.filled_orders),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

    def check_risk(self, code: str, side: OrderSide, quantity: int, price: float) -> Tuple[bool, str]:
        """
        风控检查
        返回: (通过, 原因)
        """
        total_assets = self.cash + sum(
            pos['quantity'] * price for pos in self.positions.values()
        )

        if side == OrderSide.BUY:
            # 检查资金
            cost = quantity * price * (1 + self.commission_rate + self.stamp_tax)
            if cost > self.cash:
                return False, f"资金不足: 需要{cost:.2f}, 可用{self.cash:.2f}"

            # 检查单只仓位
            new_position_value = quantity * price
            position_pct = new_position_value / total_assets
            if position_pct > 0.3:  # 单只不超过30%
                return False, f"单只仓位超限: {position_pct:.1%} > 30%"

            # 检查总仓位
            total_position_value = sum(
                pos['quantity'] * price for pos in self.positions.values()
            ) + new_position_value
            total_pct = total_position_value / total_assets
            if total_pct > 0.9:  # 总仓位不超过90%
                return False, f"总仓位超限: {total_pct:.1%} > 90%"

            # 检查止损
            if code in self.positions:
                pos = self.positions[code]
                entry_price = pos['avg_cost']
                stop_loss_price = entry_price * (1 - self.risk_manager.stop_loss_pct)
                if price <= stop_loss_price:
                    return False, f"价格触发止损: 当前价{price} <= 止损价{stop_loss_price:.2f}"

        else:  # SELL
            if code not in self.positions:
                return False, "无持仓"

            if self.positions[code]['quantity'] < quantity:
                return False, f"持仓不足: 持有{self.positions[code]['quantity']}, 卖出{quantity}"

        return True, "通过"

    def place_order(
        self,
        code: str,
        side: OrderSide,
        quantity: int,
        price: float = None,
        order_type: str = "limit"  # limit or market
    ) -> Order:
        """
        下单
        """
        order_id = self._generate_order_id()
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        # 获取价格
        if price is None:
            quote = self.get_quote(code)
            if quote:
                price = quote.get('price', 0)
            else:
                return Order(
                    order_id=order_id,
                    timestamp=timestamp,
                    code=code,
                    side=side,
                    price=0,
                    quantity=quantity,
                    status=OrderStatus.REJECTED,
                    reason="无法获取价格"
                )

        # 风控检查
        check_passed, reason = self.check_risk(code, side, quantity, price)
        if not check_passed:
            return Order(
                order_id=order_id,
                timestamp=timestamp,
                code=code,
                side=side,
                price=price,
                quantity=quantity,
                status=OrderStatus.REJECTED,
                reason=reason
            )

        # 市价单立即成交
        if order_type == "market":
            return self._fill_order(Order(
                order_id=order_id,
                timestamp=timestamp,
                code=code,
                side=side,
                price=price,
                quantity=quantity,
                status=OrderStatus.PENDING
            ))

        # 挂单
        order = Order(
            order_id=order_id,
            timestamp=timestamp,
            code=code,
            side=side,
            price=price,
            quantity=quantity,
            status=OrderStatus.PENDING
        )
        self.pending_orders.append(order)
        return order

    def _fill_order(self, order: Order) -> Order:
        """成交订单"""
        names = fetch_stock_names([order.code])
        name = names.get(order.code, order.code)

        # 计算成本
        amount = order.quantity * order.price
        commission = amount * self.commission_rate
        if order.side == OrderSide.SELL:
            commission += amount * self.stamp_tax

        if order.side == OrderSide.BUY:
            total_cost = amount + commission
            if total_cost > self.cash:
                order.status = OrderStatus.REJECTED
                order.reason = "资金不足"
                return order

            self.cash -= total_cost

            # 更新持仓
            if order.code in self.positions:
                pos = self.positions[order.code]
                total_quantity = pos['quantity'] + order.quantity
                total_cost_basis = pos['quantity'] * pos['avg_cost'] + amount
                pos['avg_cost'] = total_cost_basis / total_quantity
                pos['quantity'] = total_quantity
            else:
                self.positions[order.code] = {
                    'quantity': order.quantity,
                    'avg_cost': order.price,
                    'name': name,
                    'entry_date': datetime.now().strftime('%Y-%m-%d')
                }

        else:  # SELL
            net_revenue = amount - commission
            self.cash += net_revenue

            # 更新持仓
            if order.code in self.positions:
                pos = self.positions[order.code]
                pos['quantity'] -= order.quantity
                if pos['quantity'] <= 0:
                    del self.positions[order.code]

        # 成交
        order.status = OrderStatus.FILLED
        order.filled_price = order.price
        order.filled_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        self.filled_orders.append(order)
        self.pending_orders = [o for o in self.pending_orders if o.order_id != order.order_id]

        # 记录成交
        trade = Trade(
            trade_id=self._generate_trade_id(),
            timestamp=order.filled_time,
            order_id=order.order_id,
            code=order.code,
            name=name,
            side=order.side,
            price=order.price,
            quantity=order.quantity,
            amount=amount,
            commission=commission
        )
        self.trades.append(trade)

        # 保存
        self._save_state()

        return order

    def cancel_order(self, order_id: str) -> bool:
        """撤销订单"""
        for order in self.pending_orders:
            if order.order_id == order_id:
                order.status = OrderStatus.CANCELLED
                self.pending_orders.remove(order)
                return True
        return False

    def check_stop_loss_take_profit(self, prices: Dict[str, float]) -> List[Signal]:
        """
        检查止损/止盈信号
        """
        signals = []

        for code, pos in list(self.positions.items()):
            if code not in prices:
                continue

            current_price = prices[code]
            entry_price = pos['avg_cost']
            quantity = pos['quantity']

            # 止损检查
            stop_loss_price = entry_price * (1 - self.risk_manager.stop_loss_pct)
            if current_price <= stop_loss_price:
                signals.append(Signal(
                    code=code,
                    name=pos.get('name', code),
                    signal_type='SELL',
                    strategy='RiskManager',
                    price=current_price,
                    strength=100,
                    timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    reason=f"触发止损: {current_price:.2f} <= {stop_loss_price:.2f}"
                ))

            # 止盈检查
            take_profit_price = entry_price * (1 + self.risk_manager.take_profit_pct)
            if current_price >= take_profit_price:
                signals.append(Signal(
                    code=code,
                    name=pos.get('name', code),
                    signal_type='SELL',
                    strategy='RiskManager',
                    price=current_price,
                    strength=80,
                    timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    reason=f"触发止盈: {current_price:.2f} >= {take_profit_price:.2f}"
                ))

            # 移动止损检查
            peak_price = pos.get('peak_price', entry_price)
            trailing_stop_price = peak_price * (1 - self.risk_manager.trailing_stop_pct)
            if current_price <= trailing_stop_price and current_price > entry_price:
                signals.append(Signal(
                    code=code,
                    name=pos.get('name', code),
                    signal_type='SELL',
                    strategy='TrailingStop',
                    price=current_price,
                    strength=90,
                    timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    reason=f"触发移动止损: {current_price:.2f} <= {trailing_stop_price:.2f}"
                ))

        return signals

    def generate_signals(
        self,
        codes: List[str],
        strategy: BaseStrategy = None
    ) -> List[Signal]:
        """
        生成交易信号
        """
        if strategy is None:
            strategy = TrendFollowingStrategy(5, 20)

        signals = []
        names = fetch_stock_names(codes)

        for code in codes:
            df = fetch_historical_data(code, days=100)
            if df is None or len(df) < 30:
                continue

            # 获取最新价格
            quote = self.get_quote(code)
            current_price = quote.get('price', df['close'].iloc[-1]) if quote else df['close'].iloc[-1]

            # 生成信号
            signal_list = strategy.generate_signals(code, df)
            if signal_list:
                sig = signal_list[0]
                if sig in ['BUY', 'SELL']:
                    # 计算信号强度
                    strength = self._calculate_signal_strength(strategy, df, sig)

                    signals.append(Signal(
                        code=code,
                        name=names.get(code, code),
                        signal_type=sig,
                        strategy=strategy.name,
                        price=current_price,
                        strength=strength,
                        timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    ))

        # 更新信号历史
        self.active_signals = signals
        self.signal_history.extend(signals)

        return signals

    def _calculate_signal_strength(
        self,
        strategy: BaseStrategy,
        df: pd.DataFrame,
        signal_type: str
    ) -> float:
        """计算信号强度"""
        close = df['close']

        if isinstance(strategy, TrendFollowingStrategy):
            ma5 = close.rolling(5).mean().iloc[-1]
            ma20 = close.rolling(20).mean().iloc[-1]
            strength = abs(ma5 / ma20 - 1) * 100
            return min(strength * 10, 100)

        elif isinstance(strategy, MACDStrategy):
            ema_fast = close.ewm(span=12, adjust=False).mean()
            ema_slow = close.ewm(span=26, adjust=False).mean()
            macd = ema_fast - ema_slow
            signal = macd.ewm(span=9, adjust=False).mean()
            hist = macd - signal
            strength = abs(hist.iloc[-1]) / abs(macd.iloc[-1]) * 100 if macd.iloc[-1] != 0 else 50
            return min(strength, 100)

        elif isinstance(strategy, MomentumStrategy):
            rsi = self._calculate_rsi(close)
            if signal_type == 'BUY':
                return max(0, 50 - rsi) * 2
            else:
                return max(0, rsi - 50) * 2

        return 50  # 默认强度

    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> float:
        """计算RSI"""
        if len(prices) < period + 1:
            return 50.0
        deltas = prices.diff()
        gains = deltas.where(deltas > 0, 0.0)
        losses = -deltas.where(deltas < 0, 0.0)
        avg_gain = gains.rolling(window=period).mean()
        avg_loss = losses.rolling(window=period).mean()
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.iloc[-1] if not rsi.empty else 50.0

    def execute_signals(self, signals: List[Signal]) -> List[Order]:
        """执行信号"""
        orders = []

        for sig in signals:
            if sig.signal_type == 'BUY':
                # 检查是否已有持仓
                if sig.code in self.positions:
                    continue

                # 计算买入数量 (使用10%资金)
                target_value = (self.cash + sum(
                    p['quantity'] * self.get_quote(p['code']).get('price', p['avg_cost'])
                    for p in self.positions.values()
                )) * 0.1

                quantity = int(target_value / sig.price / 100) * 100
                if quantity > 0:
                    order = self.place_order(sig.code, OrderSide.BUY, quantity, sig.price)
                    orders.append(order)

            elif sig.signal_type == 'SELL':
                if sig.code in self.positions:
                    quantity = self.positions[sig.code]['quantity']
                    order = self.place_order(sig.code, OrderSide.SELL, quantity, sig.price)
                    orders.append(order)

        return orders

    def run_trading_cycle(self, codes: List[str], strategy: BaseStrategy = None) -> Dict:
        """
        运行完整交易周期
        """
        if strategy is None:
            strategy = TrendFollowingStrategy(5, 20)

        # 1. 获取最新价格
        prices = {}
        quotes = fetch_realtime_quotes(codes)
        for code in codes:
            quote = quotes.get(code, {})
            if quote:
                prices[code] = quote.get('price', 0)

        # 2. 检查止损/止盈
        risk_signals = self.check_stop_loss_take_profit(prices)
        for sig in risk_signals:
            self.execute_signals([sig])

        # 3. 生成新信号
        new_signals = self.generate_signals(codes, strategy)

        # 4. 执行信号
        orders = self.execute_signals(new_signals)

        # 5. 返回状态
        return {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'account': self.get_account_summary(prices),
            'risk_signals': [s.to_dict() for s in risk_signals],
            'new_signals': [s.to_dict() for s in new_signals],
            'orders': [o.to_dict() for o in orders],
            'positions': [p.to_dict() for p in self.get_positions(prices)]
        }

    def _save_state(self):
        """保存状态到文件"""
        if not self.save_path:
            return

        state = {
            'timestamp': datetime.now().isoformat(),
            'cash': self.cash,
            'positions': self.positions,
            'filled_orders': [o.to_dict() for o in self.filled_orders],
            'trades': [t.to_dict() for t in self.trades]
        }

        try:
            # 检查是否需要轮转
            if self.journal_rotation and self.journal_rotation.should_rotate(state):
                self.journal_rotation.rotate(state)
            
            with open(self.save_path, 'w', encoding='utf-8') as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def load_state(self):
        """加载状态"""
        if not self.save_path or not os.path.exists(self.save_path):
            return

        try:
            with open(self.save_path, 'r', encoding='utf-8') as f:
                state = json.load(f)

            self.cash = state.get('cash', self.initial_cash)
            self.positions = state.get('positions', {})

            # 恢复订单和成交
            self.filled_orders = [
                Order(**o) for o in state.get('filled_orders', [])
                if 'order_id' in o
            ]
            self.trades = [
                Trade(**t) for t in state.get('trades', [])
                if 'trade_id' in t
            ]
        except Exception:
            pass

    def export_trade_history(self) -> List[Dict]:
        """导出交易历史"""
        return [t.to_dict() for t in self.trades]


def demo():
    """演示函数"""
    print("=" * 60)
    print("Paper Trading Demo")
    print("=" * 60)

    trader = PaperTrader(initial_cash=100000)

    # 演示下单
    print("\n[Place Order]")
    order = trader.place_order('600519', OrderSide.BUY, 100, 1800)
    print(f"  Order: {order.order_id}")
    print(f"  Status: {order.status.value}")
    if order.status == OrderStatus.FILLED:
        print(f"  Filled at: {order.filled_price}")

    # 获取账户
    print("\n[Account Summary]")
    summary = trader.get_account_summary({'600519': 1820})
    print(f"  Cash: {summary['cash']}")
    print(f"  Total Assets: {summary['total_assets']}")

    # 持仓
    print("\n[Positions]")
    positions = trader.get_positions({'600519': 1820})
    for p in positions:
        print(f"  {p.name}: {p.quantity} shares, PnL: {p.unrealized_pnl:.2f} ({p.unrealized_pnl_pct:.1f}%)")

    # 生成信号
    print("\n[Generate Signals]")
    signals = trader.generate_signals(['600519', '000858', '601318'])
    for s in signals:
        print(f"  {s.code} {s.name}: {s.signal_type} ({s.strategy}) strength={s.strength:.0f}")


if __name__ == '__main__':
    demo()