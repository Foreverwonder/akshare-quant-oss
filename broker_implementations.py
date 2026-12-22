"""
券商接口实现模块 (Broker Implementations)
提供多种券商的交易接口实现

支持：
1. SimulatedBroker - 模拟券商（用于回测/模拟交易）
2. EASTMountainBroker - 东方财富XTP接口示例
3. BrokerAdapter - 券商接口适配器
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
import time
import random
import threading
from abc import ABC, abstractmethod

from live_trading import BrokerInterface, AccountStatus


class OrderType(Enum):
    """订单类型"""
    LIMIT = "limit"           # 限价单
    MARKET = "market"        # 市价单
    STOP = "stop"            # 止损单
    STOP_LIMIT = "stop_limit"  # 止损限价单


class OrderStatus(Enum):
    """订单状态"""
    SUBMITTING = "submitting"   # 提交中
    SUBMITTED = "submitted"     # 已提交
    PARTIAL_FILLED = "partial_filled"  # 部分成交
    FILLED = "filled"          # 全部成交
    CANCELLED = "cancelled"   # 已撤销
    REJECTED = "rejected"     # 已拒绝
    EXPIRED = "expired"       # 已过期


@dataclass
class BrokerOrder:
    """券商订单"""
    order_id: str           # 券商订单号
    client_order_id: str    # 客户端订单号
    code: str               # 证券代码
    name: str               # 证券名称
    side: str               # buy/sell
    order_type: str         # 订单类型
    price: float            # 委托价格
    stop_price: float       # 止损价格
    shares: int             # 委托数量
    filled_shares: int      # 成交数量
    avg_fill_price: float   # 成交均价
    status: str             # 订单状态
    submit_time: str        # 提交时间
    update_time: str         # 更新时间
    cancel_time: str        # 撤销时间
    reject_reason: str       # 拒绝原因


@dataclass
class BrokerPosition:
    """券商持仓"""
    code: str
    name: str
    shares: int              # 持仓数量
    available_shares: int   # 可用数量
    avg_cost: float         # 成本价
    last_price: float      # 最新价
    market_value: float    # 市值
    unrealized_pnl: float   # 浮动盈亏
    unrealized_pnl_pct: float


@dataclass
class BrokerAccount:
    """券商账户信息"""
    account_id: str
    account_name: str
    cash: float             # 可用资金
    frozen_cash: float      # 冻结资金
    market_value: float    # 持仓市值
    total_assets: float    # 总资产
    total_pnl: float       # 累计盈亏
    total_pnl_pct: float   # 累计收益率
    status: str            # 账户状态


class SimulatedBroker(BrokerInterface):
    """
    模拟券商 - 用于模拟交易和回测

    特点：
    - 完全模拟A股交易规则
    - 延迟成交模拟
    - 手续费计算
    - 成交概率模拟
    """

    def __init__(
        self,
        broker_id: str = "SIMULATED",
        account: str = "DEMO",
        password: str = "demo"
    ):
        super().__init__(broker_id, account, password)
        self.connected = True

        # 账户数据
        self._cash = 100000.0
        self._frozen_cash = 0.0
        self._positions: Dict[str, Dict] = {}
        self._orders: Dict[str, BrokerOrder] = {}
        self._order_counter = 0

        # 手续费率
        self.commission_rate = 0.0003
        self.stamp_tax_rate = 0.001
        self.min_commission = 5.0

        # 成交概率（模拟市价单部分成交）
        self.fill_probability = 0.95
        self.partial_fill_probability = 0.1

        # 订单ID前缀
        self._order_id_prefix = f"SIM{datetime.now().strftime('%Y%m%d')}"

        # 回调函数
        self.on_order_update: callable = None
        self.on_trade: callable = None
        self.on_account_update: callable = None

        # 锁
        self._lock = threading.Lock()

    def connect(self) -> bool:
        """连接券商"""
        self.connected = True
        return True

    def disconnect(self):
        """断开连接"""
        self.connected = False

    def get_account_info(self) -> BrokerAccount:
        """获取账户信息"""
        market_value = sum(
            pos['shares'] * pos.get('last_price', pos['avg_cost'])
            for pos in self._positions.values()
        )
        total_assets = self._cash + self._frozen_cash + market_value
        total_cost = sum(pos['shares'] * pos['avg_cost'] for pos in self._positions.values())
        total_pnl = market_value + self._cash - total_cost - self._frozen_cash

        return BrokerAccount(
            account_id=self.account,
            account_name=f"模拟账户({self.account})",
            cash=round(self._cash, 2),
            frozen_cash=round(self._frozen_cash, 2),
            market_value=round(market_value, 2),
            total_assets=round(total_assets, 2),
            total_pnl=round(total_pnl, 2),
            total_pnl_pct=round(total_pnl / total_cost * 100 if total_cost > 0 else 0, 2),
            status="normal"
        )

    def get_positions(self) -> List[BrokerPosition]:
        """获取持仓"""
        positions = []
        for code, pos in self._positions.items():
            mv = pos['shares'] * pos.get('last_price', pos['avg_cost'])
            cost = pos['shares'] * pos['avg_cost']
            pnl = mv - cost

            positions.append(BrokerPosition(
                code=code,
                name=pos['name'],
                shares=pos['shares'],
                available_shares=pos['available_shares'],
                avg_cost=pos['avg_cost'],
                last_price=pos.get('last_price', pos['avg_cost']),
                market_value=round(mv, 2),
                unrealized_pnl=round(pnl, 2),
                unrealized_pnl_pct=round(pnl / cost * 100 if cost > 0 else 0, 2)
            ))

        return positions

    def place_order(
        self,
        code: str,
        side: str,
        price: float,
        shares: int,
        order_type: str = "limit",
        stop_price: float = 0.0,
        client_order_id: str = ""
    ) -> Dict:
        """
        下单

        Args:
            code: 证券代码
            side: buy/sell
            price: 委托价格
            shares: 委托数量
            order_type: 订单类型
            stop_price: 止损价格
            client_order_id: 客户端订单号

        Returns:
            {'success': bool, 'order_id': str, 'message': str}
        """
        with self._lock:
            # 生成订单号
            self._order_counter += 1
            order_id = f"{self._order_id_prefix}{self._order_counter:06d}"

            # 获取股票名称（简化模拟）
            name = self._get_mock_name(code)

            # 创建订单
            order = BrokerOrder(
                order_id=order_id,
                client_order_id=client_order_id or order_id,
                code=code,
                name=name,
                side=side,
                order_type=order_type,
                price=price,
                stop_price=stop_price,
                shares=shares,
                filled_shares=0,
                avg_fill_price=0.0,
                status=OrderStatus.SUBMITTED.value,
                submit_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                update_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                cancel_time="",
                reject_reason=""
            )

            self._orders[order_id] = order

            # 模拟异步成交
            self._schedule_fill(order_id)

            return {
                'success': True,
                'order_id': order_id,
                'message': f'订单已提交: {order_id}'
            }

    def cancel_order(self, order_id: str) -> Tuple[bool, str]:
        """撤单"""
        with self._lock:
            if order_id not in self._orders:
                return False, "订单不存在"

            order = self._orders[order_id]
            if order.status in [OrderStatus.FILLED.value, OrderStatus.CANCELLED.value]:
                return False, f"订单状态不允许撤销: {order.status}"

            # 撤销
            order.status = OrderStatus.CANCELLED.value
            order.cancel_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            order.update_time = order.cancel_time

            # 释放冻结资金
            if order.side == "buy":
                frozen = order.shares * order.price * (1 + self.commission_rate)
                self._frozen_cash -= frozen
                self._cash += frozen

            if self.on_order_update:
                self.on_order_update(order)

            return True, "撤单成功"

    def get_orders(self, status: str = None) -> List[BrokerOrder]:
        """获取订单列表"""
        orders = list(self._orders.values())
        if status:
            orders = [o for o in orders if o.status == status]
        return orders

    def get_order(self, order_id: str) -> Optional[BrokerOrder]:
        """获取订单"""
        return self._orders.get(order_id)

    def update_position_price(self, code: str, price: float):
        """更新持仓价格（用于盯盘）"""
        if code in self._positions:
            self._positions[code]['last_price'] = price

    def set_cash(self, cash: float):
        """设置资金（用于初始化）"""
        self._cash = cash

    def _get_mock_name(self, code: str) -> str:
        """获取模拟股票名称"""
        names = {
            '600519': '贵州茅台',
            '000858': '五粮液',
            '600036': '招商银行',
            '000001': '平安银行',
            '601318': '中国平安',
            '510300': '沪深300ETF'
        }
        return names.get(code, f'股票{code}')

    def _schedule_fill(self, order_id: str):
        """调度成交模拟"""
        def simulate():
            time.sleep(random.uniform(0.1, 0.5))  # 模拟延迟
            self._process_fill(order_id)

        thread = threading.Thread(target=simulate, daemon=True)
        thread.start()

    def _process_fill(self, order_id: str):
        """处理成交"""
        with self._lock:
            if order_id not in self._orders:
                return

            order = self._orders[order_id]

            # 已被撤销
            if order.status == OrderStatus.CANCELLED.value:
                return

            # 成交判断
            if random.random() < self.fill_probability:
                self._fill_order(order)
            else:
                # 拒绝
                order.status = OrderStatus.REJECTED.value
                order.reject_reason = "价格已偏离"

                # 释放冻结资金
                if order.side == "buy":
                    frozen = order.shares * order.price * (1 + self.commission_rate)
                    self._frozen_cash -= frozen
                    self._cash += frozen

            order.update_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            if self.on_order_update:
                self.on_order_update(order)

    def _fill_order(self, order: BrokerOrder):
        """执行订单成交"""
        order.status = OrderStatus.FILLED.value
        order.filled_shares = order.shares
        order.avg_fill_price = order.price

        if order.side == "buy":
            # 扣除资金
            cost = order.shares * order.price
            commission = max(cost * self.commission_rate, self.min_commission)
            total_cost = cost + commission

            self._cash -= total_cost

            # 更新持仓
            if order.code in self._positions:
                pos = self._positions[order.code]
                total_shares = pos['shares'] + order.shares
                total_cost_basis = pos['shares'] * pos['avg_cost'] + cost
                pos['shares'] = total_shares
                pos['available_shares'] = total_shares
                pos['avg_cost'] = total_cost_basis / total_shares
            else:
                self._positions[order.code] = {
                    'name': order.name,
                    'shares': order.shares,
                    'available_shares': order.shares,
                    'avg_cost': order.price,
                    'last_price': order.price
                }

            # 交易回调
            if self.on_trade:
                self.on_trade({
                    'order_id': order.order_id,
                    'code': order.code,
                    'name': order.name,
                    'side': 'buy',
                    'price': order.price,
                    'shares': order.shares,
                    'amount': cost,
                    'commission': commission,
                    'timestamp': order.update_time
                })

        else:  # sell
            # 收取资金
            revenue = order.shares * order.price
            commission = max(revenue * self.commission_rate, self.min_commission)
            stamp_tax = revenue * self.stamp_tax_rate
            net_revenue = revenue - commission - stamp_tax

            self._cash += net_revenue

            # 更新持仓
            if order.code in self._positions:
                pos = self._positions[order.code]
                pos['shares'] -= order.shares
                pos['available_shares'] -= order.shares

                if pos['shares'] <= 0:
                    del self._positions[order.code]

            # 交易回调
            if self.on_trade:
                self.on_trade({
                    'order_id': order.order_id,
                    'code': order.code,
                    'name': order.name,
                    'side': 'sell',
                    'price': order.price,
                    'shares': order.shares,
                    'amount': revenue,
                    'commission': commission + stamp_tax,
                    'timestamp': order.update_time
                })


class BrokerAdapter:
    """
    券商接口适配器

    将不同券商的接口统一适配到 BrokerInterface 标准
    """

    def __init__(self, broker: BrokerInterface):
        self.broker = broker

    def get_standard_account(self) -> Dict:
        """获取标准化账户信息"""
        info = self.broker.get_account_info()
        return {
            'account_id': info.account_id,
            'cash': info.cash,
            'frozen_cash': info.frozen_cash,
            'market_value': info.market_value,
            'total_assets': info.total_assets,
            'total_pnl': info.total_pnl,
            'total_pnl_pct': info.total_pnl_pct,
            'status': info.status
        }

    def get_standard_positions(self) -> List[Dict]:
        """获取标准化持仓"""
        positions = self.broker.get_positions()
        return [
            {
                'code': p.code,
                'name': p.name,
                'shares': p.shares,
                'available_shares': p.available_shares,
                'avg_cost': p.avg_cost,
                'last_price': p.last_price,
                'market_value': p.market_value,
                'unrealized_pnl': p.unrealized_pnl,
                'unrealized_pnl_pct': p.unrealized_pnl_pct
            }
            for p in positions
        ]

    def place_limit_order(
        self,
        code: str,
        side: str,
        price: float,
        shares: int
    ) -> Tuple[bool, str, str]:
        """下限价单"""
        result = self.broker.place_order(
            code=code,
            side=side,
            price=price,
            shares=shares,
            order_type="limit"
        )
        return result['success'], result['message'], result.get('order_id', '')

    def place_market_order(
        self,
        code: str,
        side: str,
        shares: int
    ) -> Tuple[bool, str, str]:
        """下市价单"""
        # 市价单使用0价格，实际以盘中成交价为准
        result = self.broker.place_order(
            code=code,
            side=side,
            price=0,  # 市价单
            shares=shares,
            order_type="market"
        )
        return result['success'], result['message'], result.get('order_id', '')

    def cancel_order_safe(self, order_id: str) -> Tuple[bool, str]:
        """安全撤单（不抛异常）"""
        try:
            return self.broker.cancel_order(order_id)
        except Exception as e:
            return False, str(e)


def create_broker(broker_type: str, **kwargs) -> BrokerInterface:
    """
    工厂函数：创建券商接口

    Args:
        broker_type: 券商类型 ("simulated", "eastmoney")
        **kwargs: 券商参数

    Returns:
        BrokerInterface 实例
    """
    if broker_type == "simulated":
        return SimulatedBroker(
            broker_id=kwargs.get('broker_id', 'SIMULATED'),
            account=kwargs.get('account', 'DEMO'),
            password=kwargs.get('password', 'demo')
        )
    elif broker_type == "eastmoney":
        # 东方财富XTP接口示例（需要实际SDK）
        # return EastMoneyXTPBroker(...)
        raise NotImplementedError("东方财富XTP接口需要安装官方SDK")
    else:
        raise ValueError(f"不支持的券商类型: {broker_type}")


def demo():
    """演示函数"""
    print("=" * 60)
    print("Broker Interface Demo")
    print("=" * 60)

    # 创建模拟券商
    broker = create_broker("simulated")
    broker.set_cash(100000)

    # 获取账户信息
    print("\n[Account Info]")
    info = broker.get_account_info()
    print(f"  Account: {info.account_name}")
    print(f"  Cash: ¥{info.cash:,.2f}")
    print(f"  Total Assets: ¥{info.total_assets:,.2f}")

    # 下单买入
    print("\n[Place Order]")
    result = broker.place_order(
        code='600519',
        side='buy',
        price=1800.0,
        shares=100
    )
    print(f"  Result: {result}")

    # 等待成交
    time.sleep(1)

    # 获取持仓
    print("\n[Positions]")
    positions = broker.get_positions()
    for p in positions:
        print(f"  {p.code} {p.name}: {p.shares}股, 均价¥{p.avg_cost:.2f}, 当前¥{p.last_price:.2f}")

    # 下单卖出
    print("\n[Sell Order]")
    result = broker.place_order(
        code='600519',
        side='sell',
        price=1850.0,
        shares=50
    )
    print(f"  Result: {result}")

    # 等待成交
    time.sleep(1)

    # 最终账户
    print("\n[Final Account]")
    info = broker.get_account_info()
    print(f"  Cash: ¥{info.cash:,.2f}")
    print(f"  Total P&L: ¥{info.total_pnl:,.2f} ({info.total_pnl_pct:.2f}%)")

    # 使用适配器
    print("\n[Broker Adapter]")
    adapter = BrokerAdapter(broker)
    print(f"  Standard Account: {adapter.get_standard_account()['account_id']}")
    print(f"  Standard Positions: {len(adapter.get_standard_positions())} stocks")


if __name__ == '__main__':
    demo()