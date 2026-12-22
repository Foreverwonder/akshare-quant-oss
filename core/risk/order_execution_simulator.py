"""
订单执行模拟器 (Order Execution Simulator)

模拟市价单/限价单的执行过程，考虑：
- 涨跌停限制
- 流动性约束
- 冲击成本
- 部分成交
- FOK/IOC 订单类型

Author: ECC Auto-Iteration
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional, Tuple, Dict
import random


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    MARKET = "market"    # 市价单
    LIMIT = "limit"      # 限价单


class OrderStatus(Enum):
    PENDING = "pending"           # 待成交
    PARTIAL = "partial"           # 部分成交
    FILLED = "filled"             # 全部成交
    CANCELLED = "cancelled"       # 取消
    REJECTED = "rejected"         # 拒绝
    EXPIRED = "expired"           # 过期（限价单超时）


class TimeInForce(Enum):
    DAY = "day"           # 当日有效（默认）
    IOC = "ioc"           # Immediate-Or-Cancel，立即成交或取消
    FOK = "fok"           # Fill-Or-Kill，全部成交或取消


@dataclass
class ExecutionQuote:
    """执行时的盘口数据"""
    best_bid: float
    best_ask: float
    bid_volume: float    # 买一量
    ask_volume: float   # 卖一量
    daily_volume: float # 日均成交量
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class Fill:
    """成交记录"""
    fill_id: str
    price: float
    quantity: int
    timestamp: datetime
    side: OrderSide
    

@dataclass
class SimulatedOrder:
    """模拟订单状态"""
    order_id: str
    code: str
    side: OrderSide
    order_type: OrderType
    quantity: int          # 原始委托量
    filled_qty: int = 0   # 已成交量
    price_limit: Optional[float] = None  # 限价（仅限价单）
    status: OrderStatus = OrderStatus.PENDING
    fills: List[Fill] = field(default_factory=list)
    reject_reason: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)
    
    @property
    def remaining_qty(self) -> int:
        return self.quantity - self.filled_qty
    
    @property
    def avg_fill_price(self) -> Optional[float]:
        if not self.fills:
            return None
        total_value = sum(f.price * f.quantity for f in self.fills)
        return total_value / self.filled_qty if self.filled_qty > 0 else None


class OrderExecutionSimulator:
    """
    订单执行模拟器
    
    模拟真实交易环境中的订单执行，考虑：
    - 涨跌停：涨停时无法买入，跌停时无法卖出
    - 流动性：市价单按盘口量分批成交
    - 滑点：根据订单规模和市场深度计算滑点
    - 部分成交：大单拆分为多笔小单成交
    
    参数:
        max_slippage_pct: 最大滑点容忍（默认0.5%）
        tick_size: 最小价格变动（默认0.01元）
        lot_size: 最小交易单位（默认100股）
    """
    
    def __init__(
        self,
        max_slippage_pct: float = 0.005,
        tick_size: float = 0.01,
        lot_size: int = 100,
    ):
        self.max_slippage_pct = max_slippage_pct
        self.tick_size = tick_size
        self.lot_size = lot_size
        self._order_counter = 0
    
    def _generate_order_id(self) -> str:
        self._order_counter += 1
        return f"ORD_{datetime.now().strftime('%Y%m%d%H%M%S')}_{self._order_counter}"
    
    def _check_limit_up_down(
        self,
        side: OrderSide,
        quote: ExecutionQuote,
        price_limit: Optional[float],
    ) -> Tuple[bool, Optional[str]]:
        """
        检查涨跌停限制
        
        Returns:
            (can_execute, reason)
        """
        mid_price = (quote.best_bid + quote.best_ask) / 2
        
        if side == OrderSide.BUY:
            # 涨停价 = 前收盘 * 1.10（A股默认）
            limit_up_price = quote.best_bid * 1.10  # 简化：取买一价的1.1倍作为涨停参考
            if quote.best_ask >= limit_up_price:
                return False, f"股票涨停，无法买入（卖一价 {quote.best_ask} >= 涨停价 {limit_up_price:.2f}）"
            if price_limit is not None and quote.best_ask > price_limit * (1 + self.max_slippage_pct):
                return False, f"市价超过限价（卖一 {quote.best_ask} > 限价 {price_limit} * {1+self.max_slippage_pct:.2f}）"
        
        else:  # SELL
            limit_down_price = quote.best_bid * 0.90  # 简化：取买一价的0.9倍作为跌停参考
            if quote.best_bid <= limit_down_price:
                return False, f"股票跌停，无法卖出（买一价 {quote.best_bid} <= 跌停价 {limit_down_price:.2f}）"
            if price_limit is not None and quote.best_bid < price_limit * (1 - self.max_slippage_pct):
                return False, f"市价低于限价（买一 {quote.best_bid} < 限价 {price_limit} * {1-self.max_slippage_pct:.2f}）"
        
        return True, None
    
    def _calculate_execution_price(
        self,
        side: OrderSide,
        quote: ExecutionQuote,
        quantity: int,
        order_pct_of_volume: float,
    ) -> float:
        """
        计算执行价格（含滑点和冲击成本）
        
        滑点模型：
        - 市价买单：按卖一价成交 + 冲击成本
        - 市价卖单：按买一价成交 - 冲击成本
        """
        if side == OrderSide.BUY:
            base_price = quote.best_ask
        else:
            base_price = quote.best_bid
        
        # 冲击成本：基于订单占成交量比例
        impact_ratio = min(order_pct_of_volume ** 2 * 0.3, self.max_slippage_pct)
        
        if side == OrderSide.BUY:
            execution_price = base_price * (1 + impact_ratio)
        else:
            execution_price = base_price * (1 - impact_ratio)
        
        # 归到tick的整数倍
        execution_price = round(execution_price / self.tick_size) * self.tick_size
        return execution_price
    
    def execute_market_order(
        self,
        code: str,
        side: OrderSide,
        quantity: int,
        quote: ExecutionQuote,
        time_in_force: TimeInForce = TimeInForce.DAY,
    ) -> SimulatedOrder:
        """
        执行市价单
        
        Args:
            code: 股票代码
            side: 买卖方向
            quantity: 委托数量
            quote: 当前盘口数据
            time_in_force: 订单有效期
            
        Returns:
            SimulatedOrder 对象
        """
        order = SimulatedOrder(
            order_id=self._generate_order_id(),
            code=code,
            side=side,
            order_type=OrderType.MARKET,
            quantity=quantity,
            timestamp=datetime.now(),
        )
        
        # 涨跌停检查
        can_exec, reason = self._check_limit_up_down(side, quote, None)
        if not can_exec:
            order.status = OrderStatus.REJECTED
            order.reject_reason = reason
            return order
        
        # 剩余委托量
        remaining_qty = quantity
        fill_id = 0
        # 跟踪盘口剩余可成交量（每笔成交后递减）
        available_volume = quote.ask_volume if side == OrderSide.BUY else quote.bid_volume
        # 标记：因IOC/FOK流动性不足导致无法继续
        killed_by_insufficient_liquidity = False
        kill_reason = None
        
        while remaining_qty > 0:
            # FOK：检查剩余量是否超过可用盘口（一次性判断，不尝试部分成交）
            if time_in_force == TimeInForce.FOK and remaining_qty > available_volume:
                order.status = OrderStatus.REJECTED
                order.reject_reason = "无法全部成交（FOK订单）"
                killed_by_insufficient_liquidity = True
                break
            
            # 订单量占日均成交量的比例
            daily_vol = max(quote.daily_volume, remaining_qty * 10)
            order_pct_of_vol = remaining_qty / daily_vol
            
            # 计算成交价格
            exec_price = self._calculate_execution_price(
                side, quote, remaining_qty, order_pct_of_vol
            )
            
            # 成交数量：不能超过当前可用盘口量
            consume_volume = min(remaining_qty, int(available_volume))
            
            if consume_volume <= 0:
                if time_in_force == TimeInForce.IOC:
                    order.status = OrderStatus.CANCELLED
                    order.reject_reason = "流动性不足（IOC订单）"
                    killed_by_insufficient_liquidity = True
                else:
                    order.reject_reason = order.reject_reason or "无流动性"
                break
            
            # 成交
            fill = Fill(
                fill_id=f"{order.order_id}_F{fill_id}",
                price=exec_price,
                quantity=consume_volume,
                timestamp=datetime.now(),
                side=side,
            )
            order.fills.append(fill)
            order.filled_qty += consume_volume
            remaining_qty -= consume_volume
            available_volume -= consume_volume  # 盘口量消耗
            fill_id += 1
        
        # 更新订单状态
        if killed_by_insufficient_liquidity:
            # IOC/FOK 已在上方设置了正确状态，无需覆盖
            pass
        elif order.filled_qty == 0:
            order.status = OrderStatus.REJECTED
            order.reject_reason = order.reject_reason or "无流动性"
        elif order.filled_qty < quantity:
            order.status = OrderStatus.PARTIAL
        else:
            order.status = OrderStatus.FILLED
        
        return order
    
    def execute_limit_order(
        self,
        code: str,
        side: OrderSide,
        quantity: int,
        price_limit: float,
        quote: ExecutionQuote,
        time_in_force: TimeInForce = TimeInForce.DAY,
    ) -> SimulatedOrder:
        """
        执行限价单
        
        Args:
            code: 股票代码
            side: 买卖方向
            quantity: 委托数量
            price_limit: 限价
            quote: 当前盘口数据
            time_in_force: 订单有效期
        """
        order = SimulatedOrder(
            order_id=self._generate_order_id(),
            code=code,
            side=side,
            order_type=OrderType.LIMIT,
            quantity=quantity,
            price_limit=price_limit,
            timestamp=datetime.now(),
        )
        
        # 涨跌停+限价检查
        can_exec, reason = self._check_limit_up_down(side, quote, price_limit)
        if not can_exec:
            order.status = OrderStatus.REJECTED
            order.reject_reason = reason
            return order
        
        # 限价单检查：是否触价
        if side == OrderSide.BUY and quote.best_ask > price_limit:
            order.status = OrderStatus.PENDING
            return order
        if side == OrderSide.SELL and quote.best_bid < price_limit:
            order.status = OrderStatus.PENDING
            return order
        
        # 触价后按市价单逻辑执行
        return self.execute_market_order(
            code=code,
            side=side,
            quantity=quantity,
            quote=quote,
            time_in_force=time_in_force,
        )
    
    def simulate_order_book(
        self,
        base_price: float,
        num_levels: int = 5,
        base_volume: float = 10000,
    ) -> ExecutionQuote:
        """
        模拟生成盘口数据（用于回测）
        
        Args:
            base_price: 基准价格
            num_levels: 盘口档位数
            base_volume: 基础盘口量
        """
        spread = base_price * 0.0005  # 0.05%买卖价差
        best_bid = base_price - spread / 2
        best_ask = base_price + spread / 2
        
        return ExecutionQuote(
            best_bid=best_bid,
            best_ask=best_ask,
            bid_volume=base_volume,
            ask_volume=base_volume,
            daily_volume=base_volume * 20 * 5,  # 假设每天20笔，每笔base_volume
        )
