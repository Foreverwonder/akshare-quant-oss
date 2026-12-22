"""
交易成本估算模块 (Trading Cost Estimator)

提供完整的交易成本估算，包含：
- 佣金（默认万分之3，双边收取）
- 印花税（千分之1，仅卖出时收取）
- 滑点估算（基于波动率和订单规模）
- 冲击成本估算

Author: ECC Auto-Iteration
"""

from dataclasses import dataclass
from typing import Optional
from enum import Enum


class CostComponent(Enum):
    COMMISSION = "commission"      # 券商佣金
    STAMP_TAX = "stamp_tax"        # 印花税（仅卖出）
    SLIPPAGE = "slippage"          # 滑点
    IMPACT_COST = "impact_cost"    # 冲击成本


@dataclass
class TradingCostEstimate:
    """交易成本估算结果"""
    commission: float = 0.0        # 佣金（元）
    stamp_tax: float = 0.0         # 印花税（元）
    slippage: float = 0.0         # 滑点损耗（元）
    impact_cost: float = 0.0      # 冲击成本（元）
    total_cost: float = 0.0       # 总成本（元）
    total_cost_pct: float = 0.0   # 总成本率（%）
    
    def breakdown(self) -> dict:
        """返回成本分解字典"""
        return {
            "commission": self.commission,
            "stamp_tax": self.stamp_tax,
            "slippage": self.slippage,
            "impact_cost": self.impact_cost,
            "total_cost": self.total_cost,
            "total_cost_pct": self.total_cost_pct,
        }


class TradingCostEstimator:
    """
    交易成本估算器
    
    参数:
        commission_rate: 佣金率（默认万分之3 = 0.0003，双边收取）
        min_commission: 最低佣金（元，默认5元）
        stamp_tax_rate: 印花税率（默认千分之1 = 0.001，仅卖出收取）
        volatility_slippage_factor: 波动率滑点系数（默认0.1）
    """
    
    def __init__(
        self,
        commission_rate: float = 0.0003,
        min_commission: float = 5.0,
        stamp_tax_rate: float = 0.001,
        volatility_slippage_factor: float = 0.1,
    ):
        if not 0 <= commission_rate <= 0.01:
            raise ValueError(f"commission_rate must be in [0, 0.01], got {commission_rate}")
        if not 0 <= stamp_tax_rate <= 0.01:
            raise ValueError(f"stamp_tax_rate must be in [0, 0.01], got {stamp_tax_rate}")
        
        self.commission_rate = commission_rate
        self.min_commission = min_commission
        self.stamp_tax_rate = stamp_tax_rate
        self.volatility_slippage_factor = volatility_slippage_factor
    
    def estimate_cost(
        self,
        side: str,
        price: float,
        quantity: int,
        volatility: Optional[float] = None,
        order_pct_of_volume: Optional[float] = None,
    ) -> TradingCostEstimate:
        """
        估算单笔交易的成本
        
        Args:
            side: 'buy' 或 'sell'
            price: 成交价格（元）
            quantity: 成交数量（股）
            volatility: 年化波动率（可选，用于计算滑点）
            order_pct_of_volume: 订单占成交量比例（可选，用于计算冲击成本）
            
        Returns:
            TradingCostEstimate 对象
        """
        if price <= 0:
            raise ValueError(f"price must be positive, got {price}")
        if quantity <= 0:
            raise ValueError(f"quantity must be positive, got {quantity}")
        if side.lower() not in ('buy', 'sell'):
            raise ValueError(f"side must be 'buy' or 'sell', got {side}")
        
        turnover = price * quantity
        
        # 1. 佣金（双边收取）
        commission = max(turnover * self.commission_rate, self.min_commission)
        
        # 2. 印花税（仅卖出收取）
        stamp_tax = turnover * self.stamp_tax_rate if side.lower() == 'sell' else 0.0
        
        # 3. 滑点估算
        slippage = self._estimate_slippage(price, quantity, volatility)
        
        # 4. 冲击成本估算
        impact_cost = self._estimate_impact_cost(price, quantity, order_pct_of_volume)
        
        total_cost = commission + stamp_tax + slippage + impact_cost
        total_cost_pct = (total_cost / turnover * 100) if turnover > 0 else 0.0
        
        return TradingCostEstimate(
            commission=commission,
            stamp_tax=stamp_tax,
            slippage=slippage,
            impact_cost=impact_cost,
            total_cost=total_cost,
            total_cost_pct=total_cost_pct,
        )
    
    def _estimate_slippage(
        self,
        price: float,
        quantity: int,
        volatility: Optional[float],
    ) -> float:
        """
        基于波动率估算滑点成本
        
        滑点 = price * volatility_factor * sqrt(quantity / avg_daily_volume) * volatility_factor
        
        简化模型：滑点比例 ≈ volatility * volatility_slippage_factor * sqrt(quantity/10000)
        """
        if volatility is None:
            # 默认波动率 20%
            volatility = 0.20
        
        slippage_ratio = (
            volatility
            * self.volatility_slippage_factor
            * (quantity / 10000) ** 0.5
        )
        slippage_ratio = min(slippage_ratio, 0.05)  # 最多5%滑点
        
        return price * quantity * slippage_ratio
    
    def _estimate_impact_cost(
        self,
        price: float,
        quantity: int,
        order_pct_of_volume: Optional[float],
    ) -> float:
        """
        基于订单规模估算冲击成本
        
        假设：订单量占日均成交量的比例越高，冲击成本越大
        冲击成本比例 ≈ min(order_pct_of_volume^2 * 0.5, 0.02)
        """
        if order_pct_of_volume is None:
            # 默认订单量占日均成交量的 1%
            order_pct_of_volume = 0.01
        
        impact_ratio = min(order_pct_of_volume ** 2 * 0.5, 0.02)
        return price * quantity * impact_ratio
    
    def estimate_round_trip_cost(
        self,
        buy_price: float,
        sell_price: float,
        quantity: int,
        volatility: Optional[float] = None,
    ) -> TradingCostEstimate:
        """
        估算一对买卖（完整交易）的总成本
        
        Args:
            buy_price: 买入价格
            sell_price: 卖出价格
            quantity: 数量
            volatility: 年化波动率
            
        Returns:
            包含买卖总成本（含印花税）的 TradingCostEstimate
        """
        buy_cost = self.estimate_cost('buy', buy_price, quantity, volatility)
        sell_cost = self.estimate_cost('sell', sell_price, quantity, volatility)
        
        return TradingCostEstimate(
            commission=buy_cost.commission + sell_cost.commission,
            stamp_tax=sell_cost.stamp_tax,
            slippage=buy_cost.slippage + sell_cost.slippage,
            impact_cost=buy_cost.impact_cost + sell_cost.impact_cost,
            total_cost=buy_cost.total_cost + sell_cost.total_cost,
            total_cost_pct=buy_cost.total_cost_pct + sell_cost.total_cost_pct,
        )
    
    def profitability_threshold(
        self,
        entry_price: float,
        exit_price: float,
        volatility: Optional[float] = None,
    ) -> float:
        """
        计算盈利所需的最小涨幅（扣除交易成本后）
        
        Returns:
            最小盈利所需的涨幅比例（%）
        """
        # 买入佣金 + 卖出佣金 + 印花税
        round_trip_rate = (
            self.commission_rate * 2  # 双边佣金
            + self.stamp_tax_rate      # 印花税（卖出）
        )
        
        # 粗略滑点（假设各 0.1%）
        slippage_rate = 0.002
        
        total_rate = round_trip_rate + slippage_rate
        threshold = total_rate / (1 - total_rate) * 100
        return threshold


def create_default_estimator() -> TradingCostEstimator:
    """创建使用默认参数的估算器（A股标准）"""
    return TradingCostEstimator(
        commission_rate=0.0003,   # 万分之3
        min_commission=5.0,      # 最低5元
        stamp_tax_rate=0.001,    # 千分之1（仅卖出）
    )
