"""
A股交易成本估算模块
==================

计算规则 (截至2024年):
- 印花税 (Stamp Tax): 仅卖出时收取，成交额的0.1%，向卖方征收
- 佣金 (Commission): 双向收取，一般0.03%（最低5元），最高0.1%
- 过户费 (Transfer Fee): 双向收取，成交额的0.001%，仅上交所收取
- 结算费 (Settlement Fee): 双向收取，成交额的0.001%，仅深交所收取

A股规则说明:
- 上交所股票代码以 6 开头
- 深交所股票代码以 0、3 开头
- ST股印花税规则与普通股票相同（无特殊减免）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, TypedDict

# ============================================================================
# 费率常量
# ============================================================================

STAMP_TAX_RATE = 0.001        # 印花税率：0.1%
COMMISSION_RATE_MIN = 0.0003  # 佣金率下限：0.03%
COMMISSION_RATE_MAX = 0.001  # 佣金率上限：0.1%
TRANSFER_FEE_RATE = 0.00001  # 过户费率：0.001%（仅上交所）
SETTLEMENT_FEE_RATE = 0.00001 # 结算费率：0.001%（仅深交所）

MIN_COMMISSION = 5.0         # 最低佣金（元）


class Side(Enum):
    BUY = "buy"
    SELL = "sell"


class Exchange(Enum):
    SSE = "SSE"   # 上海证券交易所
    SZSE = "SZSE" # 深圳证券交易所
    UNKNOWN = "UNKNOWN"


# ============================================================================
# Data Classes
# ============================================================================

class CostBreakdown(TypedDict, total=False):
    code: str
    side: str
    shares: int
    price: float
    turnover: float
    commission: float
    stamp_tax: float
    transfer_fee: float
    settlement_fee: float
    total_cost: float
    net_cost: float
    exchange: str
    is_st: bool
    st_notice: str


@dataclass
class TransactionCost:
    """
    单笔交易成本记录

    Attributes:
        code:       股票代码
        side:       买卖方向 ('buy' / 'sell')
        shares:     股份数量
        price:      成交价格
        turnover:   成交金额（成交额）
        commission:  佣金
        stamp_tax:  印花税（仅卖出时收取）
        transfer_fee: 过户费（上交所双向收取）
        settlement_fee: 结算费（深交所双向收取）
        total_cost: 交易成本合计（买入时=佣金+过户费/结算费，卖出时=佣金+印花税+过户费/结算费）
        net_cost:   净成本（买入时=turnover+total_cost，卖出时=turnover-total_cost）
        exchange:   交易所代码
        is_st:      是否ST股
        st_notice:  ST股特别提示
    """
    code: str
    side: Literal["buy", "sell"]
    shares: int
    price: float
    turnover: float
    commission: float
    stamp_tax: float = 0.0
    transfer_fee: float = 0.0
    settlement_fee: float = 0.0
    total_cost: float = 0.0
    net_cost: float = 0.0
    exchange: str = "UNKNOWN"
    is_st: bool = False
    st_notice: str = ""

    def to_dict(self) -> CostBreakdown:
        return CostBreakdown(
            code=self.code,
            side=self.side,
            shares=self.shares,
            price=self.price,
            turnover=self.turnover,
            commission=self.commission,
            stamp_tax=self.stamp_tax,
            transfer_fee=self.transfer_fee,
            settlement_fee=self.settlement_fee,
            total_cost=self.total_cost,
            net_cost=self.net_cost,
            exchange=self.exchange,
            is_st=self.is_st,
            st_notice=self.st_notice,
        )


# ============================================================================
# 辅助函数
# ============================================================================

def detect_exchange(code: str) -> Exchange:
    """根据股票代码判断交易所"""
    code_clean = code.strip().upper()
    if code_clean.startswith("6"):
        return Exchange.SSE
    elif code_clean.startswith(("0", "3")):
        return Exchange.SZSE
    else:
        return Exchange.UNKNOWN


def is_st_stock(code: str) -> bool:
    """判断是否为ST股（包括*ST、S*ST等）"""
    code_upper = code.upper()
    return (
        code_upper.startswith("ST")
        or code_upper.startswith("*ST")
        or code_upper.startswith("S*ST")
        or code_upper.startswith("SST")
        or "ST" in code_upper
    )


def validate_inputs(code: str, price: float, shares: int) -> None:
    """校验输入参数"""
    if not code or not isinstance(code, str):
        raise ValueError(f"股票代码必须为非空字符串，实际: {code!r}")
    if price <= 0:
        raise ValueError(f"价格必须为正数，实际: {price}")
    if shares <= 0:
        raise ValueError(f"股份数量必须为正整数，实际: {shares}")


def calculate_commission(turnover: float, rate: float = COMMISSION_RATE_MIN) -> float:
    """
    计算佣金（四舍五入到分，即保留2位小数）

    规则：双向收取，一般0.03%（最低5元），最高0.1%
    """
    commission = turnover * rate
    if commission < MIN_COMMISSION:
        commission = MIN_COMMISSION
    elif commission > turnover * COMMISSION_RATE_MAX:
        commission = turnover * COMMISSION_RATE_MAX
    return round(commission, 2)


def calculate_stamp_tax(turnover: float) -> float:
    """
    计算印花税
    仅卖出时收取，向卖方征收，成交额的0.1%
    """
    return round(turnover * STAMP_TAX_RATE, 2)


def calculate_transfer_fee(turnover: float) -> float:
    """
    计算过户费
    仅上交所收取，成交额的0.001%，双向收取
    """
    return round(turnover * TRANSFER_FEE_RATE, 2)


def calculate_settlement_fee(turnover: float) -> float:
    """
    计算结算费
    仅深交所收取，成交额的0.001%，双向收取
    """
    return round(turnover * SETTLEMENT_FEE_RATE, 2)


# ============================================================================
# 核心计算函数
# ============================================================================

def calculate_total_cost(
    code: str,
    price: float,
    shares: int,
    side: Literal["buy", "sell"],
    commission_rate: float | None = None,
) -> CostBreakdown:
    """
    计算单笔交易的成本明细

    Args:
        code:            股票代码（如 '600000'、'000001'）
        price:           成交价格（元）
        shares:          股份数量
        side:            买卖方向，'buy' 或 'sell'
        commission_rate: 佣金率，默认0.03%（即0.0003）

    Returns:
        dict，包含各项费用和总成本

    Raises:
        ValueError: 当 price <= 0、shares <= 0 或 code 为空时
    """
    validate_inputs(code, price, shares)

    if side not in ("buy", "sell"):
        raise ValueError(f"side 必须为 'buy' 或 'sell'，实际: {side!r}")

    rate = commission_rate if commission_rate is not None else COMMISSION_RATE_MIN
    turnover = round(price * shares, 2)
    exchange = detect_exchange(code)
    is_st = is_st_stock(code)

    # 佣金（双向）
    commission = calculate_commission(turnover, rate)

    # 过户费（上交所双向）
    transfer_fee = calculate_transfer_fee(turnover) if exchange == Exchange.SSE else 0.0

    # 结算费（深交所双向）
    settlement_fee = calculate_settlement_fee(turnover) if exchange == Exchange.SZSE else 0.0

    # 印花税（仅卖出）
    stamp_tax = calculate_stamp_tax(turnover) if side == "sell" else 0.0

    # 总成本（不含成交额）
    total_cost = round(commission + transfer_fee + settlement_fee + stamp_tax, 2)

    # 净成本
    if side == "buy":
        net_cost = round(turnover + total_cost, 2)
    else:
        net_cost = round(turnover - total_cost, 2)

    # ST提示
    st_notice = ""
    if is_st:
        st_notice = (
            "注意：该股票为ST股。印花税规则与普通股票相同（卖出时收取0.1%）。"
            "但ST股票存在退市风险，实际流动性可能较低。"
        )

    result = TransactionCost(
        code=code,
        side=side,
        shares=shares,
        price=price,
        turnover=turnover,
        commission=commission,
        stamp_tax=stamp_tax,
        transfer_fee=transfer_fee,
        settlement_fee=settlement_fee,
        total_cost=total_cost,
        net_cost=net_cost,
        exchange=exchange.value,
        is_st=is_st,
        st_notice=st_notice,
    )
    return result.to_dict()


def calculate_net_pnl(
    buy_price: float,
    sell_price: float,
    shares: int,
    buy_commission_rate: float | None = None,
    sell_commission_rate: float | None = None,
) -> float:
    """
    计算扣除费用后的净盈亏

    Args:
        buy_price:           买入价格
        sell_price:          卖出价格
        shares:              股份数量（买入和卖出数量相同）
        buy_commission_rate: 买入佣金率，默认0.03%
        sell_commission_rate: 卖出佣金率，默认0.03%

    Returns:
        净盈亏（正数为盈利，负数为亏损）

    Note:
        假设买卖双方交易所相同（佣金率可不同）
        印花税仅在卖出时收取
    """
    if buy_price <= 0 or sell_price <= 0:
        raise ValueError(f"价格必须为正数，buy_price={buy_price}, sell_price={sell_price}")
    if shares <= 0:
        raise ValueError(f"shares必须为正整数，实际: {shares}")

    # 使用同一只股票（同交易所）计算
    # 用买入价格反推股票代码（取上交所便于统一计算）
    # 为简化：直接用 price*shares 构造 turnover，不依赖code
    buy_turnover = round(buy_price * shares, 2)
    sell_turnover = round(sell_price * shares, 2)

    buy_rate = buy_commission_rate if buy_commission_rate is not None else COMMISSION_RATE_MIN
    sell_rate = sell_commission_rate if sell_commission_rate is not None else COMMISSION_RATE_MIN

    # 买入成本（成交额+所有买入费用）
    buy_commission = calculate_commission(buy_turnover, buy_rate)
    # 过户费/结算费（按上交所计算过户费）
    buy_transfer = calculate_transfer_fee(buy_turnover)
    buy_total = round(buy_turnover + buy_commission + buy_transfer, 2)

    # 卖出收入（成交额-所有卖出费用）
    sell_commission = calculate_commission(sell_turnover, sell_rate)
    sell_transfer = calculate_transfer_fee(sell_turnover)
    sell_stamp = calculate_stamp_tax(sell_turnover)
    sell_total = round(sell_turnover - sell_commission - sell_transfer - sell_stamp, 2)

    net_pnl = round(sell_total - buy_total, 2)
    return net_pnl


# ============================================================================
# 批量计算器
# ============================================================================

class TransactionCostEstimator:
    """
    交易成本估算器，支持批量计算多只股票的交易成本

    Example:
        estimator = TransactionCostEstimator()
        results = estimator.estimate([
            {"code": "600000", "price": 10.0, "shares": 1000, "side": "buy"},
            {"code": "000001", "price": 11.0, "shares": 500,  "side": "sell"},
        ])
    """

    def __init__(self, commission_rate: float | None = None):
        """
        Args:
            commission_rate: 默认佣金率，默认0.03%
        """
        self.default_commission_rate = commission_rate

    def estimate(self, trades: list[dict]) -> list[CostBreakdown]:
        """
        批量估算交易成本

        Args:
            trades: 交易列表，每项包含 code, price, shares, side

        Returns:
            每笔交易的成本明细列表
        """
        results: list[CostBreakdown] = []
        for trade in trades:
            code = trade["code"]
            price = trade["price"]
            shares = trade["shares"]
            side = trade["side"]
            commission_rate = trade.get("commission_rate", self.default_commission_rate)
            try:
                result = calculate_total_cost(code, price, shares, side, commission_rate)
                results.append(result)
            except (ValueError, TypeError) as e:
                # 边界情况：记录错误信息
                results.append(
                    CostBreakdown(
                        code=code,
                        side=side,
                        shares=shares,
                        price=price,
                        turnover=0.0,
                        commission=0.0,
                        stamp_tax=0.0,
                        transfer_fee=0.0,
                        settlement_fee=0.0,
                        total_cost=0.0,
                        net_cost=0.0,
                        exchange="ERROR",
                        is_st=False,
                        st_notice=f"计算错误: {e}",
                    )
                )
        return results

    def estimate_pnl(
        self,
        positions: list[dict],
    ) -> list[dict]:
        """
        批量计算持仓盈亏

        Args:
            positions: 持仓列表，每项包含 code, buy_price, sell_price, shares

        Returns:
            每笔持仓的盈亏明细列表
        """
        results: list[dict] = []
        for pos in positions:
            try:
                net_pnl = calculate_net_pnl(
                    pos["buy_price"],
                    pos["sell_price"],
                    pos["shares"],
                )
                results.append(
                    {
                        "code": pos["code"],
                        "buy_price": pos["buy_price"],
                        "sell_price": pos["sell_price"],
                        "shares": pos["shares"],
                        "net_pnl": net_pnl,
                    }
                )
            except (ValueError, TypeError) as e:
                results.append(
                    {
                        "code": pos["code"],
                        "buy_price": pos["buy_price"],
                        "sell_price": pos["sell_price"],
                        "shares": pos["shares"],
                        "net_pnl": 0.0,
                        "error": str(e),
                    }
                )
        return results
