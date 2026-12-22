"""
A股涨跌停检测与流动性检查模块

A股价格限制规则:
- 主板 (60xxxx/000xxx): ±10%
- 创业板 (300xxx): ±20%
- 科创板 (688xxx): ±20%
- ST/*ST: ±5%
- 北交所 (8xxxxx): ±30%

A股流动性判断:
- 日均成交额阈值过滤
- 换手率阈值过滤
"""

import re
from dataclasses import dataclass
from typing import Tuple, Optional
from enum import Enum


class LimitState(Enum):
    """价格限制状态"""
    NORMAL = "normal"           # 正常交易
    LIMIT_UP = "limit_up"       # 涨停 (无法买入)
    LIMIT_DOWN = "limit_down"   # 跌停 (无法卖出)
    NEAR_LIMIT_UP = "near_limit_up"   # 接近涨停
    NEAR_LIMIT_DOWN = "near_limit_down"  # 接近跌停


class MarketBoard(Enum):
    """板块类型"""
    MAIN_BOARD = ("main", 0.10)       # 主板 ±10%
    CHINEXT = ("chinext", 0.20)       # 创业板 ±20%
    STAR = ("star", 0.20)             # 科创板 ±20%
    BSE = ("bse", 0.30)               # 北交所 ±30%
    ST = ("st", 0.05)                 # ST股 ±5%


@dataclass
class LimitCheckResult:
    """涨跌停检查结果"""
    code: str
    limit_state: LimitState
    market_board: MarketBoard
    limit_ratio: float
    prev_close: float
    limit_up_price: float
    limit_down_price: float
    current_price: float
    can_buy: bool
    can_sell: bool
    reason: str = ""


@dataclass
class LiquidityResult:
    """流动性检查结果"""
    code: str
    is_liquid: bool
    avg_turnover_5d: float      # 5日平均成交额(万元)
    avg_volume_5d: float        # 5日平均成交量(手)
    turnover_ratio_5d: float    # 5日平均换手率(%)
    liquidity_score: float      # 流动性评分 0-1
    reason: str = ""


def classify_stock(code: str, name: str = "") -> MarketBoard:
    """根据股票代码和名称判断所属板块"""
    # ST股判断优先级最高
    if name and ("ST" in name.upper() or "st" in name.lower()):
        return MarketBoard.ST
    # 北交所
    if code.startswith(("8", "4")):
        return MarketBoard.BSE
    # 科创板
    if code.startswith("688"):
        return MarketBoard.STAR
    # 创业板
    if code.startswith("300"):
        return MarketBoard.CHINEXT
    # 主板 (60xxxx 沪市主板 / 000xxx 深市主板 / 001xxx 中小板合并)
    if code.startswith(("60", "00")):
        return MarketBoard.MAIN_BOARD
    # 默认主板
    return MarketBoard.MAIN_BOARD


def calculate_limit_prices(prev_close: float, board: MarketBoard) -> Tuple[float, float]:
    """
    计算涨停价和跌停价
    A股价格保留2位小数，采用四舍五入
    """
    ratio = board.value[1]
    # 涨停价 = 前收盘价 * (1 + 涨跌幅限制), 四舍五入到2位小数
    limit_up = round(prev_close * (1 + ratio), 2)
    # 跌停价 = 前收盘价 * (1 - 涨跌幅限制), 四舍五入到2位小数
    limit_down = round(prev_close * (1 - ratio), 2)
    return limit_up, limit_down


def check_price_limit(
    code: str,
    current_price: float,
    prev_close: float,
    name: str = "",
    near_limit_threshold: float = 0.02
) -> LimitCheckResult:
    """
    检查股票是否涨跌停
    
    Args:
        code: 股票代码
        current_price: 当前价格
        prev_close: 前收盘价
        name: 股票名称 (用于判断ST)
        near_limit_threshold: 接近涨停/跌停的阈值 (默认2%)
    
    Returns:
        LimitCheckResult: 检查结果
    """
    if prev_close <= 0:
        return LimitCheckResult(
            code=code,
            limit_state=LimitState.NORMAL,
            market_board=MarketBoard.MAIN_BOARD,
            limit_ratio=0.10,
            prev_close=prev_close,
            limit_up_price=0.0,
            limit_down_price=0.0,
            current_price=current_price,
            can_buy=True,
            can_sell=True,
            reason="前收盘价为0，跳过检查"
        )
    
    board = classify_stock(code, name)
    ratio = board.value[1]
    limit_up, limit_down = calculate_limit_prices(prev_close, board)
    
    # 判断涨跌停状态
    current_ratio = (current_price / prev_close) - 1.0
    
    limit_state = LimitState.NORMAL
    can_buy = True
    can_sell = True
    reason = ""
    
    if abs(current_price - limit_up) < 0.01:
        # 涨停: 无法买入，可以卖出
        limit_state = LimitState.LIMIT_UP
        can_buy = False
        reason = f"{code} 涨停 (涨幅{current_ratio:.2%})，无法买入"
    elif abs(current_price - limit_down) < 0.01:
        # 跌停: 无法卖出，可以买入
        limit_state = LimitState.LIMIT_DOWN
        can_sell = False
        reason = f"{code} 跌停 (跌幅{current_ratio:.2%})，无法卖出"
    elif current_price >= limit_up * (1 - near_limit_threshold):
        # 接近涨停
        limit_state = LimitState.NEAR_LIMIT_UP
        can_buy = True
        reason = f"{code} 接近涨停 (距涨停价{((limit_up - current_price) / limit_up):.2%})"
    elif current_price <= limit_down * (1 + near_limit_threshold):
        # 接近跌停
        limit_state = LimitState.NEAR_LIMIT_DOWN
        can_sell = True
        reason = f"{code} 接近跌停 (距跌停价{((current_price - limit_down) / limit_down):.2%})"
    
    return LimitCheckResult(
        code=code,
        limit_state=limit_state,
        market_board=board,
        limit_ratio=ratio,
        prev_close=prev_close,
        limit_up_price=limit_up,
        limit_down_price=limit_down,
        current_price=current_price,
        can_buy=can_buy,
        can_sell=can_sell,
        reason=reason
    )


def check_liquidity(
    code: str,
    data: "pd.DataFrame",
    min_turnover_5d: float = 5000,       # 5日均额最低5000万
    min_volume_5d: float = 1000,          # 5日均成交量最低1000手
    min_turnover_ratio_5d: float = 1.0    # 5日均换手率最低1%
) -> LiquidityResult:
    """
    检查股票流动性
    
    Args:
        code: 股票代码
        data: 包含 OHLCV 数据的 DataFrame，需要有:
              - amount: 成交额 (元)
              - volume: 成交量 (手)
              - turnover_ratio: 换手率 (%)
              如果没有 turnover_ratio，会从 volume 和流通股本估算
        min_turnover_5d: 5日平均成交额最低阈值 (万元)
        min_volume_5d: 5日平均成交量最低阈值 (手)
        min_turnover_ratio_5d: 5日平均换手率最低阈值 (%)
    
    Returns:
        LiquidityResult: 流动性检查结果
    """
    import pandas as pd
    
    if data is None or len(data) < 5:
        return LiquidityResult(
            code=code,
            is_liquid=False,
            avg_turnover_5d=0,
            avg_volume_5d=0,
            turnover_ratio_5d=0,
            liquidity_score=0.0,
            reason=f"数据不足 (需要至少5个交易日，实际{len(data) if data is not None else 0}天)"
        )
    
    recent = data.tail(5)
    
    # 计算5日均值
    if "amount" in recent.columns:
        avg_turnover_wan = recent["amount"].mean() / 10000  # 转为万元
    else:
        close = recent.get("close", recent.get("Close", pd.Series([10] * 5)))
        volume = recent.get("volume", recent.get("Volume", pd.Series([10000] * 5)))
        avg_turnover_wan = (close * volume).mean() / 10000
    
    if "volume" in recent.columns:
        avg_volume = recent["volume"].mean()
    else:
        avg_volume = recent.get("Volume", pd.Series([10000] * 5)).mean()
    
    if "turnover_ratio" in recent.columns:
        avg_turnover_ratio = recent["turnover_ratio"].mean()
    elif "turnover" in recent.columns:
        avg_turnover_ratio = recent["turnover"].mean()
    else:
        # 无法计算换手率，假设流动性OK
        avg_turnover_ratio = 5.0  # 默认正常
    
    # 流动性评分 (0-1)
    score = 0.0
    if avg_turnover_wan > 0:
        turnover_score = min(avg_turnover_wan / (min_turnover_5d * 2), 1.0)
        score += turnover_score * 0.4
    if avg_volume > 0:
        volume_score = min(avg_volume / (min_volume_5d * 2), 1.0)
        score += volume_score * 0.3
    if avg_turnover_ratio > 0:
        ratio_score = min(avg_turnover_ratio / (min_turnover_ratio_5d * 2), 1.0)
        score += ratio_score * 0.3
    
    # 判断是否满足流动性标准
    reasons = []
    is_liquid = True
    
    if avg_turnover_wan < min_turnover_5d:
        is_liquid = False
        reasons.append(f"5日均额{avg_turnover_wan:.0f}万 < {min_turnover_5d:.0f}万")
    
    if avg_volume < min_volume_5d:
        is_liquid = False
        reasons.append(f"5日均量{avg_volume:.0f}手 < {min_volume_5d:.0f}手")
    
    if avg_turnover_ratio < min_turnover_ratio_5d:
        is_liquid = False
        reasons.append(f"5日均换手率{avg_turnover_ratio:.2f}% < {min_turnover_ratio_5d:.1f}%")
    
    reason = "; ".join(reasons) if reasons else "流动性正常"
    
    return LiquidityResult(
        code=code,
        is_liquid=is_liquid,
        avg_turnover_5d=avg_turnover_wan,
        avg_volume_5d=avg_volume,
        turnover_ratio_5d=avg_turnover_ratio,
        liquidity_score=score,
        reason=reason
    )


class PriceLimitAndLiquidityFilter:
    """
    涨跌停 + 流动性综合过滤器
    
    在回测和实盘中，每个交易信号都需要通过这个过滤器的检查。
    """
    
    def __init__(
        self,
        near_limit_threshold: float = 0.02,
        min_turnover_5d: float = 5000,
        min_volume_5d: float = 1000,
        min_turnover_ratio_5d: float = 1.0,
        reject_illiquid: bool = True,
        reject_limit_orders: bool = True
    ):
        """
        Args:
            near_limit_threshold: 接近涨跌停的阈值
            min_turnover_5d: 5日均额最低阈值 (万元)
            min_volume_5d: 5日均成交量最低阈值 (手)
            min_turnover_ratio_5d: 5日均换手率最低阈值 (%)
            reject_illiquid: 是否拒绝流动性不足的股票
            reject_limit_orders: 是否拒绝涨跌停时的下单
        """
        self.near_limit_threshold = near_limit_threshold
        self.min_turnover_5d = min_turnover_5d
        self.min_volume_5d = min_volume_5d
        self.min_turnover_ratio_5d = min_turnover_ratio_5d
        self.reject_illiquid = reject_illiquid
        self.reject_limit_orders = reject_limit_orders
    
    def can_buy(
        self,
        code: str,
        current_price: float,
        prev_close: float,
        stock_data: Optional["pd.DataFrame"] = None,
        name: str = ""
    ) -> Tuple[bool, str]:
        """
        检查是否可以买入
        
        Returns:
            (can_buy, reason)
        """
        # 涨跌停检查
        if self.reject_limit_orders:
            limit_result = check_price_limit(
                code, current_price, prev_close, name,
                self.near_limit_threshold
            )
            if not limit_result.can_buy:
                return False, limit_result.reason
            if limit_result.limit_state == LimitState.NEAR_LIMIT_UP:
                return False, f"{limit_result.reason}，追高风险，跳过买入"
        
        # 流动性检查
        if self.reject_illiquid and stock_data is not None:
            liq_result = check_liquidity(
                code, stock_data,
                self.min_turnover_5d, self.min_volume_5d,
                self.min_turnover_ratio_5d
            )
            if not liq_result.is_liquid:
                return False, f"{code} 流动性不足: {liq_result.reason}"
        
        return True, ""
    
    def can_sell(
        self,
        code: str,
        current_price: float,
        prev_close: float,
        name: str = ""
    ) -> Tuple[bool, str]:
        """
        检查是否可以卖出
        
        Returns:
            (can_sell, reason)
        """
        if self.reject_limit_orders:
            limit_result = check_price_limit(
                code, current_price, prev_close, name,
                self.near_limit_threshold
            )
            if not limit_result.can_sell:
                return False, limit_result.reason
        
        return True, ""
    
    def filter_stocks(
        self,
        stock_list: list,
        price_data: dict,  # {code: DataFrame}
        prev_closes: dict,  # {code: prev_close}
        names: dict = None,
        side: str = "buy"
    ) -> list:
        """
        批量过滤股票列表，移除涨跌停或流动性不足的股票
        
        Args:
            stock_list: 待检查的股票代码列表
            price_data: {code: DataFrame} 行情数据
            prev_closes: {code: prev_close} 前收盘价
            names: {code: name} 股票名称
            side: "buy" 或 "sell"
        
        Returns:
            过滤后的股票列表
        """
        names = names or {}
        filtered = []
        
        for code in stock_list:
            df = price_data.get(code)
            prev_close = prev_closes.get(code, 0)
            name = names.get(code, "")
            
            if df is None or len(df) < 1 or prev_close <= 0:
                continue
            
            current_price = df["close"].iloc[-1]
            
            if side == "buy":
                can, reason = self.can_buy(
                    code, current_price, prev_close, df, name
                )
                if can:
                    filtered.append(code)
            else:
                can, reason = self.can_sell(
                    code, current_price, prev_close, name
                )
                if can:
                    filtered.append(code)
        
        return filtered
