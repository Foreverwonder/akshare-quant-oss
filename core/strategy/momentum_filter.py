"""
Momentum Filter Strategy
=========================
动量过滤策略 - 基于市场整体动量过滤个股交易信号
只有在市场整体动量为正时才允许买入信号输出
"""

from typing import List, Dict, Optional, Tuple
import pandas as pd
import numpy as np

from .base import BaseStrategy, StockData


class MarketMomentumCalculator:
    """市场整体动量计算器"""

    def __init__(self, lookback_period: int = 20, benchmark_code: str = "510300"):
        self.lookback_period = lookback_period
        self.benchmark_code = benchmark_code
        self._momentum_cache: Dict[str, float] = {}

    def calculate_momentum(self, df: pd.DataFrame) -> float:
        """计算动量指标（基于价格变化率）
        
        Args:
            df: 包含 'close' 列的 DataFrame
        
        Returns:
            动量值（百分比），正数表示上涨动量，负数表示下跌动量
        """
        if len(df) < self.lookback_period:
            return 0.0
        
        close = df['close'].dropna()
        if len(close) < self.lookback_period:
            return 0.0
        
        current_price = close.iloc[-1]
        past_price = close.iloc[-self.lookback_period]
        
        if pd.isna(current_price) or pd.isna(past_price) or past_price == 0:
            return 0.0
        
        momentum = ((current_price - past_price) / past_price) * 100
        
        # 检测异常值
        if not np.isfinite(momentum):
            return 0.0
        
        return momentum

    def is_bullish_momentum(self, df: pd.DataFrame, threshold: float = 0.0) -> bool:
        """判断是否处于多头动量环境"""
        momentum = self.calculate_momentum(df)
        return momentum > threshold

    def get_momentum_strength(self, df: pd.DataFrame) -> str:
        """获取动量强度等级"""
        momentum = self.calculate_momentum(df)
        if momentum > 5:
            return "STRONG_BULL"
        elif momentum > 0:
            return "WEAK_BULL"
        elif momentum > -5:
            return "WEAK_BEAR"
        else:
            return "STRONG_BEAR"


class MomentumFilteredStrategy(BaseStrategy):
    """动量过滤策略
    
    核心逻辑：
    1. 计算市场整体动量（通过基准标的，如沪深300ETF）
    2. 只有在市场多头环境下才输出个股的买入信号
    3. 卖出信号不受动量过滤限制（及时止损/止盈）
    
    这样可以避免在市场下跌趋势中逆势买入，提高策略的胜率。
    """

    def __init__(
        self,
        wrapped_strategy: Optional[BaseStrategy] = None,
        lookback_period: int = 20,
        benchmark_code: str = "510300",
        momentum_threshold: float = 0.0,
        allow_sell_in_bear: bool = True,
        name: str = "动量过滤策略"
    ):
        super().__init__(name)
        self.wrapped_strategy = wrapped_strategy
        self.lookback_period = lookback_period
        self.benchmark_code = benchmark_code
        self.momentum_threshold = momentum_threshold
        self.allow_sell_in_bear = allow_sell_in_bear
        
        self.momentum_calc = MarketMomentumCalculator(
            lookback_period=lookback_period,
            benchmark_code=benchmark_code
        )
        
        self._benchmark_data: Optional[pd.DataFrame] = None
        self._current_momentum: float = 0.0
        self._momentum_strength: str = "UNKNOWN"

    def set_benchmark_data(self, df: pd.DataFrame):
        """设置基准数据（市场整体数据，用于计算市场动量）"""
        self._benchmark_data = df
        self._current_momentum = self.momentum_calc.calculate_momentum(df)
        self._momentum_strength = self.momentum_calc.get_momentum_strength(df)

    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """先通过wrapped策略选股，再用动量过滤"""
        if self.wrapped_strategy is None:
            return []
        
        # 委托给包装策略选股
        raw_selected = self.wrapped_strategy.select_stocks(market_data)
        
        # 动量过滤：只有在市场多头时才允许做多
        if self._momentum_strength in ("STRONG_BULL", "WEAK_BULL"):
            return raw_selected
        elif self._momentum_strength == "UNKNOWN":
            # 未知状态，保守返回全部候选（不阻止交易）
            return raw_selected
        else:
            # 市场空头，只返回空列表（不建新仓）
            return []

    def generate_signals(
        self,
        code: str,
        df: pd.DataFrame,
        market_df: Optional[pd.DataFrame] = None
    ) -> List[str]:
        """生成信号：个股信号 + 市场动量过滤
        
        Args:
            code: 股票代码
            df: 个股数据
            market_df: 市场基准数据（可选，如果不提供则用已设置的benchmark_data）
        """
        if market_df is not None:
            self.set_benchmark_data(market_df)
        
        # 如果有包装策略，先获取其信号
        if self.wrapped_strategy is not None:
            raw_signals = self.wrapped_strategy.generate_signals(code, df)
        else:
            raw_signals = ['HOLD']
        
        # 应用动量过滤
        return self._apply_momentum_filter(raw_signals, code, df)

    def _apply_momentum_filter(
        self,
        raw_signals: List[str],
        code: str,
        df: pd.DataFrame
    ) -> List[str]:
        """应用动量过滤逻辑"""
        filtered = []
        
        for signal in raw_signals:
            if signal == 'BUY':
                # 买入信号需要市场动量确认
                if self._momentum_strength in ("STRONG_BULL", "WEAK_BULL"):
                    filtered.append('BUY')
                elif self._momentum_strength == "UNKNOWN":
                    # 动量未知时保守放行（已计算过基准动量）
                    if self._current_momentum > self.momentum_threshold:
                        filtered.append('BUY')
                    else:
                        filtered.append('HOLD')
                else:
                    # 市场空头，BUY降级为HOLD
                    filtered.append('HOLD')
                    
            elif signal == 'SELL':
                # 卖出信号不限制（允许及时止损/止盈）
                if self.allow_sell_in_bear or self._momentum_strength in ("STRONG_BULL", "WEAK_BULL"):
                    filtered.append('SELL')
                else:
                    # 空头市场不强制卖出（持有观望）
                    filtered.append('HOLD')
            else:
                filtered.append('HOLD')
        
        return filtered

    def get_current_market_regime(self) -> Tuple[float, str]:
        """获取当前市场状态"""
        return (self._current_momentum, self._momentum_strength)

    def calculate_portfolio_momentum_filter(
        self,
        positions: Dict[str, pd.DataFrame],
        benchmark_df: pd.DataFrame
    ) -> Dict[str, str]:
        """为整个持仓组合计算动量过滤后的信号
        
        Args:
            positions: code -> DataFrame 持仓数据
            benchmark_df: 市场基准数据
        
        Returns:
            code -> 信号 过滤后的持仓信号
        """
        self.set_benchmark_data(benchmark_df)
        regime = self._momentum_strength
        
        result = {}
        for code, df in positions.items():
            if regime in ("STRONG_BULL", "WEAK_BULL"):
                result[code] = 'HOLD'  # 继续持有
            else:
                # 市场转空，检查是否需要止损
                result[code] = 'SELL' if self.allow_sell_in_bear else 'HOLD'
        
        return result
