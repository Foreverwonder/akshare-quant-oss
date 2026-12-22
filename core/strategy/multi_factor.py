"""
Multi-Factor Strategy
====================
多因子选股策略
"""

from typing import List, Dict
import pandas as pd

from .base import BaseStrategy, StockData


class MultiFactorStrategy(BaseStrategy):
    """多因子选股策略"""

    def __init__(self, factors: List[str] = None):
        super().__init__("多因子策略")
        self.factors = factors or ['value', 'momentum', 'quality']

    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """多因子评分选股"""
        scores = {}
        for code, stock in market_data.items():
            if len(stock.data) < 20:
                continue
            score = self._calculate_factor_score(stock.data)
            scores[code] = score
        sorted_codes = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [code for code, _ in sorted_codes[:10]]

    def _calculate_factor_score(self, df: pd.DataFrame) -> float:
        """计算因子得分"""
        close = df['close']
        volume = df.get('volume', pd.Series([1]*len(close)))

        momentum = (close.iloc[-1] / close.iloc[-20] - 1) if len(close) >= 20 else 0
        price_position = close.iloc[-1] / close.iloc[-20:].max() if len(close) >= 20 else 0.5
        vol_ratio = volume.iloc[-1] / volume.iloc[-5:].mean() if len(volume) >= 5 else 1

        return momentum * 0.4 + price_position * 0.3 + min(vol_ratio, 2) / 2 * 0.3

    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        """
        基于因子得分的信号 - 使用向量化滚动窗口计算得分MA交叉
        - 得分上穿其60日均线 → BUY
        - 得分下穿其60日均线 → SELL
        - 其他情况 → HOLD
        """
        if len(df) < 65:
            return ['HOLD']

        close = df['close']
        volume = df.get('volume', pd.Series([1] * len(close)))

        # 向量化计算各因子（与_calculate_factor_score逻辑一致）
        # 动量因子：20日收益率
        momentum = close.pct_change(20, fill_method=None)

        # 价值因子：价格位置（当前价/20日最高）
        rolling_max_20 = close.rolling(window=20, min_periods=20).max()
        price_position = close / rolling_max_20

        # 质量因子：成交量放大
        vol_mean_5 = volume.rolling(window=5, min_periods=5).mean()
        vol_ratio = volume / vol_mean_5
        vol_ratio = vol_ratio.clip(upper=2)

        # 组合因子得分
        score = momentum * 0.4 + price_position * 0.3 + (vol_ratio / 2) * 0.3

        # 取有效得分的最后60个点计算MA（与原逻辑一致，scores长度为n-60+1）
        valid_scores = score.iloc[59:].reset_index(drop=True)
        if len(valid_scores) < 5:
            return ['HOLD']

        ma_period = min(20, len(valid_scores) // 2)
        score_ma = valid_scores.rolling(ma_period).mean()

        curr_score = valid_scores.iloc[-1]
        prev_score = valid_scores.iloc[-2]
        curr_ma = score_ma.iloc[-1]
        prev_ma = score_ma.iloc[-2]

        if pd.isna(curr_ma) or pd.isna(prev_ma):
            return ['HOLD']

        # 金叉：得分上穿MA
        if prev_score <= prev_ma and curr_score > curr_ma:
            return ['BUY']
        # 死叉：得分下穿MA
        elif prev_score >= prev_ma and curr_score < curr_ma:
            return ['SELL']
        return ['HOLD']
