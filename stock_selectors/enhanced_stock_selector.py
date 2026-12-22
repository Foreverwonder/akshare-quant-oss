"""
增强选股策略
整合多维度评分系统
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
import numpy as np

from data.akshare_data import fetch_realtime_quotes, fetch_historical_data, get_index_components, fetch_stock_names
from strategy_framework import StockData


@dataclass
class StockScore:
    """股票评分"""
    code: str
    name: str
    trend_score: float = 0.0      # 趋势得分
    volume_score: float = 0.0     # 成交量得分
    momentum_score: float = 0.0   # 动量得分
    volatility_score: float = 0.0  # 波动性得分
    combined_score: float = 0.0   # 综合得分
    current_price: float = 0.0
    change_pct: float = 0.0

    def to_dict(self) -> Dict:
        return {
            'code': self.code,
            'name': self.name,
            'trend_score': round(self.trend_score, 2),
            'volume_score': round(self.volume_score, 2),
            'momentum_score': round(self.momentum_score, 2),
            'volatility_score': round(self.volatility_score, 2),
            'combined_score': round(self.combined_score, 2),
            'current_price': round(self.current_price, 2),
            'change_pct': round(self.change_pct, 2)
        }


class EnhancedStockSelector:
    """
    增强选股器

    多维度评分:
    1. 趋势得分 - 均线多头排列强度
    2. 成交量得分 - 成交量放大程度
    3. 动量得分 - 价格动量
    4. 波动性得分 - 波动率适中程度

    综合评分 = 趋势*0.4 + 成交量*0.2 + 动量*0.3 + 波动性*0.1
    """

    def __init__(
        self,
        top_n: int = 50,
        weights: Dict[str, float] = None
    ):
        self.top_n = top_n
        self.weights = weights or {
            'trend': 0.4,
            'volume': 0.2,
            'momentum': 0.3,
            'volatility': 0.1
        }
        self.selected_stocks: List[StockScore] = []

    def calculate_trend_score(self, df: pd.DataFrame) -> float:
        """
        计算趋势得分

        均线多头排列: MA5 > MA20 > MA60
        得分 = (MA5/MA20 - 1) * 100 + (MA20/MA60 - 1) * 50
        """
        if len(df) < 60:
            return 0.0

        close = df['close']
        ma5 = close.rolling(5).mean().iloc[-1]
        ma20 = close.rolling(20).mean().iloc[-1]
        ma60 = close.rolling(60).mean().iloc[-1]

        # 多头排列检查
        if ma5 <= ma20 or ma20 <= ma60:
            return 0.0

        # 计算强度
        strength = (ma5 / ma20 - 1) * 100 + (ma20 / ma60 - 1) * 50
        return max(0, strength)

    def calculate_volume_score(self, df: pd.DataFrame) -> float:
        """
        计算成交量得分

        成交量放大: 5日均量 > 20日均量 * ratio
        得分 = (vol_ma5 / vol_ma20 - 1) * 100
        """
        if len(df) < 20:
            return 0.0

        vol = df['volume']
        vol_ma5 = vol.rolling(5).mean().iloc[-1]
        vol_ma20 = vol.rolling(20).mean().iloc[-1]

        if vol_ma20 <= 0:
            return 0.0

        ratio = vol_ma5 / vol_ma20
        if ratio < 1.0:
            return 0.0

        # 适中放大最好, 太大量可能是出货
        score = min((ratio - 1) * 100, 100)
        return score

    def calculate_momentum_score(self, df: pd.DataFrame, period: int = 20) -> float:
        """
        计算动量得分

        近期涨幅越大，动量越强
        得分 = 涨幅% * 2 (上限100)
        """
        if len(df) < period + 1:
            return 0.0

        close = df['close']
        momentum = (close.iloc[-1] / close.iloc[-period] - 1) * 100
        return max(0, min(momentum * 2, 100))

    def calculate_volatility_score(self, df: pd.DataFrame, target_vol: float = 0.15) -> float:
        """
        计算波动性得分

        波动率适中最好
        目标波动率: 15% (年化)
        得分 = 1 - |实际波动率 - 目标波动率| / 目标波动率
        """
        if len(df) < 20:
            return 50.0

        close = df['close']
        returns = close.pct_change().dropna()
        volatility = returns.std() * np.sqrt(252)  # 年化波动率

        # 偏离越大，得分越低
        deviation = abs(volatility - target_vol) / target_vol
        score = max(0, (1 - deviation) * 100)
        return score

    def score_single_stock(self, code: str, df: pd.DataFrame = None) -> Optional[StockScore]:
        """
        对单只股票评分

        Args:
            code: 股票代码
            df: 历史数据(可选)

        Returns:
            股票评分或None
        """
        # 获取数据
        if df is None:
            df = fetch_historical_data(code, days=100)
        if df is None or len(df) < 60:
            return None

        # 获取名称和实时价格
        names = fetch_stock_names([code])
        name = names.get(code, code)

        quotes = fetch_realtime_quotes([code])
        quote = quotes.get(code, {})
        current_price = quote.get('price', df['close'].iloc[-1])
        change_pct = quote.get('change_pct', 0.0)

        # 计算各项得分
        trend_score = self.calculate_trend_score(df)
        volume_score = self.calculate_volume_score(df)
        momentum_score = self.calculate_momentum_score(df)
        volatility_score = self.calculate_volatility_score(df)

        # 综合评分
        combined = (
            trend_score * self.weights['trend'] +
            volume_score * self.weights['volume'] +
            momentum_score * self.weights['momentum'] +
            volatility_score * self.weights['volatility']
        )

        return StockScore(
            code=code,
            name=name,
            trend_score=trend_score,
            volume_score=volume_score,
            momentum_score=momentum_score,
            volatility_score=volatility_score,
            combined_score=combined,
            current_price=current_price,
            change_pct=change_pct
        )

    def select_stocks(
        self,
        codes: List[str] = None,
        min_score: float = 20.0,
        max_stocks: int = 20
    ) -> List[StockScore]:
        """
        选股

        Args:
            codes: 候选股票列表
            min_score: 最低综合评分
            max_stocks: 最大返回数量

        Returns:
            评分列表(按综合评分降序)
        """
        if codes is None:
            codes = get_index_components()

        print(f"\n[{self.__class__.__name__}] 开始评分选股...")
        print(f"  候选股票: {len(codes)} 只")
        print(f"  最低评分: {min_score}")
        print(f"  最大数量: {max_stocks}")

        scores = []
        for code in codes[:self.top_n]:
            score = self.score_single_stock(code)
            if score and score.combined_score >= min_score:
                scores.append(score)

        # 按综合评分排序
        scores.sort(key=lambda x: x.combined_score, reverse=True)

        result = scores[:max_stocks]
        self.selected_stocks = result

        print(f"  通过筛选: {len(result)} 只")

        return result

    def get_top_stocks(
        self,
        method: str = 'combined',
        top: int = 10,
        codes: List[str] = None
    ) -> List[StockScore]:
        """
        获取最佳股票

        Args:
            method: 排序方法 (combined/trend/volume/momentum)
            top: 返回数量
            codes: 候选股票

        Returns:
            股票列表
        """
        if not self.selected_stocks:
            self.select_stocks(codes)

        scores = self.selected_stocks.copy()

        if method == 'trend':
            scores.sort(key=lambda x: x.trend_score, reverse=True)
        elif method == 'volume':
            scores.sort(key=lambda x: x.volume_score, reverse=True)
        elif method == 'momentum':
            scores.sort(key=lambda x: x.momentum_score, reverse=True)
        else:  # combined
            scores.sort(key=lambda x: x.combined_score, reverse=True)

        return scores[:top]

    def print_scores(self, stocks: List[StockScore] = None):
        """打印评分结果"""
        if stocks is None:
            stocks = self.selected_stocks

        print(f"\n{'='*80}")
        print(f"{'代码':<8} {'名称':<10} {'趋势':>8} {'成交量':>8} {'动量':>8} {'波动':>8} {'综合':>8}")
        print(f"{'-'*80}")

        for s in stocks:
            print(f"{s.code:<8} {s.name:<10} "
                  f"{s.trend_score:>8.2f} {s.volume_score:>8.2f} "
                  f"{s.momentum_score:>8.2f} {s.volatility_score:>8.2f} "
                  f"{s.combined_score:>8.2f}")

        print(f"{'='*80}")


class HybridStockSelector:
    """
    混合选股器

    结合多个选股器的结果
    """

    def __init__(self):
        self.enhanced_selector = EnhancedStockSelector()
        self.scores: List[StockScore] = []

    def select_hybrid(
        self,
        codes: List[str] = None,
        top_n: int = 10
    ) -> List[Dict]:
        """
        混合选股

        综合趋势、成交量、动量三个维度的评分
        """
        if codes is None:
            codes = get_index_components()

        print(f"\n[HybridStockSelector] 混合选股...")
        print(f"  候选股票: {len(codes)} 只")

        # 获取增强评分
        self.scores = self.enhanced_selector.select_stocks(
            codes=codes,
            min_score=15.0,
            max_stocks=30
        )

        # 转换为结果格式
        result = []
        for score in self.scores[:top_n]:
            result.append({
                'code': score.code,
                'name': score.name,
                'strength': score.combined_score,
                'trend_strength': score.trend_score,
                'volume_ratio': score.volume_score,
                'momentum': score.momentum_score,
                'current_price': score.current_price,
                'change_pct': score.change_pct
            })

        print(f"  最终选出: {len(result)} 只")

        return result


def demo():
    """演示"""
    from stock_pool import StockPool

    print("=" * 80)
    print("增强选股策略演示")
    print("=" * 80)

    # 获取候选股票
    pool = StockPool()
    codes = pool.get_codes('blue_chip')[:10]

    # 增强选股器
    selector = EnhancedStockSelector(
        weights={
            'trend': 0.4,
            'volume': 0.2,
            'momentum': 0.3,
            'volatility': 0.1
        }
    )

    # 选股
    scores = selector.select_stocks(codes, min_score=10.0, max_stocks=10)

    # 打印结果
    selector.print_scores(scores)

    # 按不同维度排序
    print("\n按趋势得分排序:")
    top_trend = selector.get_top_stocks('trend', 5)
    for s in top_trend:
        print(f"  {s.code} {s.name}: 趋势={s.trend_score:.2f}")

    print("\n按动量得分排序:")
    top_momentum = selector.get_top_stocks('momentum', 5)
    for s in top_momentum:
        print(f"  {s.code} {s.name}: 动量={s.momentum_score:.2f}")

    # 混合选股
    print("\n" + "=" * 80)
    print("混合选股演示")
    print("=" * 80)

    hybrid = HybridStockSelector()
    result = hybrid.select_hybrid(codes, top_n=5)

    print("\n混合选股结果:")
    for i, s in enumerate(result, 1):
        print(f"  {i}. {s['code']} {s['name']}")
        print(f"     综合={s['strength']:.2f}, 趋势={s['trend_strength']:.2f}, "
              f"动量={s['momentum']:.2f}, 涨跌={s['change_pct']:.2f}%")


if __name__ == '__main__':
    demo()
