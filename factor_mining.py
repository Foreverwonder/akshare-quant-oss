"""
因子挖掘与信号优化模块 (Factor Mining & Signal Optimization)

Phase 4: 因子挖掘与信号优化

功能:
1. 因子库 - 价值、动量、质量、情绪因子
2. 因子有效性分析
3. 多因子组合优化
4. 信号增强与优化
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from enum import Enum


# ========== 因子类型枚举 ==========

class FactorType(Enum):
    """因子类型"""
    VALUE = "value"           # 价值因子
    MOMENTUM = "momentum"     # 动量因子
    QUALITY = "quality"       # 质量因子
    VOLATILITY = "volatility" # 波动率因子
    SENTIMENT = "sentiment"   # 情绪因子
    SIZE = "size"            # 规模因子
    GROWTH = "growth"        # 成长因子


@dataclass
class Factor:
    """因子定义"""
    name: str                 # 因子名称
    type: FactorType          # 因子类型
    description: str           # 因子描述
    weight: float = 1.0      # 因子权重
    direction: int = 1        # 因子方向 (1=正向, -1=反向)


@dataclass
class FactorValue:
    """因子值"""
    code: str                 # 股票代码
    date: str                 # 日期
    factor_name: str          # 因子名称
    raw_value: float          # 原始值
    normalized_value: float   # 标准化值 (z-score)
    percentile: float         # 百分位排名


@dataclass
class FactorReturn:
    """因子收益分析"""
    factor_name: str          # 因子名称
    period: str               # 分析周期
    ic: float                # Information Coefficient
    ir: float                # Information Ratio
    long_short_return: float  # 多空组合收益
    top_quantile_return: float  # Top组收益
    bottom_quantile_return: float  # Bottom组收益
    turnover: float           # 换手率


# ========== 内置因子库 ==========

class FactorLibrary:
    """
    内置因子库

    包含:
    - 价值因子: PE, PB, PS, PCF
    - 动量因子: 20日/60日/120日动量, RSI
    - 质量因子: ROE, ROA, 资产负债率
    - 波动率因子: 20日/60日波动率
    - 情绪因子: 成交量变化, 均线偏离
    """

    # 价值因子
    VALUE_FACTORS = {
        'pe': Factor('pe', FactorType.VALUE, '市盈率 (PE)', direction=-1),
        'pb': Factor('pb', FactorType.VALUE, '市净率 (PB)', direction=-1),
        'ps': Factor('ps', FactorType.VALUE, '市销率 (PS)', direction=-1),
        'pcf': Factor('pcf', FactorType.VALUE, '现金流比率', direction=-1),
    }

    # 动量因子
    MOMENTUM_FACTORS = {
        'momentum_20d': Factor('momentum_20d', FactorType.MOMENTUM, '20日动量', direction=1),
        'momentum_60d': Factor('momentum_60d', FactorType.MOMENTUM, '60日动量', direction=1),
        'momentum_120d': Factor('momentum_120d', FactorType.MOMENTUM, '120日动量', direction=1),
        'rsi': Factor('rsi', FactorType.MOMENTUM, 'RSI指标', direction=1),
        'macd_signal': Factor('macd_signal', FactorType.MOMENTUM, 'MACD信号', direction=1),
    }

    # 质量因子
    QUALITY_FACTORS = {
        'roe': Factor('roe', FactorType.QUALITY, '净资产收益率 (ROE)', direction=1),
        'roa': Factor('roa', FactorType.QUALITY, '资产收益率 (ROA)', direction=1),
        'debt_ratio': Factor('debt_ratio', FactorType.QUALITY, '资产负债率', direction=-1),
        'gross_margin': Factor('gross_margin', FactorType.QUALITY, '毛利率', direction=1),
        'net_margin': Factor('net_margin', FactorType.QUALITY, '净利率', direction=1),
    }

    # 波动率因子
    VOLATILITY_FACTORS = {
        'volatility_20d': Factor('volatility_20d', FactorType.VOLATILITY, '20日波动率', direction=-1),
        'volatility_60d': Factor('volatility_60d', FactorType.VOLATILITY, '60日波动率', direction=-1),
        'beta': Factor('beta', FactorType.VOLATILITY, 'Beta系数', direction=0),  # 中性
        '残差波动率': Factor('residual_vol', FactorType.VOLATILITY, '残差波动率', direction=-1),
    }

    # 情绪因子
    SENTIMENT_FACTORS = {
        'volume_ratio': Factor('volume_ratio', FactorType.SENTIMENT, '成交量比', direction=1),
        'ma偏离度': Factor('ma_deviation', FactorType.SENTIMENT, '均线偏离度', direction=1),
        '价格位置': Factor('price_position', FactorType.SENTIMENT, '价格位置', direction=1),
        '突破信号': Factor('breakout', FactorType.SENTIMENT, '价格突破', direction=1),
    }

    # 成长因子
    GROWTH_FACTORS = {
        'revenue_growth': Factor('revenue_growth', FactorType.GROWTH, '营收增长率', direction=1),
        'profit_growth': Factor('profit_growth', FactorType.GROWTH, '利润增长率', direction=1),
        'eps_growth': Factor('eps_growth', FactorType.GROWTH, 'EPS增长率', direction=1),
    }

    # 全部因子
    ALL_FACTORS = {
        **VALUE_FACTORS,
        **MOMENTUM_FACTORS,
        **QUALITY_FACTORS,
        **VOLATILITY_FACTORS,
        **SENTIMENT_FACTORS,
        **GROWTH_FACTORS
    }

    @classmethod
    def get_factor(cls, name: str) -> Optional[Factor]:
        """获取因子定义"""
        return cls.ALL_FACTORS.get(name)

    @classmethod
    def get_factors_by_type(cls, factor_type: FactorType) -> Dict[str, Factor]:
        """按类型获取因子"""
        return {k: v for k, v in cls.ALL_FACTORS.items() if v.type == factor_type}


# ========== 因子计算器 ==========

class FactorCalculator:
    """
    因子计算器

    从市场数据计算各种因子值
    """

    @staticmethod
    def calculate_pe(close_price: float, earnings_per_share: float) -> float:
        """计算PE"""
        if earnings_per_share <= 0:
            return 100.0  # 默认高PE
        return close_price / earnings_per_share

    @staticmethod
    def calculate_pb(close_price: float, book_value_per_share: float) -> float:
        """计算PB"""
        if book_value_per_share <= 0:
            return 10.0  # 默认高PB
        return close_price / book_value_per_share

    @staticmethod
    def calculate_ps(close_price: float, revenue_per_share: float) -> float:
        """计算PS"""
        if revenue_per_share <= 0:
            return 10.0
        return close_price / revenue_per_share

    @staticmethod
    def calculate_momentum(prices: pd.Series, period: int = 20) -> float:
        """计算动量"""
        if len(prices) < period:
            return 0.0
        return (prices.iloc[-1] / prices.iloc[-period] - 1) * 100

    @staticmethod
    def calculate_rsi(prices: pd.Series, period: int = 14) -> float:
        """计算RSI"""
        if len(prices) < period + 1:
            return 50.0

        deltas = prices.diff()
        gains = deltas.where(deltas > 0, 0).rolling(period).mean()
        losses = (-deltas.where(deltas < 0, 0)).rolling(period).mean()

        if losses.iloc[-1] == 0:
            return 100.0
        rs = gains.iloc[-1] / losses.iloc[-1]
        return 100 - (100 / (1 + rs))

    @staticmethod
    def calculate_volatility(prices: pd.Series, period: int = 20) -> float:
        """计算波动率"""
        if len(prices) < period:
            return 0.0
        returns = prices.pct_change().dropna()
        return returns.tail(period).std() * np.sqrt(252) * 100

    @staticmethod
    def calculate_macd(
        prices: pd.Series,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9
    ) -> Tuple[float, float, float]:
        """
        计算MACD

        Returns:
            (macd_line, signal_line, histogram)
        """
        if len(prices) < slow:
            return 0.0, 0.0, 0.0

        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line

        return macd_line.iloc[-1], signal_line.iloc[-1], histogram.iloc[-1]

    @staticmethod
    def calculate_volume_ratio(volumes: pd.Series, period: int = 5) -> float:
        """计算成交量比"""
        if len(volumes) < period:
            return 1.0
        return volumes.iloc[-1] / volumes.tail(period).mean()

    @staticmethod
    def calculate_ma_deviation(prices: pd.Series, ma_period: int = 20) -> float:
        """计算均线偏离度"""
        if len(prices) < ma_period:
            return 0.0
        ma = prices.rolling(ma_period).mean().iloc[-1]
        return (prices.iloc[-1] / ma - 1) * 100

    @staticmethod
    def calculate_price_position(prices: pd.Series, period: int = 60) -> float:
        """计算价格位置"""
        if len(prices) < period:
            return 0.5
        recent = prices.tail(period)
        min_price = recent.min()
        max_price = recent.max()
        if max_price == min_price:
            return 0.5
        return (prices.iloc[-1] - min_price) / (max_price - min_price)

    @staticmethod
    def calculate_all_factors(
        df: pd.DataFrame,
        financial_data: Dict = None
    ) -> Dict[str, float]:
        """
        计算所有可计算的因子

        Args:
            df: 价格/成交量数据 (需要有 close, volume 列)
            financial_data: 财务数据 (可选, 包含 pe, pb, roe 等)

        Returns:
            因子名 -> 因子值 的字典
        """
        factors = {}

        if 'close' not in df.columns:
            return factors

        prices = df['close']
        volumes = df.get('volume', pd.Series([1] * len(prices)))

        # 动量因子
        factors['momentum_20d'] = FactorCalculator.calculate_momentum(prices, 20)
        factors['momentum_60d'] = FactorCalculator.calculate_momentum(prices, 60)
        factors['momentum_120d'] = FactorCalculator.calculate_momentum(prices, 120)
        factors['rsi'] = FactorCalculator.calculate_rsi(prices, 14)

        # MACD
        macd, signal, hist = FactorCalculator.calculate_macd(prices)
        factors['macd_signal'] = hist  # MACD柱状图作为信号

        # 波动率因子
        factors['volatility_20d'] = FactorCalculator.calculate_volatility(prices, 20)
        factors['volatility_60d'] = FactorCalculator.calculate_volatility(prices, 60)

        # 情绪因子
        factors['volume_ratio'] = FactorCalculator.calculate_volume_ratio(volumes, 5)
        factors['ma_deviation'] = FactorCalculator.calculate_ma_deviation(prices, 20)
        factors['price_position'] = FactorCalculator.calculate_price_position(prices, 60)

        # 如果有财务数据
        if financial_data:
            if 'pe' in financial_data:
                factors['pe'] = financial_data['pe']
            if 'pb' in financial_data:
                factors['pb'] = financial_data['pb']
            if 'roe' in financial_data:
                factors['roe'] = financial_data['roe']
            if 'debt_ratio' in financial_data:
                factors['debt_ratio'] = financial_data['debt_ratio']

        return factors


# ========== 因子组合器 ==========

class FactorCombinator:
    """
    因子组合器

    功能:
    1. 多因子等权组合
    2. 多因子加权组合
    3. 因子IC/IR分析
    4. 因子有效性检验
    """

    @staticmethod
    def equal_weight_combine(factors: Dict[str, float]) -> float:
        """
        等权组合因子

        将所有因子等权平均
        """
        if not factors:
            return 0.0
        return np.mean(list(factors.values()))

    @staticmethod
    def weighted_combine(
        factors: Dict[str, float],
        weights: Dict[str, float]
    ) -> float:
        """
        加权组合因子

        Args:
            factors: 因子名 -> 因子值
            weights: 因子名 -> 权重
        """
        if not factors:
            return 0.0

        total_weight = 0.0
        weighted_sum = 0.0

        for name, value in factors.items():
            weight = weights.get(name, 1.0)
            weighted_sum += value * weight
            total_weight += weight

        if total_weight == 0:
            return 0.0
        return weighted_sum / total_weight

    @staticmethod
    def normalize_factors(factors: Dict[str, float]) -> Dict[str, float]:
        """
        标准化因子 (Z-score)

        (x - mean) / std
        """
        if not factors:
            return {}

        values = list(factors.values())
        mean_val = np.mean(values)
        std_val = np.std(values)

        if std_val == 0:
            return {k: 0.0 for k in factors}

        return {k: (v - mean_val) / std_val for k, v in factors.items()}

    @staticmethod
    def rank_normalize(factors: Dict[str, float]) -> Dict[str, float]:
        """
        排名标准化 (0-1)

        按因子值排名，返回排名百分位
        """
        if not factors:
            return {}

        sorted_items = sorted(factors.items(), key=lambda x: x[1])
        n = len(sorted_items)

        return {
            k: (i + 1) / n
            for i, (k, v) in enumerate(sorted_items)
        }

    @staticmethod
    def calculate_ic(
        factor_values: pd.Series,
        forward_returns: pd.Series
    ) -> float:
        """
        计算Information Coefficient (IC)

        IC = corr(factor, forward_return)
        """
        if len(factor_values) != len(forward_returns):
            return 0.0

        valid_mask = ~(factor_values.isna() | forward_returns.isna())
        if valid_mask.sum() < 10:
            return 0.0

        return factor_values[valid_mask].corr(forward_returns[valid_mask])

    @staticmethod
    def calculate_ir(
        factor_values: pd.Series,
        forward_returns: pd.Series,
        periods: int = 12
    ) -> float:
        """
        计算Information Ratio (IR)

        IR = mean(IC) / std(IC)
        """
        if len(factor_values) < periods:
            return 0.0

        # 计算滚动IC
        ic_values = []
        for i in range(periods, len(factor_values)):
            ic = FactorCombinator.calculate_ic(
                factor_values.iloc[:i],
                forward_returns.iloc[:i]
            )
            ic_values.append(ic)

        if not ic_values:
            return 0.0

        ic_series = pd.Series(ic_values)
        mean_ic = ic_series.mean()
        std_ic = ic_series.std()

        if std_ic == 0:
            return 0.0

        return mean_ic / std_ic


# ========== 信号增强器 ==========

class SignalEnhancer:
    """
    信号增强器

    功能:
    1. 多因子信号聚合
    2. 信号置信度计算
    3. 信号过滤与确认
    4. 动态权重调整
    """

    @staticmethod
    def aggregate_signals(
        factor_scores: Dict[str, float],
        factor_weights: Dict[str, float] = None
    ) -> float:
        """
        聚合多因子信号为综合得分

        Args:
            factor_scores: 因子名 -> 因子得分
            factor_weights: 因子名 -> 权重 (可选)

        Returns:
            综合得分 (-1 到 1)
        """
        if not factor_scores:
            return 0.0

        if factor_weights is None:
            # 等权
            return np.mean(list(factor_scores.values()))

        # 加权
        weighted_sum = sum(
            score * factor_weights.get(name, 1.0)
            for name, score in factor_scores.items()
        )
        total_weight = sum(factor_weights.values())

        if total_weight == 0:
            return 0.0

        return weighted_sum / total_weight

    @staticmethod
    def signal_confidence(
        aggregated_score: float,
        factor_count: int,
        consensus_ratio: float = 0.6
    ) -> float:
        """
        计算信号置信度

        Args:
            aggregated_score: 综合得分
            factor_count: 有效因子数量
            consensus_ratio: 因子一致率阈值

        Returns:
            置信度 (0 到 1)
        """
        if factor_count == 0:
            return 0.0

        # 方向一致性
        direction_count = sum(1 for v in [aggregated_score] if abs(v) > 0.1)
        consistency = direction_count / factor_count

        # 信号强度
        strength = min(abs(aggregated_score), 1.0)

        # 综合置信度
        confidence = consistency * strength * np.log(factor_count + 1) / np.log(10)

        return min(max(confidence, 0.0), 1.0)

    @staticmethod
    def filter_signals(
        signals: List[Tuple[str, float, float]],
        min_confidence: float = 0.3,
        min_score: float = 0.1
    ) -> List[Tuple[str, float, float]]:
        """
        过滤低质量信号

        Args:
            signals: [(信号类型, 得分, 置信度), ...]
            min_confidence: 最低置信度
            min_score: 最低得分

        Returns:
            过滤后的信号列表
        """
        filtered = []

        for signal_type, score, confidence in signals:
            if abs(score) < min_score:
                continue
            if confidence < min_confidence:
                continue
            filtered.append((signal_type, score, confidence))

        # 按置信度排序
        filtered.sort(key=lambda x: x[2], reverse=True)

        return filtered

    @staticmethod
    def generate_enhanced_signals(
        factors: Dict[str, float],
        price_data: pd.DataFrame,
        factor_weights: Dict[str, float] = None
    ) -> Dict[str, any]:
        """
        生成增强型信号

        综合考虑:
        1. 多因子聚合得分
        2. 技术指标确认
        3. 信号置信度
        4. 市场环境
        """
        # 聚合因子得分
        agg_score = SignalEnhancer.aggregate_signals(factors, factor_weights)

        # 技术指标确认
        signals = []
        confidence = SignalEnhancer.signal_confidence(agg_score, len(factors))

        # RSI确认
        if 'rsi' in factors:
            rsi = factors['rsi']
            if rsi < 30 and agg_score > 0:
                signals.append(('RSI超卖确认', 0.1, 0.8))
            elif rsi > 70 and agg_score < 0:
                signals.append(('RSI超买确认', -0.1, 0.8))

        # 动量确认
        if 'momentum_20d' in factors and 'momentum_60d' in factors:
            m20 = factors['momentum_20d']
            m60 = factors['momentum_60d']
            if m20 > 0 and m60 > 0 and agg_score > 0:
                signals.append(('动量趋势确认', 0.15, 0.7))
            elif m20 < 0 and m60 < 0 and agg_score < 0:
                signals.append(('动量下降确认', -0.15, 0.7))

        # 成交量确认
        if 'volume_ratio' in factors:
            vr = factors['volume_ratio']
            if vr > 1.5 and abs(agg_score) > 0.2:
                signals.append(('成交量放大确认', 0.1 * np.sign(agg_score), 0.6))

        # 最终信号
        if agg_score > 0.2 and confidence > 0.4:
            signal = 'BUY'
        elif agg_score < -0.2 and confidence > 0.4:
            signal = 'SELL'
        else:
            signal = 'HOLD'

        return {
            'signal': signal,
            'score': agg_score,
            'confidence': confidence,
            'confirmations': signals,
            'factors': factors
        }


# ========== 演示函数 ==========

def demo():
    """演示"""
    print("=" * 60)
    print("Phase 4: Factor Mining & Signal Optimization")
    print("=" * 60)

    # 创建模拟数据
    dates = pd.date_range(end=datetime.now(), periods=120)
    np.random.seed(42)

    close_prices = pd.Series(
        100 + np.cumsum(np.random.randn(120) * 2),
        index=dates
    )
    volumes = pd.Series(
        1000000 + np.random.randn(120) * 100000,
        index=dates
    )

    df = pd.DataFrame({
        'close': close_prices,
        'volume': volumes
    })

    print("\n[因子计算]")
    factors = FactorCalculator.calculate_all_factors(df)
    for name, value in factors.items():
        print(f"  {name}: {value:.2f}")

    print("\n[因子标准化]")
    normalized = FactorCombinator.normalize_factors(factors)
    for name, value in normalized.items():
        print(f"  {name}: {value:.3f}")

    print("\n[因子排名]")
    ranked = FactorCombinator.rank_normalize(factors)
    for name, value in ranked.items():
        print(f"  {name}: {value:.2%}")

    print("\n[信号增强]")
    enhancer = SignalEnhancer()
    result = enhancer.generate_enhanced_signals(factors, df)
    print(f"  信号: {result['signal']}")
    print(f"  得分: {result['score']:.3f}")
    print(f"  置信度: {result['confidence']:.2%}")
    print(f"  确认信号: {len(result['confirmations'])} 个")
    for conf in result['confirmations']:
        print(f"    - {conf[0]}: {conf[1]:.2f} (置信度 {conf[2]:.2%})")

    print("\n[因子库]")
    print(f"  价值因子: {list(FactorLibrary.VALUE_FACTORS.keys())}")
    print(f"  动量因子: {list(FactorLibrary.MOMENTUM_FACTORS.keys())}")
    print(f"  质量因子: {list(FactorLibrary.QUALITY_FACTORS.keys())}")
    print(f"  波动率因子: {list(FactorLibrary.VOLATILITY_FACTORS.keys())}")
    print(f"  情绪因子: {list(FactorLibrary.SENTIMENT_FACTORS.keys())}")


if __name__ == '__main__':
    demo()
