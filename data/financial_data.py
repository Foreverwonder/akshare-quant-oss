"""
基本面数据接口 - 财务报表分析
支持：估值指标计算、财务评分、多因子模型
"""

import os
import sys
import warnings
import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import pandas as pd

warnings.filterwarnings('ignore')

# 尝试导入akshare
_akshare_available = False
try:
    import akshare as ak
    _akshare_available = True
except ImportError:
    pass


@dataclass
class ProfitabilityMetrics:
    """盈利指标（兼容性别）"""
    code: str
    name: str
    roe: float = None
    gross_margin: float = None
    net_margin: float = None
    timestamp: str = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')


@dataclass
class GrowthMetrics:
    """成长指标（兼容性别）"""
    code: str
    name: str
    revenue_growth: float = None
    profit_growth: float = None
    timestamp: str = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')


@dataclass
class ValuationMetrics:
    """估值指标"""
    code: str
    name: str
    pe: float = None              # 市盈率
    pb: float = None              # 市净率
    roe: float = None            # 净资产收益率
    gross_margin: float = None   # 毛利率
    net_margin: float = None    # 净利率
    revenue_growth: float = None  # 营收增速
    profit_growth: float = None  # 利润增速
    debt_ratio: float = None     # 资产负债率
    current_ratio: float = None   # 流动比率
    timestamp: str = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    def to_dict(self) -> Dict:
        return {
            'code': self.code,
            'name': self.name,
            'pe': self.pe,
            'pb': self.pb,
            'roe': self.roe,
            'gross_margin': self.gross_margin,
            'net_margin': self.net_margin,
            'revenue_growth': self.revenue_growth,
            'profit_growth': self.profit_growth,
            'debt_ratio': self.debt_ratio,
            'current_ratio': self.current_ratio,
            'timestamp': self.timestamp
        }

    def is_valid(self) -> bool:
        """
        Check if the metrics contain valid, meaningful values.
        Returns False if all fields are None or contain extreme invalid values.
        """
        # All fields are None - completely empty
        all_none = all(
            v is None for v in [
                self.pe, self.pb, self.roe, self.gross_margin,
                self.net_margin, self.revenue_growth, self.profit_growth,
                self.debt_ratio, self.current_ratio
            ]
        )
        if all_none:
            return False

        # PE must be positive if present (negative PE is unusual except for financial stocks)
        if self.pe is not None and (self.pe < 0 or self.pe > 10000):
            return False

        # PB must be positive if present
        if self.pb is not None and (self.pb < 0 or self.pb > 100):
            return False

        # ROE must be in reasonable range [-100%, 200%]
        if self.roe is not None and (self.roe < -100 or self.roe > 200):
            return False

        # Gross margin reasonable range [0%, 100%]
        if self.gross_margin is not None and (self.gross_margin < 0 or self.gross_margin > 100):
            return False

        # Net margin reasonable range [-200%, 200%]
        if self.net_margin is not None and (self.net_margin < -200 or self.net_margin > 200):
            return False

        # Revenue growth reasonable range [-100%, 1000%]
        if self.revenue_growth is not None and (self.revenue_growth < -100 or self.revenue_growth > 1000):
            return False

        # Profit growth reasonable range [-100%, 1000%]
        if self.profit_growth is not None and (self.profit_growth < -100 or self.profit_growth > 1000):
            return False

        # Debt ratio must be in [0%, 100%]
        if self.debt_ratio is not None and (self.debt_ratio < 0 or self.debt_ratio > 100):
            return False

        # Current ratio must be positive
        if self.current_ratio is not None and self.current_ratio <= 0:
            return False

        return True

    def validate(self) -> None:
        """
        Validate metrics and raise ValueError if invalid.
        Use this for strict validation before processing.
        """
        if not self.is_valid():
            raise ValueError(
                f"Invalid ValuationMetrics for {self.code} {self.name}: "
                f"all fields are None or contain extreme values"
            )


@dataclass
class FundamentalScore:
    """基本面评分"""
    code: str
    name: str
    total_score: float = 0.0     # 总分 (0-100)
    profitability_score: float = 0.0   # 盈利因子得分
    growth_score: float = 0.0          # 成长因子得分
    valuation_score: float = 0.0      # 估值因子得分
    risk_score: float = 0.0           # 风险因子得分
    valuation_metrics: ValuationMetrics = None
    rank: int = None  # 在股票池中的排名
    timestamp: str = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    def to_dict(self) -> Dict:
        return {
            'code': self.code,
            'name': self.name,
            'total_score': self.total_score,
            'profitability_score': self.profitability_score,
            'growth_score': self.growth_score,
            'valuation_score': self.valuation_score,
            'risk_score': self.risk_score,
            'rank': self.rank,
            'timestamp': self.timestamp,
            'metrics': self.valuation_metrics.to_dict() if self.valuation_metrics else None
        }


class FinancialData:
    """基本面数据获取器"""

    def __init__(self):
        self._cache: Dict[str, Tuple[pd.DataFrame, datetime]] = {}
        self._cache_ttl = 3600  # 缓存1小时

    def _get_cached(self, key: str) -> Optional[pd.DataFrame]:
        """获取缓存数据"""
        if key in self._cache:
            df, timestamp = self._cache[key]
            if (datetime.now() - timestamp).total_seconds() < self._cache_ttl:
                return df
        return None

    def _set_cached(self, key: str, df: pd.DataFrame):
        """设置缓存数据"""
        self._cache[key] = (df, datetime.now())

    def get_financial_indicators(self, code: str) -> Optional[pd.DataFrame]:
        """
        获取财务指标数据
        
        Args:
            code: 股票代码，如 '000001'
            
        Returns:
            DataFrame with financial indicators or None if failed
        """
        cache_key = f"financial_indicators_{code}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        if not _akshare_available:
            return None

        try:
            # 获取财务指标
            df = ak.stock_financial_analysis_indicator(symbol=code)
            if df is not None and len(df) > 0:
                self._set_cached(cache_key, df)
                return df
        except Exception as e:
            print(f"获取 {code} 财务指标失败: {e}")

        return None

    def get_valuation_metrics(self, code: str, name: str = None) -> ValuationMetrics:
        """
        获取估值指标
        
        Args:
            code: 股票代码
            name: 股票名称
            
        Returns:
            ValuationMetrics object
        """
        metrics = ValuationMetrics(code=code, name=name or code)

        if not _akshare_available:
            return metrics

        try:
            df = self.get_financial_indicators(code)
            if df is not None and len(df) > 0:
                # 取最新一期数据
                latest = df.iloc[-1]

                # 市盈率 (PE)
                if '市盈率(动)' in latest.index:
                    metrics.pe = float(latest['市盈率(动)']) if pd.notna(latest['市盈率(动)']) else None
                elif 'pe' in str(latest.index).lower():
                    for idx in latest.index:
                        if 'pe' in idx.lower() and 'ttm' in idx.lower():
                            metrics.pe = float(latest[idx])
                            break

                # 市净率 (PB)
                if '市净率' in latest.index:
                    metrics.pb = float(latest['市净率']) if pd.notna(latest['市净率']) else None

                # 净资产收益率 (ROE)
                if '净资产收益率(%)' in latest.index:
                    metrics.roe = float(latest['净资产收益率(%)']) if pd.notna(latest['净资产收益率(%)']) else None
                elif 'ROE' in str(latest.index):
                    for idx in latest.index:
                        if 'roe' in idx.lower():
                            metrics.roe = float(latest[idx])
                            break

                # 毛利率
                if '毛利率(%)' in latest.index:
                    metrics.gross_margin = float(latest['毛利率(%)']) if pd.notna(latest['毛利率(%)']) else None

                # 净利率
                if '净利率(%)' in latest.index:
                    metrics.net_margin = float(latest['净利率(%)']) if pd.notna(latest['净利率(%)']) else None

                # 营收增速
                if '营收增长率(%)' in latest.index:
                    metrics.revenue_growth = float(latest['营收增长率(%)']) if pd.notna(latest['营收增长率(%)']) else None

                # 利润增速
                if '净利润增长率(%)' in latest.index:
                    metrics.profit_growth = float(latest['净利润增长率(%)']) if pd.notna(latest['净利润增长率(%)']) else None

                # 资产负债率
                if '资产负债率(%)' in latest.index:
                    metrics.debt_ratio = float(latest['资产负债率(%)']) if pd.notna(latest['资产负债率(%)']) else None

        except Exception as e:
            print(f"获取 {code} 估值指标失败: {e}")

        return metrics

    def get_batch_valuation_metrics(self, codes: List[str]) -> List[ValuationMetrics]:
        """
        批量获取估值指标
        
        Args:
            codes: 股票代码列表
            
        Returns:
            List of ValuationMetrics
        """
        results = []
        for code in codes:
            metrics = self.get_valuation_metrics(code)
            results.append(metrics)
            time.sleep(0.1)  # 避免请求过快
        return results


class FundamentalScorer:
    """基本面评分引擎"""

    # 评分权重
    WEIGHTS = {
        'profitability': 0.30,  # 盈利因子
        'growth': 0.25,         # 成长因子
        'valuation': 0.25,      # 估值因子
        'risk': 0.20            # 风险因子
    }

    def __init__(self):
        self.financial_data = FinancialData()

    def calculate_profitability_score(self, metrics: ValuationMetrics) -> float:
        """
        计算盈利因子得分 (0-100)
        基于 ROE、毛利率、净利率
        """
        score = 0.0
        count = 0

        # ROE 评分 (权重最大)
        if metrics.roe is not None:
            if metrics.roe >= 20:
                score += 40
            elif metrics.roe >= 15:
                score += 30
            elif metrics.roe >= 10:
                score += 20
            elif metrics.roe >= 5:
                score += 10
            count += 1

        # 毛利率评分
        if metrics.gross_margin is not None:
            if metrics.gross_margin >= 50:
                score += 30
            elif metrics.gross_margin >= 30:
                score += 20
            elif metrics.gross_margin >= 15:
                score += 10
            count += 1

        # 净利率评分
        if metrics.net_margin is not None:
            if metrics.net_margin >= 20:
                score += 30
            elif metrics.net_margin >= 10:
                score += 20
            elif metrics.net_margin >= 5:
                score += 10
            count += 1

        return score if count == 0 else score / count * (3 / count)

    def calculate_growth_score(self, metrics: ValuationMetrics) -> float:
        """
        计算成长因子得分 (0-100)
        基于营收增速、利润增速
        """
        score = 0.0
        count = 0

        # 营收增速
        if metrics.revenue_growth is not None:
            if metrics.revenue_growth >= 30:
                score += 50
            elif metrics.revenue_growth >= 20:
                score += 40
            elif metrics.revenue_growth >= 10:
                score += 30
            elif metrics.revenue_growth >= 0:
                score += 20
            else:
                score += 0
            count += 1

        # 利润增速
        if metrics.profit_growth is not None:
            if metrics.profit_growth >= 30:
                score += 50
            elif metrics.profit_growth >= 20:
                score += 40
            elif metrics.profit_growth >= 10:
                score += 30
            elif metrics.profit_growth >= 0:
                score += 20
            else:
                score += 0
            count += 1

        return score / count if count > 0 else 0.0

    def calculate_valuation_score(self, metrics: ValuationMetrics) -> float:
        """
        计算估值因子得分 (0-100)
        基于 PE、PB
        得分越低表示估值越便宜
        """
        score = 0.0
        count = 0

        # PE 评分 (假设合理PE在10-25之间)
        if metrics.pe is not None and metrics.pe > 0:
            if 5 <= metrics.pe <= 15:
                score += 50  # 低估
            elif 15 < metrics.pe <= 25:
                score += 35  # 合理
            elif metrics.pe < 5:
                score += 40  # 极低估
            elif 25 < metrics.pe <= 40:
                score += 20  # 略高
            else:
                score += 0   # 过高
            count += 1

        # PB 评分 (假设合理PB在1-5之间)
        if metrics.pb is not None and metrics.pb > 0:
            if metrics.pb <= 1:
                score += 50  # 极低
            elif metrics.pb <= 2:
                score += 40  # 低估
            elif metrics.pb <= 5:
                score += 30  # 合理
            elif metrics.pb <= 8:
                score += 15  # 略高
            else:
                score += 0   # 过高
            count += 1

        return score / count if count > 0 else 50.0  # 默认50分

    def calculate_risk_score(self, metrics: ValuationMetrics) -> float:
        """
        计算风险因子得分 (0-100)
        基于资产负债率、流动比率
        得分越高表示风险越低
        """
        score = 0.0
        count = 0

        # 资产负债率评分
        if metrics.debt_ratio is not None:
            if metrics.debt_ratio <= 30:
                score += 50
            elif metrics.debt_ratio <= 50:
                score += 40
            elif metrics.debt_ratio <= 70:
                score += 25
            else:
                score += 0
            count += 1

        # 流动比率评分
        if metrics.current_ratio is not None:
            if metrics.current_ratio >= 2:
                score += 50
            elif metrics.current_ratio >= 1.5:
                score += 40
            elif metrics.current_ratio >= 1:
                score += 25
            else:
                score += 0
            count += 1

        return score / count if count > 0 else 50.0  # 默认50分

    def calculate_total_score(self, metrics: ValuationMetrics) -> FundamentalScore:
        """
        计算总分 (0-100)
        
        Args:
            metrics: 估值指标
            
        Returns:
            FundamentalScore object or None if metrics are invalid
        """
        if not metrics.is_valid():
            return None

        profitability = self.calculate_profitability_score(metrics)
        growth = self.calculate_growth_score(metrics)
        valuation = self.calculate_valuation_score(metrics)
        risk = self.calculate_risk_score(metrics)

        total = (
            profitability * self.WEIGHTS['profitability'] +
            growth * self.WEIGHTS['growth'] +
            valuation * self.WEIGHTS['valuation'] +
            risk * self.WEIGHTS['risk']
        )

        return FundamentalScore(
            code=metrics.code,
            name=metrics.name,
            total_score=round(total, 2),
            profitability_score=round(profitability, 2),
            growth_score=round(growth, 2),
            valuation_score=round(valuation, 2),
            risk_score=round(risk, 2),
            valuation_metrics=metrics
        )

    def rank_stocks(self, scores: List[FundamentalScore]) -> List[FundamentalScore]:
        """
        对股票进行排名
        
        Args:
            scores: 评分列表
            
        Returns:
            按总分排序的列表
        """
        sorted_scores = sorted(scores, key=lambda x: x.total_score, reverse=True)
        for i, score in enumerate(sorted_scores, 1):
            score.rank = i
        return sorted_scores


def fetch_financial_data(code: str, name: str = None) -> ValuationMetrics:
    """
    快捷函数：获取单只股票的基本面数据
    
    Args:
        code: 股票代码
        name: 股票名称
        
    Returns:
        ValuationMetrics object
    """
    fd = FinancialData()
    return fd.get_valuation_metrics(code, name)


def get_financial_fetcher() -> FinancialData:
    """
    获取财务数据获取器实例
    
    Returns:
        FinancialData instance
    """
    return FinancialData()


def get_fundamental_score(code: str, name: str = None) -> FundamentalScore:
    """
    快捷函数：获取单只股票的基本面评分
    
    Args:
        code: 股票代码
        name: 股票名称
        
    Returns:
        FundamentalScore object
    """
    financial_data = FinancialData()
    metrics = financial_data.get_valuation_metrics(code, name)
    scorer = FundamentalScorer()
    return scorer.calculate_total_score(metrics)


def get_top_fundamental_stocks(codes: List[str], top_n: int = 10) -> List[FundamentalScore]:
    """
    快捷函数：获取基本面评分最高的股票
    
    Args:
        codes: 股票代码列表
        top_n: 返回数量
        
    Returns:
        Top N FundamentalScore objects
    """
    financial_data = FinancialData()
    scorer = FundamentalScorer()

    all_scores = []
    for code in codes:
        try:
            metrics = financial_data.get_valuation_metrics(code)
            score = scorer.calculate_total_score(metrics)
            if score is None:
                time.sleep(0.1)
                continue
            all_scores.append(score)
            time.sleep(0.1)
        except Exception as e:
            print(f"处理 {code} 失败: {e}")

    ranked = scorer.rank_stocks(all_scores)
    return ranked[:top_n]


# 兼容性别名
FinancialDataFetcher = FinancialData


# 测试代码
if __name__ == "__main__":
    print("=" * 50)
    print("基本面分析测试")
    print("=" * 50)

    if not _akshare_available:
        print("警告: akshare 未安装，部分功能不可用")
        print("安装命令: pip install akshare")

    # 测试估值指标获取
    print("\n测试估值指标获取 (000001 平安银行):")
    fd = FinancialData()
    metrics = fd.get_valuation_metrics("000001", "平安银行")
    print(f"PE: {metrics.pe}")
    print(f"PB: {metrics.pb}")
    print(f"ROE: {metrics.roe}")

    # 测试评分
    print("\n测试基本面评分:")
    scorer = FundamentalScorer()
    score = scorer.calculate_total_score(metrics)
    print(f"总分: {score.total_score}")
    print(f"盈利因子: {score.profitability_score}")
    print(f"成长因子: {score.growth_score}")
    print(f"估值因子: {score.valuation_score}")
    print(f"风险因子: {score.risk_score}")
