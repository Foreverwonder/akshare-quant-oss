"""
选股模块
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from data.akshare_data import fetch_realtime_quotes, fetch_historical_data, get_index_components, fetch_stock_names
from data.financial_data import FundamentalScorer, get_top_fundamental_stocks
from strategy_framework import StockData
from signals.signal_confidence_calculator import SignalConfidenceCalculator


class StockSelector:
    """选股器"""

    def __init__(self, top_n: int = 50):
        self.top_n = top_n
        self.selected_stocks: List[str] = []
        self.confidence_calculator = SignalConfidenceCalculator()

    def _add_confidence_scores(
        self,
        candidates: List[Dict],
        stock_data: Dict[str, pd.DataFrame],
        signal: str = 'BUY'
    ) -> List[Dict]:
        """
        为候选股票添加置信度评分

        Args:
            candidates: 候选股票列表
            stock_data: 股票历史数据字典
            signal: 信号类型 ('BUY', 'SELL', 'HOLD')

        Returns:
            添加了置信度评分的候选股票列表
        """
        for candidate in candidates:
            code = candidate['code']
            if code in stock_data:
                df = stock_data[code]
                confidence = self.confidence_calculator.calculate_confidence(df, signal)
                candidate['confidence'] = round(confidence, 4)
            else:
                candidate['confidence'] = 0.5
        return candidates

    def select_by_trend(self, codes: List[str] = None) -> List[Dict]:
        """
        趋势选股：选择均线多头排列的股票（并行数据获取）
        """
        if codes is None:
            codes = get_index_components()

        codes_to_check = codes[:self.top_n]

        # 并行获取所有股票数据
        stock_data: Dict[str, pd.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=min(20, len(codes_to_check))) as executor:
            future_to_code = {executor.submit(fetch_historical_data, code, 50): code
                              for code in codes_to_check}
            for future in as_completed(future_to_code):
                code = future_to_code[future]
                try:
                    df = future.result()
                    if df is not None and len(df) >= 30:
                        stock_data[code] = df
                except Exception:
                    pass

        # 计算趋势指标
        candidates = []
        for code, df in stock_data.items():
            close = df['close']
            ma5 = close.rolling(5).mean()
            ma20 = close.rolling(20).mean()
            ma60 = close.rolling(60).mean()

            # 均线多头排列：MA5 > MA20 > MA60
            if ma5.iloc[-1] > ma20.iloc[-1] > ma60.iloc[-1]:
                strength = (ma5.iloc[-1] / ma20.iloc[-1] - 1) * 100
                candidates.append({
                    'code': code,
                    'strength': round(strength, 2)
                })

        # 按强度排序
        candidates.sort(key=lambda x: x['strength'], reverse=True)

        # 获取名称
        codes_only = [c['code'] for c in candidates]
        names = fetch_stock_names(codes_only)
        for c in candidates:
            c['name'] = names.get(c['code'], c['code'])

        # 添加置信度评分
        candidates = self._add_confidence_scores(candidates, stock_data, 'BUY')

        return candidates[:20]
    
    def select_by_volume(self, codes: List[str] = None) -> List[Dict]:
        """
        成交量选股：选择近期成交量放大的股票（并行数据获取）
        """
        if codes is None:
            codes = get_index_components()

        codes_to_check = codes[:self.top_n]

        # 并行获取所有股票数据
        stock_data: Dict[str, pd.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=min(20, len(codes_to_check))) as executor:
            future_to_code = {executor.submit(fetch_historical_data, code, 30): code
                              for code in codes_to_check}
            for future in as_completed(future_to_code):
                code = future_to_code[future]
                try:
                    df = future.result()
                    if df is not None and len(df) >= 20:
                        stock_data[code] = df
                except Exception:
                    pass

        # 计算成交量指标
        candidates = []
        for code, df in stock_data.items():
            vol = df['volume']
            vol_ma5 = vol.rolling(5).mean()
            vol_ma20 = vol.rolling(20).mean()

            # 成交量放大：5日均量 > 20日均量
            if vol_ma5.iloc[-1] > vol_ma20.iloc[-1] * 1.5:
                ratio = vol_ma5.iloc[-1] / vol_ma20.iloc[-1]
                candidates.append({
                    'code': code,
                    'volume_ratio': round(ratio, 2)
                })

        candidates.sort(key=lambda x: x['volume_ratio'], reverse=True)

        codes_only = [c['code'] for c in candidates]
        names = fetch_stock_names(codes_only)
        for c in candidates:
            c['name'] = names.get(c['code'], c['code'])

        # 添加置信度评分
        candidates = self._add_confidence_scores(candidates, stock_data, 'BUY')

        return candidates[:20]

    def select_by_momentum(self, codes: List[str] = None) -> List[Dict]:
        """
        动量选股：选择近期涨幅靠前的股票（并行数据获取）
        """
        if codes is None:
            codes = get_index_components()

        codes_to_check = codes[:self.top_n]

        # 并行获取所有股票数据
        stock_data: Dict[str, pd.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=min(20, len(codes_to_check))) as executor:
            future_to_code = {executor.submit(fetch_historical_data, code, 20): code
                              for code in codes_to_check}
            for future in as_completed(future_to_code):
                code = future_to_code[future]
                try:
                    df = future.result()
                    if df is not None and len(df) >= 20:
                        stock_data[code] = df
                except Exception:
                    pass

        # 计算动量指标
        candidates = []
        for code, df in stock_data.items():
            close = df['close']
            momentum = (close.iloc[-1] / close.iloc[-20] - 1) * 100

            if momentum > 0:  # 只选上涨的
                candidates.append({
                    'code': code,
                    'momentum': round(momentum, 2)
                })

        candidates.sort(key=lambda x: x['momentum'], reverse=True)

        codes_only = [c['code'] for c in candidates]
        names = fetch_stock_names(codes_only)
        for c in candidates:
            c['name'] = names.get(c['code'], c['code'])

        # 添加置信度评分
        candidates = self._add_confidence_scores(candidates, stock_data, 'BUY')

        return candidates[:20]

    def select_by_fundamental(self, codes: List[str] = None, top_n: int = 20) -> List[Dict]:
        """
        基本面选股：选择基本面评分最高的股票

        Args:
            codes: 股票代码列表，默认为指数成分股
            top_n: 返回数量

        Returns:
            List of Dict with fundamental scores
        """
        if codes is None:
            codes = get_index_components()

        codes_to_check = codes[:self.top_n]

        # 使用 FundamentalScorer 获取基本面评分
        try:
            fundamental_scores = get_top_fundamental_stocks(codes_to_check, top_n=top_n)
        except Exception as e:
            print(f"基本面选股失败: {e}")
            return []

        # 转换为统一格式
        candidates = []
        for score in fundamental_scores:
            candidates.append({
                'code': score.code,
                'name': score.name,
                'total_score': score.total_score,
                'profitability_score': score.profitability_score,
                'growth_score': score.growth_score,
                'valuation_score': score.valuation_score,
                'risk_score': score.risk_score,
                'rank': score.rank
            })

        return candidates
    
    def get_top_stocks(self, method: str = 'trend', top: int = 10) -> List[Dict]:
        """
        获取最佳股票
        """
        if method == 'trend':
            stocks = self.select_by_trend()
        elif method == 'volume':
            stocks = self.select_by_volume()
        elif method == 'momentum':
            stocks = self.select_by_momentum()
        elif method == 'fundamental':
            stocks = self.select_by_fundamental(top_n=top)
        elif method == 'combined':
            stocks = self.select_combined(top_n=top)
        else:
            stocks = self.select_by_trend()

        return stocks[:top]

    def select_combined(
        self,
        codes: List[str] = None,
        top_n: int = 20,
        tech_weight: float = 0.5,
        fundamental_weight: float = 0.5,
        min_fundamental_score: float = 30.0
    ) -> List[Dict]:
        """
        综合选股：结合技术面和基本面选股

        Args:
            codes: 股票代码列表，默认为指数成分股
            top_n: 返回数量
            tech_weight: 技术面权重 (0-1)
            fundamental_weight: 基本面权重 (0-1)
            min_fundamental_score: 最低基本面评分门槛

        Returns:
            List of Dict with combined scores, sorted by total score
        """

        if codes is None:
            codes = get_index_components()

        codes_to_check = codes[:self.top_n]

        # 并行获取技术面和基本面数据
        def get_tech_scores():
            """技术面评分：趋势+成交量+动量综合"""
            tech_scores = {}
            # 并行获取数据
            stock_data = {}
            with ThreadPoolExecutor(max_workers=min(20, len(codes_to_check))) as executor:
                future_to_code = {executor.submit(fetch_historical_data, code, 60): code
                                  for code in codes_to_check}
                for future in as_completed(future_to_code):
                    code = future_to_code[future]
                    try:
                        df = future.result()
                        if df is not None and len(df) >= 30:
                            stock_data[code] = df
                    except Exception:
                        pass

            # 计算各技术指标得分
            for code, df in stock_data.items():
                close = df['close']
                vol = df['volume']

                # 趋势得分 (0-100)
                ma5 = close.rolling(5).mean()
                ma20 = close.rolling(20).mean()
                ma60 = close.rolling(60).mean()
                trend_score = 0
                if ma5.iloc[-1] > ma20.iloc[-1] > ma60.iloc[-1]:
                    trend_score = 100  # 多头排列
                elif ma5.iloc[-1] > ma20.iloc[-1]:
                    trend_score = 70
                elif ma20.iloc[-1] > ma60.iloc[-1]:
                    trend_score = 40
                else:
                    trend_score = 20

                # 成交量得分 (0-100)
                vol_ma5 = vol.rolling(5).mean()
                vol_ma20 = vol.rolling(20).mean()
                if vol_ma5.iloc[-1] > vol_ma20.iloc[-1] * 1.5:
                    volume_score = 100
                elif vol_ma5.iloc[-1] > vol_ma20.iloc[-1]:
                    volume_score = 70
                else:
                    volume_score = 40

                # 动量得分 (0-100)
                momentum_20d = (close.iloc[-1] / close.iloc[-20] - 1) * 100 if len(close) >= 20 else 0
                if momentum_20d > 10:
                    momentum_score = 100
                elif momentum_20d > 5:
                    momentum_score = 80
                elif momentum_20d > 0:
                    momentum_score = 60
                else:
                    momentum_score = 30

                # 综合技术得分
                tech_score = (trend_score * 0.4 + volume_score * 0.3 + momentum_score * 0.3)
                tech_scores[code] = {
                    'tech_score': round(tech_score, 1),
                    'trend_score': trend_score,
                    'volume_score': volume_score,
                    'momentum_score': momentum_score,
                    'momentum_20d': round(momentum_20d, 2)
                }

            return tech_scores

        def get_fundamental_scores():
            """基本面评分"""
            fundamental_scores = {}
            try:
                scores = get_top_fundamental_stocks(codes_to_check, top_n=self.top_n)
                for score in scores:
                    fundamental_scores[score.code] = {
                        'fundamental_score': score.total_score,
                        'profitability_score': score.profitability_score,
                        'growth_score': score.growth_score,
                        'valuation_score': score.valuation_score,
                        'risk_score': score.risk_score
                    }
            except Exception:
                pass
            return fundamental_scores

        # 并行执行技术和基本面评分
        with ThreadPoolExecutor(max_workers=2) as executor:
            tech_future = executor.submit(get_tech_scores)
            fund_future = executor.submit(get_fundamental_scores)
            tech_scores = tech_future.result()
            fundamental_scores = fund_future.result()

        # 合并评分
        combined_candidates = []
        all_codes = set(tech_scores.keys()) | set(fundamental_scores.keys())

        for code in all_codes:
            tech = tech_scores.get(code, {})
            fund = fundamental_scores.get(code, {})

            fund_score = fund.get('fundamental_score', 0)

            # 跳过基本面评分低于门槛的股票
            if fund_score < min_fundamental_score:
                continue

            tech_score = tech.get('tech_score', 0)

            # 归一化权重
            total_weight = tech_weight + fundamental_weight
            norm_tech_weight = tech_weight / total_weight
            norm_fund_weight = fundamental_weight / total_weight

            # 综合得分 (0-100)
            combined_score = (tech_score * norm_tech_weight + fund_score * norm_fund_weight)

            candidate = {
                'code': code,
                'tech_score': tech_score,
                'fundamental_score': fund_score,
                'combined_score': round(combined_score, 1),
                'trend_score': tech.get('trend_score', 0),
                'volume_score': tech.get('volume_score', 0),
                'momentum_score': tech.get('momentum_score', 0),
                'momentum_20d': tech.get('momentum_20d', 0),
                'profitability_score': fund.get('profitability_score', 0),
                'growth_score': fund.get('growth_score', 0),
                'valuation_score': fund.get('valuation_score', 0),
                'risk_score': fund.get('risk_score', 0)
            }
            combined_candidates.append(candidate)

        # 按综合得分排序
        combined_candidates.sort(key=lambda x: x['combined_score'], reverse=True)

        # 获取股票名称
        codes_only = [c['code'] for c in combined_candidates[:top_n]]
        names = fetch_stock_names(codes_only)
        for c in combined_candidates:
            c['name'] = names.get(c['code'], c['code'])

        return combined_candidates[:top_n]
