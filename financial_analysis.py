"""
财务报表分析模块 (Financial Statement Analysis)
基于 AkShare 财务数据，提供：
1. 三大报表获取（资产负债表、利润表、现金流量表）
2. 财务指标计算（盈利能力、偿债能力、运营能力、成长能力）
3. 估值分析（市盈率、市净率、市销率、DCF）
4. 财报评分系统
5. 行业对比
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# 尝试导入akshare
_akshare_available = False
try:
    import akshare as ak
    _akshare_available = True
except ImportError:
    pass


@dataclass
class FinancialRatios:
    """财务比率"""
    # 盈利能力
    roe: float              # 净资产收益率
    roa: float              # 总资产收益率
    gross_margin: float      # 毛利率
    net_margin: float       # 净利率
    eps: float              # 每股收益
    operating_profit_margin: float  # 营业利润率

    # 偿债能力
    current_ratio: float    # 流动比率
    quick_ratio: float      # 速动比率
    debt_to_equity: float   # 资产负债率
    interest_coverage: float  # 利息保障倍数

    # 运营能力
    inventory_turnover: float    # 存货周转率
    receivables_turnover: float  # 应收账款周转率
    total_asset_turnover: float  # 总资产周转率
    operating_cycle: float       # 营业周期

    # 成长能力
    revenue_growth: float    # 营收增长率
    profit_growth: float     # 利润增长率
    asset_growth: float     # 资产增长率
    equity_growth: float    # 净资产增长率

    # 估值
    pe_ratio: float         # 市盈率
    pb_ratio: float         # 市净率
    ps_ratio: float         # 市销率
    pc_ratio: float         # 市现率


@dataclass
class ValuationResult:
    """估值结果"""
    pe: float
    pb: float
    ps: float
    pc: float
    peg: float              # PE/Growth
    dcf_value: float        # DCF估值
    dividend_yield: float   # 股息率
    rating: str             # 估值评级 (LOW/FAIR/HIGH)
    summary: str            # 简要评语


class FinancialStatement:
    """财务报表"""

    def __init__(self, code: str, name: str = ""):
        self.code = code
        self.name = name
        self.balance_sheet: Optional[pd.DataFrame] = None
        self.income_statement: Optional[pd.DataFrame] = None
        self.cash_flow: Optional[pd.DataFrame] = None
        self.indicators: Optional[pd.DataFrame] = None
        self.stock_info: Optional[pd.DataFrame] = None

    def load_all(self) -> bool:
        """加载所有财报数据"""
        if not _akshare_available:
            print("[WARN] akshare not available")
            return False

        try:
            print(f"[INFO] Loading financial data for {self.code}...")

            # 股票基本信息
            try:
                self.stock_info = ak.stock_individual_info_em(symbol=self.code)
            except Exception:
                pass

            # 财务指标
            try:
                self.indicators = ak.stock_financial_analysis_indicator(
                    symbol=self.code,
                    start_year="2020"
                )
            except Exception:
                pass

            # 三大报表
            try:
                self.balance_sheet = ak.stock_balance_sheet_by_report_em(symbol=self.code)
            except Exception:
                pass

            try:
                self.income_statement = ak.stock_profit_sheet_by_report_em(symbol=self.code)
            except Exception:
                pass

            try:
                self.cash_flow = ak.stock_cashflow_sheet_by_report_em(symbol=self.code)
            except Exception:
                pass

            return True
        except Exception as e:
            print(f"[ERROR] Failed to load financial data: {e}")
            return False

    def get_latest_value(self, df: pd.DataFrame, field_name: str) -> Optional[float]:
        """获取最新一期报表的某个字段值"""
        if df is None or df.empty:
            return None

        # 尝试多种可能的列名
        possible_names = [
            field_name,
            field_name.replace('_', ''),
            field_name.replace('_ttm', ''),
        ]

        for col in df.columns:
            col_lower = col.lower().replace('_', '').replace(' ', '')
            for name in possible_names:
                if name.lower().replace('_', '').replace(' ', '') == col_lower:
                    try:
                        val = df[col].dropna()
                        if len(val) > 0:
                            return float(val.iloc[-1])
                    except (ValueError, TypeError):
                        continue

        return None

    def get_historical_value(self, df: pd.DataFrame, field_name: str, periods: int = 4) -> List[float]:
        """获取历史多期数据"""
        if df is None or df.empty:
            return []

        for col in df.columns:
            col_lower = col.lower().replace('_', '').replace(' ', '')
            if field_name.lower().replace('_', '').replace(' ', '') in col_lower:
                try:
                    vals = df[col].dropna().tolist()
                    return [float(v) for v in vals[-periods:] if v is not None]
                except (ValueError, TypeError):
                    continue

        return []


class FinancialAnalyzer:
    """
    财务分析器
    功能：
    1. 获取并解析三大报表
    2. 计算财务指标
    3. 估值分析
    4. 财报评分
    5. 行业对比
    """

    def __init__(self, code: str, name: str = ""):
        self.code = code
        self.name = name
        self.statement = FinancialStatement(code, name)

    def analyze(self) -> Dict:
        """完整财务分析"""
        # 加载数据
        has_data = self.statement.load_all()

        if not has_data:
            return {'error': 'Failed to load financial data', 'code': self.code}

        # 计算各项指标
        ratios = self._calculate_ratios()
        valuation = self._calculate_valuation()
        scores = self._calculate_scores(ratios)
        growth = self._calculate_growth()

        return {
            'code': self.code,
            'name': self.name or self.code,
            'ratios': ratios,
            'valuation': valuation,
            'scores': scores,
            'growth': growth,
            'summary': self._generate_summary(ratios, valuation, scores, growth)
        }

    def _calculate_ratios(self) -> FinancialRatios:
        """计算财务比率"""
        ind = self.statement.indicators
        bs = self.statement.balance_sheet
        inc = self.statement.income_statement

        # 从财务指标表提取关键指标
        def get_indicator(field: str, default: float = 0.0) -> float:
            val = self.statement.get_latest_value(ind, field)
            return val if val is not None else default

        def get_balance_sheet(field: str, default: float = 0.0) -> float:
            val = self.statement.get_latest_value(bs, field)
            return val if val is not None else default

        def get_income(field: str, default: float = 0.0) -> float:
            val = self.statement.get_latest_value(inc, field)
            return val if val is not None else default

        return FinancialRatios(
            # 盈利能力
            roe=get_indicator('净资产收益率'),
            roa=get_indicator('总资产收益率'),
            gross_margin=get_indicator('毛利率'),
            net_margin=get_indicator('净利率'),
            eps=get_indicator('每股收益'),
            operating_profit_margin=get_indicator('营业利润率'),

            # 偿债能力
            current_ratio=get_indicator('流动比率'),
            quick_ratio=get_indicator('速动比率'),
            debt_to_equity=get_indicator('资产负债率'),
            interest_coverage=get_indicator('利息保障倍数'),

            # 运营能力
            inventory_turnover=get_indicator('存货周转率'),
            receivables_turnover=get_indicator('应收账款周转率'),
            total_asset_turnover=get_indicator('总资产周转率'),
            operating_cycle=get_indicator('营业周期'),

            # 成长能力
            revenue_growth=get_indicator('营收增长率'),
            profit_growth=get_indicator('利润增长率'),
            asset_growth=get_indicator('资产增长率'),
            equity_growth=get_indicator('净资产增长率'),

            # 估值（从 stock_info 获取）
            pe_ratio=get_indicator('市盈率'),
            pb_ratio=get_indicator('市净率'),
            ps_ratio=get_indicator('市销率'),
            pc_ratio=get_indicator('市现率')
        )

    def _calculate_valuation(self) -> ValuationResult:
        """计算估值"""
        ind = self.statement.indicators
        ratios = self._calculate_ratios()

        # 获取PE、PB、PS
        pe = ratios.pe_ratio if ratios.pe_ratio > 0 else 0
        pb = ratios.pb_ratio if ratios.pb_ratio > 0 else 0
        ps = ratios.ps_ratio if ratios.ps_ratio > 0 else 0
        pc = ratios.pc_ratio if ratios.pc_ratio > 0 else 0

        # PEG
        peg = 0.0
        if pe > 0 and ratios.profit_growth != 0:
            peg = pe / (ratios.profit_growth * 100) if ratios.profit_growth != 0 else 0

        # 股息率
        dividend_yield = self.statement.get_latest_value(ind, '股息率') or 0.0

        # DCF简化估值 (基于现金流)
        dcf_value = self._estimate_dcf()

        # 估值评级
        rating = 'FAIR'
        summary = '估值合理'
        if pe > 50:
            rating = 'HIGH'
            summary = '估值偏高'
        elif pe < 0 or (0 < pe < 15 and pb < 2):
            rating = 'LOW'
            summary = '估值偏低'

        return ValuationResult(
            pe=round(pe, 2),
            pb=round(pb, 2),
            ps=round(ps, 2),
            pc=round(pc, 2),
            peg=round(peg, 2),
            dcf_value=round(dcf_value, 2),
            dividend_yield=round(dividend_yield, 2),
            rating=rating,
            summary=summary
        )

    def _estimate_dcf(self) -> float:
        """简化DCF估值"""
        inc = self.statement.income_statement
        if inc is None or inc.empty:
            return 0.0

        # 获取净利润
        net_profit = self.statement.get_latest_value(inc, '净利润')
        if net_profit is None or net_profit <= 0:
            net_profit = self.statement.get_latest_value(inc, '归属母公司净利润')
        if net_profit is None or net_profit <= 0:
            return 0.0

        # 假设增长率 (简化)
        growth = self._calculate_growth()
        future_growth = growth.get('profit_growth_3y', 0.10)

        # 折现率 10%
        discount_rate = 0.10

        # 预测5年现金流
        cash_flows = []
        for i in range(1, 6):
            cf = net_profit * (1 + future_growth) ** i
            pv = cf / (1 + discount_rate) ** i
            cash_flows.append(pv)

        # 永续增长率 3%
        terminal_value = cash_flows[-1] * (1 + 0.03) / (discount_rate - 0.03)
        terminal_pv = terminal_value / (1 + discount_rate) ** 5

        # 企业价值
        enterprise_value = sum(cash_flows) + terminal_pv
        return enterprise_value

    def _calculate_growth(self) -> Dict[str, float]:
        """计算成长能力"""
        ind = self.statement.indicators
        if ind is None or ind.empty:
            return {}

        # 获取近4期数据计算增长率
        revenue_hist = self.statement.get_historical_value(ind, '营业总收入', 4)
        profit_hist = self.statement.get_historical_value(ind, '净利润', 4)

        def calc_growth(hist: List[float]) -> float:
            if len(hist) < 2 or hist[0] == 0:
                return 0.0
            return (hist[-1] - hist[0]) / abs(hist[0])

        return {
            'revenue_growth': calc_growth(revenue_hist),
            'revenue_growth_3y': calc_growth(revenue_hist[-3:]) if len(revenue_hist) >= 3 else 0.0,
            'profit_growth': calc_growth(profit_hist),
            'profit_growth_3y': calc_growth(profit_hist[-3:]) if len(profit_hist) >= 3 else 0.0
        }

    def _calculate_scores(self, ratios: FinancialRatios) -> Dict:
        """计算财报评分 (0-100)"""
        scores = {}

        # 盈利能力 (25分)
        profit_score = 0
        if ratios.roe > 15: profit_score += 10
        elif ratios.roe > 10: profit_score += 7
        elif ratios.roe > 5: profit_score += 4

        if ratios.gross_margin > 30: profit_score += 8
        elif ratios.gross_margin > 15: profit_score += 5
        elif ratios.gross_margin > 0: profit_score += 2

        if ratios.net_margin > 10: profit_score += 7
        elif ratios.net_margin > 5: profit_score += 4
        elif ratios.net_margin > 0: profit_score += 1

        scores['profitability'] = min(profit_score, 25)

        # 偿债能力 (15分)
        debt_score = 0
        if 1.5 <= ratios.current_ratio <= 3: debt_score += 5
        elif 1 <= ratios.current_ratio < 1.5: debt_score += 3

        if 0.8 <= ratios.quick_ratio <= 2: debt_score += 5
        elif 0.5 <= ratios.quick_ratio < 0.8: debt_score += 2

        if ratios.debt_to_equity < 0.5: debt_score += 5
        elif ratios.debt_to_equity < 0.7: debt_score += 3
        elif ratios.debt_to_equity < 1.0: debt_score += 1

        scores['solvency'] = min(debt_score, 15)

        # 运营能力 (15分)
        ops_score = 0
        if ratios.total_asset_turnover > 0.8: ops_score += 8
        elif ratios.total_asset_turnover > 0.5: ops_score += 5
        elif ratios.total_asset_turnover > 0.2: ops_score += 2

        if ratios.receivables_turnover > 5: ops_score += 7
        elif ratios.receivables_turnover > 2: ops_score += 4

        scores['operation'] = min(ops_score, 15)

        # 成长能力 (25分)
        growth_score = 0
        if ratios.revenue_growth > 20: growth_score += 8
        elif ratios.revenue_growth > 10: growth_score += 5
        elif ratios.revenue_growth > 0: growth_score += 2

        if ratios.profit_growth > 20: growth_score += 8
        elif ratios.profit_growth > 10: growth_score += 5
        elif ratios.profit_growth > 0: growth_score += 2

        if ratios.equity_growth > 10: growth_score += 9
        elif ratios.equity_growth > 5: growth_score += 6
        elif ratios.equity_growth > 0: growth_score += 3

        scores['growth'] = min(growth_score, 25)

        # 估值 (20分，越低越好)
        val_score = 20
        if ratios.pe_ratio > 50: val_score -= 15
        elif ratios.pe_ratio > 30: val_score -= 10
        elif ratios.pe_ratio > 15: val_score -= 5

        if ratios.pb_ratio > 5: val_score -= 5
        elif ratios.pb_ratio > 3: val_score -= 2

        scores['valuation'] = max(val_score, 0)

        # 总分
        scores['total'] = sum(scores.values())

        # 评级
        if scores['total'] >= 80:
            scores['rating'] = 'A'
        elif scores['total'] >= 65:
            scores['rating'] = 'B'
        elif scores['total'] >= 50:
            scores['rating'] = 'C'
        else:
            scores['rating'] = 'D'

        return scores

    def _generate_summary(
        self,
        ratios: FinancialRatios,
        valuation: ValuationResult,
        scores: Dict,
        growth: Dict
    ) -> str:
        """生成分析摘要"""
        lines = []

        # 评分结论
        lines.append(f"📊 财报评分: {scores['rating']} (总分{scores['total']})")

        # 盈利能力
        if ratios.roe > 15:
            lines.append(f"✅ 盈利能力强: ROE {ratios.roe:.1f}%")
        elif ratios.roe > 0:
            lines.append(f"⚠️ 盈利能力一般: ROE {ratios.roe:.1f}%")
        else:
            lines.append(f"❌ 盈利下滑: ROE {ratios.roe:.1f}%")

        # 估值
        lines.append(f"📈 估值: PE {valuation.pe:.1f}, PB {valuation.pb:.1f} ({valuation.summary})")

        # 成长性
        profit_g = growth.get('profit_growth_3y', 0) * 100
        if profit_g > 15:
            lines.append(f"🚀 成长性优秀: 利润3年CAGR {profit_g:.1f}%")
        elif profit_g > 0:
            lines.append(f"➡️ 成长性平稳: 利润3年CAGR {profit_g:.1f}%")
        else:
            lines.append(f"📉 成长性下滑: 利润3年CAGR {profit_g:.1f}%")

        return "\n".join(lines)


def compare_financial(code1: str, name1: str, code2: str, name2: str) -> Dict:
    """对比两只股票的财务指标"""
    analyzer1 = FinancialAnalyzer(code1, name1)
    analyzer2 = FinancialAnalyzer(code2, name2)

    result1 = analyzer1.analyze()
    result2 = analyzer2.analyze()

    if 'error' in result1 or 'error' in result2:
        return {'error': 'Failed to load data for comparison'}

    comparison = {
        'stock1': {'code': code1, 'name': name1, 'ratios': result1['ratios'], 'scores': result1['scores']},
        'stock2': {'code': code2, 'name': name2, 'ratios': result2['ratios'], 'scores': result2['scores']},
        'recommendation': ''
    }

    # 简单对比
    if result1['scores']['total'] > result2['scores']['total']:
        comparison['recommendation'] = f"推荐 {name1} (评分{result1['scores']['total']} vs {result2['scores']['total']})"
    else:
        comparison['recommendation'] = f"推荐 {name2} (评分{result2['scores']['total']} vs {result1['scores']['total']})"

    return comparison


def screen_stocks_financial(codes: List[str], min_score: int = 65) -> List[Dict]:
    """财务筛选"""
    results = []

    for code in codes:
        try:
            analyzer = FinancialAnalyzer(code)
            result = analyzer.analyze()
            if 'error' not in result and result['scores']['total'] >= min_score:
                results.append({
                    'code': code,
                    'name': result['name'],
                    'score': result['scores']['total'],
                    'rating': result['scores']['rating'],
                    'roe': result['ratios'].roe,
                    'pe': result['valuation'].pe,
                    'profit_growth': result['growth'].get('profit_growth_3y', 0)
                })
        except Exception:
            continue

    # 按评分降序
    results.sort(key=lambda x: x['score'], reverse=True)
    return results


def demo():
    """演示"""
    print("=" * 60)
    print("Financial Analysis Demo")
    print("=" * 60)

    analyzer = FinancialAnalyzer('600519', '贵州茅台')
    result = analyzer.analyze()

    if 'error' in result:
        print(f"[ERROR] {result['error']}")
        return

    print(f"\n[财报分析] {result['name']} ({result['code']})")
    print("-" * 40)

    print(f"\n📊 评分: {result['scores']['rating']} (总分: {result['scores']['total']})")
    print(f"   盈利能力: {result['scores']['profitability']}/25")
    print(f"   偿债能力: {result['scores']['solvency']}/15")
    print(f"   运营能力: {result['scores']['operation']}/15")
    print(f"   成长能力: {result['scores']['growth']}/25")
    print(f"   估值: {result['scores']['valuation']}/20")

    print(f"\n📈 估值指标:")
    print(f"   PE: {result['valuation'].pe}")
    print(f"   PB: {result['valuation'].pb}")
    print(f"   PS: {result['valuation'].ps}")
    print(f"   股息率: {result['valuation'].dividend_yield}%")

    print(f"\n💰 盈利能力:")
    print(f"   ROE: {result['ratios'].roe:.1f}%")
    print(f"   毛利率: {result['ratios'].gross_margin:.1f}%")
    print(f"   净利率: {result['ratios'].net_margin:.1f}%")

    print(f"\n📝 摘要:")
    print(result['summary'])


if __name__ == '__main__':
    demo()
