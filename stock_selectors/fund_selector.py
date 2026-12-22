"""
基金/ETF筛选模块 - 米筐风格
提供基金和ETF的筛选、评分、对比功能
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import pandas as pd
import numpy as np


@dataclass
class FundInfo:
    """基金基本信息"""
    code: str           # 基金代码
    name: str           # 基金名称
    fund_type: str      # 基金类型: 股票型/混合型/债券型/指数型/ETF
    nav: float          # 最新净值
    nav_date: str       # 净值日期
    cumulative_nav: float  # 累计净值
    daily_return: float  # 日涨幅%
    weekly_return: float  # 周涨幅%
    monthly_return: float  # 月涨幅%
    quarterly_return: float  # 季度涨幅%
    yearly_return: float  # 年涨幅%
    ytd_return: float    # 今年来涨幅%
    setup_date: str      # 成立日期
    manager: str         # 基金经理
    company: str         # 管理公司
    scale: float         # 基金规模(亿)
    commission: float    # 手续费率%


@dataclass
class FundScreeningCriteria:
    """筛选条件"""
    # 收益类
    min_yield: float = None         # 最低收益率%
    max_yield: float = None         # 最高收益率%
    min_ytd: float = None           # 今年来最低
    min_monthly: float = None      # 近一月最低
    min_quarterly: float = None    # 近一季度最低
    min_yearly: float = None       # 近一年最低

    # 风险类
    max_volatility: float = None   # 最大波动率
    max_drawdown: float = None     # 最大回撤

    # 规模类
    min_scale: float = 1.0        # 最低规模(亿)
    max_scale: float = 100.0      # 最高规模(亿)

    # 费用类
    max_commission: float = 5.0   # 最高手续费率%

    # 类型
    fund_types: List[str] = None  # 基金类型列表


@dataclass
class FundScore:
    """基金评分"""
    code: str
    name: str
    total_score: float       # 综合评分
    yield_score: float       # 收益得分
    risk_score: float        # 风险得分
    stability_score: float   # 稳定性得分
    scale_score: float       # 规模得分
    ranking_percent: float    # 同类排名百分位


class FundScreener:
    """
    基金/ETF筛选器
    支持多维度筛选、评分、对比
    """

    # 常用ETF列表
    COMMON_ETFS = {
        '510050': ('沪深300ETF', '指数型'),
        '510300': ('沪深300ETF', '指数型'),
        '510500': ('中证500ETF', '指数型'),
        '159915': ('创业板ETF', '指数型'),
        '159919': ('沪深300ETF', '指数型'),
        '515000': ('科技ETF', '行业指数'),
        '515050': ('5GETF', '行业指数'),
        '512880': ('证券ETF', '行业指数'),
        '512760': ('芯片ETF', '行业指数'),
        '512660': ('军工ETF', '行业指数'),
        '515980': ('人工智能ETF', '行业指数'),
        '512010': ('医药ETF', '行业指数'),
        '515290': ('银行ETF', '行业指数'),
        '512800': ('银行ETF', '行业指数'),
        '159928': ('消费ETF', '行业指数'),
        '159868': ('新能源ETF', '行业指数'),
    }

    # 常用场外基金
    COMMON_FUNDS = {
        '000001': ('平安行业先锋', '混合型'),
        '110022': ('易方达消费行业', '股票型'),
        '001714': ('工银文体产业', '股票型'),
        '002001': ('华夏回报A', '混合型'),
        '163402': ('兴全趋势', '混合型'),
        '519068': ('汇添富成长', '混合型'),
        '260101': ('景顺长城优选', '混合型'),
        '481001': ('工银精选', '混合型'),
    }

    def __init__(self):
        self.fund_cache: Dict[str, FundInfo] = {}

    def get_etf_list(self) -> List[Tuple[str, str]]:
        """获取ETF列表"""
        return [(code, name) for code, (name, _) in self.COMMON_ETFS.items()]

    def get_fund_list(self) -> List[Tuple[str, str]]:
        """获取场外基金列表"""
        return [(code, name) for code, (name, _) in self.COMMON_FUNDS.items()]

    def get_all_funds(self) -> List[Tuple[str, str, str]]:
        """获取所有基金(代码, 名称, 类型)"""
        result = []
        for code, (name, ftype) in self.COMMON_ETFS.items():
            result.append((code, name, ftype))
        for code, (name, ftype) in self.COMMON_FUNDS.items():
            result.append((code, name, ftype))
        return result

    def screen_funds(
        self,
        criteria: FundScreeningCriteria,
        funds: List[Tuple[str, str]] = None
    ) -> List[FundInfo]:
        """
        筛选基金
        """
        if funds is None:
            # get_all_funds returns (code, name, type) - ignore type here
            all_funds = self.get_all_funds()
            funds = [(c, n) for c, n, _ in all_funds]

        results = []
        for item in funds:
            # Handle both 2-tuple and 3-tuple cases
            if len(item) == 3:
                code, name, _ = item
            else:
                code, name = item

            # 生成模拟数据（实际应该从数据源获取）
            fund = self._generate_fund_data(code, name)
            if fund is None:
                continue

            # 应用筛选条件
            if self._match_criteria(fund, criteria):
                results.append(fund)

        # 按收益率排序
        results.sort(key=lambda x: x.ytd_return, reverse=True)
        return results

    def _generate_fund_data(self, code: str, name: str) -> Optional[FundInfo]:
        """生成基金数据（模拟数据，实际应从数据源获取）"""
        import random
        random.seed(int(code) if code.isdigit() else hash(code))

        # 基金类型判断
        if code in self.COMMON_ETFS:
            fund_type = self.COMMON_ETFS[code][1]
        elif code in self.COMMON_FUNDS:
            fund_type = self.COMMON_FUNDS[code][1]
        else:
            fund_type = '混合型'

        # 生成随机收益数据
        base_return = random.uniform(-30, 50)
        return FundInfo(
            code=code,
            name=name,
            fund_type=fund_type,
            nav=round(random.uniform(0.5, 5.0), 3),
            nav_date=datetime.now().strftime('%Y-%m-%d'),
            cumulative_nav=round(random.uniform(0.8, 8.0), 3),
            daily_return=round(random.uniform(-3, 3), 2),
            weekly_return=round(base_return * 0.2, 2),
            monthly_return=round(base_return * 0.4, 2),
            quarterly_return=round(base_return * 0.7, 2),
            yearly_return=round(base_return * 1.2, 2),
            ytd_return=round(base_return, 2),
            setup_date='2015-01-01',
            manager='基金经理',
            company='基金公司',
            scale=round(random.uniform(1, 100), 2),
            commission=round(random.uniform(0, 1.5), 2)
        )

    def _match_criteria(self, fund: FundInfo, criteria: FundScreeningCriteria) -> bool:
        """检查基金是否匹配条件"""
        # 收益率筛选
        if criteria.min_yield is not None:
            if fund.ytd_return < criteria.min_yield:
                return False
        if criteria.max_yield is not None:
            if fund.ytd_return > criteria.max_yield:
                return False
        if criteria.min_ytd is not None:
            if fund.ytd_return < criteria.min_ytd:
                return False
        if criteria.min_monthly is not None:
            if fund.monthly_return < criteria.min_monthly:
                return False
        if criteria.min_quarterly is not None:
            if fund.quarterly_return < criteria.min_quarterly:
                return False
        if criteria.min_yearly is not None:
            if fund.yearly_return < criteria.min_yearly:
                return False

        # 规模筛选
        if criteria.min_scale is not None:
            if fund.scale < criteria.min_scale:
                return False
        if criteria.max_scale is not None:
            if fund.scale > criteria.max_scale:
                return False

        # 费用筛选
        if criteria.max_commission is not None:
            if fund.commission > criteria.max_commission:
                return False

        # 类型筛选
        if criteria.fund_types:
            if fund.fund_type not in criteria.fund_types:
                return False

        return True

    def score_funds(
        self,
        funds: List[FundInfo],
        benchmark_return: float = 0.0
    ) -> List[FundScore]:
        """
        对基金进行评分
        """
        if not funds:
            return []

        scores = []
        for fund in funds:
            # 收益得分 (40%权重)
            yield_score = self._calc_yield_score(fund)

            # 风险得分 (20%权重) - 波动率和回撤越低越好
            risk_score = self._calc_risk_score(fund)

            # 稳定性得分 (20%权重) - 各周期收益稳定越好
            stability_score = self._calc_stability_score(fund)

            # 规模得分 (20%权重) - 规模适中最好
            scale_score = self._calc_scale_score(fund)

            # 综合得分
            total_score = (
                yield_score * 0.4 +
                risk_score * 0.2 +
                stability_score * 0.2 +
                scale_score * 0.2
            )

            # 计算同类排名百分位
            all_yields = [f.ytd_return for f in funds]
            ranking_percent = sum(1 for y in all_yields if y < fund.ytd_return) / len(all_yields) * 100

            scores.append(FundScore(
                code=fund.code,
                name=fund.name,
                total_score=round(total_score, 2),
                yield_score=round(yield_score, 2),
                risk_score=round(risk_score, 2),
                stability_score=round(stability_score, 2),
                scale_score=round(scale_score, 2),
                ranking_percent=round(ranking_percent, 1)
            ))

        # 按综合得分排序
        scores.sort(key=lambda x: x.total_score, reverse=True)
        return scores

    def _calc_yield_score(self, fund: FundInfo) -> float:
        """计算收益得分 (0-100)"""
        # 使用今年来收益作为主要参考
        ytd = fund.ytd_return
        # 映射到0-100分
        score = (ytd + 50) / 100 * 100  # -50%~+50% 映射到 0-100
        return max(0, min(100, score))

    def _calc_risk_score(self, fund: FundInfo) -> float:
        """计算风险得分 (0-100) 波动率/回撤越低越好"""
        # 模拟波动率和回撤数据
        volatility = abs(fund.daily_return) * 15  # 估算年化波动率
        drawdown = volatility * 0.6  # 估算最大回撤

        # 风险得分：波动率和回撤越低得分越高
        vol_score = max(0, 100 - volatility * 2)
        dd_score = max(0, 100 - drawdown * 3)
        return (vol_score + dd_score) / 2

    def _calc_stability_score(self, fund: FundInfo) -> float:
        """计算稳定性得分 (0-100)"""
        # 各周期收益的标准差，越低越稳定
        returns = [
            fund.daily_return,
            fund.weekly_return,
            fund.monthly_return,
            fund.quarterly_return,
            fund.yearly_return
        ]
        std = np.std(returns) if len(returns) > 1 else 0
        # 标准差越低越稳定
        return max(0, 100 - std * 5)

    def _calc_scale_score(self, fund: FundInfo) -> float:
        """计算规模得分 (0-100)"""
        scale = fund.scale
        # 规模适中最好: 10-50亿最佳
        if 10 <= scale <= 50:
            return 100
        elif scale < 10:
            return scale * 10  # 太小得分低
        else:
            return max(0, 100 - (scale - 50) * 0.5)  # 太大得分也低

    def compare_funds(
        self,
        codes: List[str]
    ) -> pd.DataFrame:
        """
        对比多只基金
        """
        funds = []
        for code in codes:
            if code in self.COMMON_ETFS:
                name = self.COMMON_ETFS[code][0]
            elif code in self.COMMON_FUNDS:
                name = self.COMMON_FUNDS[code][0]
            else:
                name = f'基金{code}'

            fund = self._generate_fund_data(code, name)
            if fund:
                funds.append(fund)

        if not funds:
            return pd.DataFrame()

        # 构建对比表格
        data = []
        for f in funds:
            data.append({
                '代码': f.code,
                '名称': f.name,
                '类型': f.fund_type,
                '最新净值': f.nav,
                '日涨幅%': f.daily_return,
                '周涨幅%': f.weekly_return,
                '月涨幅%': f.monthly_return,
                '季涨幅%': f.quarterly_return,
                '年涨幅%': f.yearly_return,
                '今年来%': f.ytd_return,
                '规模(亿)': f.scale,
                '手续费%': f.commission,
            })

        return pd.DataFrame(data)

    def get_top_funds(
        self,
        top_n: int = 10,
        fund_type: str = None,
        sort_by: str = 'ytd_return'
    ) -> List[FundScore]:
        """
        获取排名靠前的基金
        """
        all_funds = self.get_all_funds()

        # 筛选类型
        if fund_type:
            if fund_type == 'ETF':
                all_funds = [(c, n) for c, n in self.get_etf_list()]
            elif fund_type == '场外':
                all_funds = [(c, n) for c, n in self.get_fund_list()]

        # 生成数据
        funds = []
        for code, name in all_funds:
            fund = self._generate_fund_data(code, name)
            if fund:
                funds.append(fund)

        # 排序
        if sort_by == 'ytd_return':
            funds.sort(key=lambda x: x.ytd_return, reverse=True)
        elif sort_by == 'monthly_return':
            funds.sort(key=lambda x: x.monthly_return, reverse=True)
        elif sort_by == 'yearly_return':
            funds.sort(key=lambda x: x.yearly_return, reverse=True)

        # 评分
        top_funds = funds[:top_n]
        return self.score_funds(top_funds)


class ETFTrader:
    """
    ETF交易工具
    支持实时行情、T+0交易、轮动策略
    """

    def __init__(self):
        self.screener = FundScreener()

    def get_realtime_quote(self, code: str) -> Dict:
        """
        获取ETF实时行情
        """
        if code not in self.screener.COMMON_ETFS:
            return {}

        name = self.screener.COMMON_ETFS[code][0]
        import random
        random.seed(hash(code))

        base_price = random.uniform(2, 5)
        return {
            'code': code,
            'name': name,
            'price': round(base_price, 3),
            'change': round(random.uniform(-3, 3), 2),
            'change_pct': round(random.uniform(-5, 5), 2),
            'volume': random.randint(1000000, 100000000),
            'amount': random.randint(5000000, 500000000),
            'high': round(base_price * 1.02, 3),
            'low': round(base_price * 0.98, 3),
            'open': round(base_price * 0.995, 3),
            'prev_close': round(base_price * 0.99, 3),
        }

    def get_quote_list(self, codes: List[str] = None) -> List[Dict]:
        """获取多个ETF实时行情"""
        if codes is None:
            codes = list(self.screener.COMMON_ETFS.keys())

        return [self.get_realtime_quote(code) for code in codes]

    def calculate_rotation(
        self,
        etf_list: List[str] = None,
        period: int = 20
    ) -> List[Dict]:
        """
        计算ETF轮动信号
        基于动量和趋势强度
        """
        if etf_list is None:
            etf_list = list(self.screener.COMMON_ETFS.keys())[:8]

        results = []
        for code in etf_list:
            quote = self.get_realtime_quote(code)

            # 生成模拟动量数据
            import random
            random.seed(hash(code + str(period)))

            momentum = random.uniform(-20, 30)
            trend_strength = random.uniform(0, 100)

            # 轮动信号
            signal = 'HOLD'
            if momentum > 15 and trend_strength > 70:
                signal = 'BUY'
            elif momentum < -10 or trend_strength < 30:
                signal = 'SELL'

            results.append({
                'code': code,
                'name': quote.get('name', code),
                'price': quote.get('price', 0),
                'momentum': round(momentum, 2),
                'trend_strength': round(trend_strength, 1),
                'signal': signal,
                'suggestion': self._get_rotation_suggestion(signal, momentum)
            })

        # 按动量排序
        results.sort(key=lambda x: x['momentum'], reverse=True)
        return results

    def _get_rotation_suggestion(self, signal: str, momentum: float) -> str:
        """获取轮动建议"""
        if signal == 'BUY':
            return f'强势买入，动量 {momentum:.1f}%'
        elif signal == 'SELL':
            return f'建议卖出，动量 {momentum:.1f}%'
        else:
            return f'持有观望，动量 {momentum:.1f}%'

    def scan_rotation_opportunities(self) -> Dict:
        """
        扫描轮动机会
        返回推荐的买入和卖出ETF
        """
        rotation_data = self.calculate_rotation()

        buy_candidates = [r for r in rotation_data if r['signal'] == 'BUY']
        sell_candidates = [r for r in rotation_data if r['signal'] == 'SELL']
        hold_candidates = [r for r in rotation_data if r['signal'] == 'HOLD']

        return {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'buy_signals': buy_candidates[:3],
            'sell_signals': sell_candidates[:3],
            'hold_signals': hold_candidates,
            'summary': f"推荐买入{len(buy_candidates)}个，卖出{len(sell_candidates)}个"
        }


def demo():
    """演示函数"""
    screener = FundScreener()

    print("=" * 60)
    print("Fund Screening System Demo")
    print("=" * 60)

    # 1. 获取ETF列表
    print("\n[ETF List]")
    etfs = screener.get_etf_list()
    for code, name in etfs[:5]:
        print(f"  {code} - {name}")

    # 2. 筛选基金
    print("\n[Fund Screening (YTD>10%)]")
    criteria = FundScreeningCriteria(min_ytd=10)
    results = screener.screen_funds(criteria)
    for fund in results[:5]:
        print(f"  {fund.code} {fund.name}: YTD {fund.ytd_return}%")

    # 3. 评分排名
    print("\n[ETF Score Ranking]")
    top_etfs = screener.get_top_funds(5, fund_type='ETF', sort_by='ytd_return')
    for i, score in enumerate(top_etfs, 1):
        print(f"  {i}. {score.name}: Score {score.total_score} (Top {score.ranking_percent}%)")

    # 4. 轮动信号
    print("\n[ETF Rotation Signals]")
    trader = ETFTrader()
    rotation = trader.scan_rotation_opportunities()
    print(f"  {rotation['summary']}")
    for sig in rotation['buy_signals']:
        print(f"  BUY: {sig['name']} - {sig['suggestion']}")


if __name__ == '__main__':
    demo()