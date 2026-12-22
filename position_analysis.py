"""
持仓分析模块 - 米筐风格 (增强版)
提供持仓详情、盈亏分析、风险控制、行业分析、相关性分析等功能
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import pandas as pd
import numpy as np


# 行业分类映射表
SECTOR_CLASSIFICATION = {
    # 消费
    '600519': '白酒', '000858': '白酒', '000596': '白酒', '000568': '白酒',
    '600887': '乳制品', '600132': '啤酒', '000100': '家电',
    # 金融
    '601318': '保险', '600036': '银行', '000001': '银行', '601166': '银行',
    '600030': '证券', '000166': '证券', '000776': '证券',
    # 医药
    '600276': '医药', '000661': '医药', '000538': '中药',
    # 科技
    '000333': '家电', '600050': '通信', '601888': '旅游消费',
    # 新能源
    '000338': '新能源', '002594': '新能源汽车',
    # 房地产
    '000002': '房地产', '001979': '房地产',
}

# 行业分类
SECTOR_LIST = [
    '白酒', '银行', '证券', '保险', '医药', '家电', '新能源',
    '房地产', '通信', '食品饮料', '服装纺织', '医药生物', '电子',
    '计算机', '传媒', '军工', '化工', '机械设备', '汽车', '旅游', '其他'
]


@dataclass
class Position:
    """单个持仓"""
    code: str           # 股票代码
    name: str           # 股票名称
    shares: int         # 持股数量
    avg_cost: float     # 平均成本价
    current_price: float  # 当前价格
    market_value: float   # 市值
    unrealized_pnl: float  # 浮动盈亏
    unrealized_pnl_pct: float  # 浮动盈亏比例%
    position_pct: float  # 持仓占比%
    sector: str = '其他'  # 行业
    date: str = None    # 建仓日期
    holding_days: int = 0  # 持有天数

    def to_dict(self) -> Dict:
        return {
            'code': self.code,
            'name': self.name,
            'shares': self.shares,
            'avg_cost': round(self.avg_cost, 2),
            'current_price': round(self.current_price, 2),
            'market_value': round(self.market_value, 2),
            'unrealized_pnl': round(self.unrealized_pnl, 2),
            'unrealized_pnl_pct': round(self.unrealized_pnl_pct, 2),
            'position_pct': round(self.position_pct, 2),
            'sector': self.sector,
            'date': self.date or '',
            'holding_days': self.holding_days
        }


@dataclass
class SectorAllocation:
    """行业配置分析"""
    sector: str
    market_value: float
    allocation_pct: float
    position_count: int
    avg_cost: float
    avg_return_pct: float
    sector_risk: float  # 行业波动率
    top_holding: str = ''
    sector_trend: str = 'neutral'  # bullish/bearish/neutral


@dataclass
class CorrelationPair:
    """相关性配对"""
    code1: str
    code2: str
    correlation: float
    risk_concentration: float  # 风险集中度


@dataclass
class PositionPerformance:
    """持仓表现分析"""
    code: str
    name: str
    return_pct: float
    volatility: float
    sharpe: float
    max_drawdown: float
    beta: float
    alpha: float
    trade_count: int
    win_rate: float


@dataclass
class PositionTrade:
    """持仓交易记录"""
    date: str
    action: str  # BUY/SELL
    shares: int
    price: float
    amount: float  # 交易金额
    commission: float  # 手续费
    pnl: float  # 实现盈亏（仅SELL有）


@dataclass
class PortfolioAnalysis:
    """组合分析"""
    total_market_value: float   # 总市值
    total_cost: float           # 总成本
    total_unrealized_pnl: float  # 总浮动盈亏
    total_unrealized_pnl_pct: float  # 总浮动盈亏比例%
    cash: float                 # 可用资金
    total_assets: float         # 总资产
    positions: List[Position]   # 持仓列表
    position_count: int         # 持仓数量

    def to_dict(self) -> Dict:
        return {
            'total_market_value': round(self.total_market_value, 2),
            'total_cost': round(self.total_cost, 2),
            'total_unrealized_pnl': round(self.total_unrealized_pnl, 2),
            'total_unrealized_pnl_pct': round(self.total_unrealized_pnl_pct, 2),
            'cash': round(self.cash, 2),
            'total_assets': round(self.total_assets, 2),
            'position_count': self.position_count,
            'positions': [p.to_dict() for p in self.positions]
        }


@dataclass
class RiskAlert:
    """风险警报"""
    alert_type: str  # CONCENTRATION/Volatility/LIMIT
    message: str
    severity: str  # LOW/MEDIUM/HIGH
    details: Dict


class PositionAnalyzer:
    """持仓分析器"""

    def __init__(self, initial_cash: float = 100000.0):
        self.initial_cash = initial_cash
        self.positions: Dict[str, Dict] = {}  # code -> {shares, avg_cost, name, date}
        self.trades: List[PositionTrade] = []
        self.cash = initial_cash
        self.commission_rate = 0.0003
        self.stamp_tax = 0.001

    def add_position(self, code: str, name: str, shares: int, price: float, date: str = None):
        """添加持仓"""
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')

        cost = shares * price * (1 + self.commission_rate + self.stamp_tax)

        if code in self.positions:
            # 追加买入
            old = self.positions[code]
            total_shares = old['shares'] + shares
            total_cost = old['shares'] * old['avg_cost'] + shares * price
            new_avg_cost = total_cost / total_shares
            self.positions[code] = {
                'shares': total_shares,
                'avg_cost': new_avg_cost,
                'name': name,
                'date': old['date']  # 保持首次买入日期
            }
        else:
            self.positions[code] = {
                'shares': shares,
                'avg_cost': price,
                'name': name,
                'date': date
            }

        self.cash -= cost

        self.trades.append(PositionTrade(
            date=date,
            action='BUY',
            shares=shares,
            price=price,
            amount=cost,
            commission=cost * self.commission_rate,
            pnl=0.0
        ))

    def close_position(self, code: str, shares: int, price: float, date: str = None) -> float:
        """平仓，返回盈亏"""
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')

        if code not in self.positions:
            return 0.0

        pos = self.positions[code]
        close_shares = min(shares, pos['shares'])
        revenue = close_shares * price * (1 - self.commission_rate - self.stamp_tax)
        cost = close_shares * pos['avg_cost'] * (1 + self.commission_rate + self.stamp_tax)
        pnl = revenue - cost

        if close_shares == pos['shares']:
            del self.positions[code]
        else:
            self.positions[code]['shares'] -= close_shares

        self.cash += revenue

        self.trades.append(PositionTrade(
            date=date,
            action='SELL',
            shares=close_shares,
            price=price,
            amount=revenue,
            commission=revenue * self.commission_rate,
            pnl=pnl
        ))

        return pnl

    def update_prices(self, prices: Dict[str, float]) -> PortfolioAnalysis:
        """更新持仓价格，计算盈亏"""
        positions_list = []
        total_market_value = 0.0
        total_cost = 0.0

        for code, pos in self.positions.items():
            current_price = prices.get(code, pos['avg_cost'])
            market_value = pos['shares'] * current_price
            cost = pos['shares'] * pos['avg_cost']
            unrealized_pnl = market_value - cost
            unrealized_pnl_pct = (unrealized_pnl / cost * 100) if cost > 0 else 0

            total_market_value += market_value
            total_cost += cost

            positions_list.append(Position(
                code=code,
                name=pos['name'],
                shares=pos['shares'],
                avg_cost=pos['avg_cost'],
                current_price=current_price,
                market_value=market_value,
                unrealized_pnl=unrealized_pnl,
                unrealized_pnl_pct=unrealized_pnl_pct,
                position_pct=0,  # 待计算
                date=pos['date']
            ))

        # 计算持仓占比
        total_assets = total_market_value + self.cash
        for pos in positions_list:
            pos.position_pct = (pos.market_value / total_assets * 100) if total_assets > 0 else 0

        total_unrealized_pnl = total_market_value - total_cost
        total_unrealized_pnl_pct = (total_unrealized_pnl / total_cost * 100) if total_cost > 0 else 0

        return PortfolioAnalysis(
            total_market_value=total_market_value,
            total_cost=total_cost,
            total_unrealized_pnl=total_unrealized_pnl,
            total_unrealized_pnl_pct=total_unrealized_pnl_pct,
            cash=self.cash,
            total_assets=total_assets,
            positions=positions_list,
            position_count=len(positions_list)
        )

    def check_risk_alerts(self, portfolio: PortfolioAnalysis) -> List[RiskAlert]:
        """风险警报检查"""
        alerts = []

        # 1. 集中度风险：单只股票持仓超过20%
        for pos in portfolio.positions:
            if pos.position_pct > 20:
                alerts.append(RiskAlert(
                    alert_type='CONCENTRATION',
                    message=f"{pos.name}({pos.code})持仓占比{pos.position_pct:.1f}%，超过20%集中度限制",
                    severity='HIGH' if pos.position_pct > 30 else 'MEDIUM',
                    details={'code': pos.code, 'position_pct': pos.position_pct}
                ))

        # 2. 浮亏风险：单只股票浮亏超过15%
        if abs(pos.unrealized_pnl_pct) > 15:
            alerts.append(RiskAlert(
                alert_type='VOLATILITY',
                message=f"{pos.name}({pos.code})浮亏{abs(pos.unrealized_pnl_pct):.1f}%，建议关注",
                severity='HIGH' if abs(pos.unrealized_pnl_pct) > 25 else 'MEDIUM',
                details={'code': pos.code, 'pnl_pct': pos.unrealized_pnl_pct}
            ))

        # 3. 整体风险：总浮动盈亏低于-10%
        if portfolio.total_unrealized_pnl_pct < -10:
            alerts.append(RiskAlert(
                alert_type='LIMIT',
                message=f"组合整体浮亏{abs(portfolio.total_unrealized_pnl_pct):.1f}%，超过10%止损线",
                severity='HIGH',
                details={'total_pnl_pct': portfolio.total_unrealized_pnl_pct}
            ))

        # 4. 仓位风险：持仓数量过少（少于3只）
        if portfolio.position_count < 3 and portfolio.position_count > 0:
            alerts.append(RiskAlert(
                alert_type='CONCENTRATION',
                message=f"持仓过于集中，仅持有{portfolio.position_count}只股票",
                severity='LOW',
                details={'position_count': portfolio.position_count}
            ))

        return alerts

    def get_position_summary(self) -> Dict[str, Any]:
        """获取持仓摘要"""
        if not self.positions:
            return {
                'position_count': 0,
                'total_cost': 0,
                'total_market_value': 0,
                'realized_pnl': sum(t.pnl for t in self.trades),
                'trade_count': len(self.trades)
            }

        realized_pnl = sum(t.pnl for t in self.trades)
        total_cost = sum(p['shares'] * p['avg_cost'] for p in self.positions.values())

        return {
            'position_count': len(self.positions),
            'total_cost': round(total_cost, 2),
            'realized_pnl': round(realized_pnl, 2),
            'trade_count': len(self.trades),
            'cash': round(self.cash, 2)
        }

    def export_trade_history(self) -> pd.DataFrame:
        """导出交易历史"""
        if not self.trades:
            return pd.DataFrame()

        data = [{
            'date': t.date,
            'action': t.action,
            'shares': t.shares,
            'price': t.price,
            'amount': round(t.amount, 2),
            'commission': round(t.commission, 2),
            'pnl': round(t.pnl, 2)
        } for t in self.trades]

        return pd.DataFrame(data)

    def calculate_position_metrics(self, code: str, current_price: float) -> Dict[str, float]:
        """计算持仓详细指标"""
        if code not in self.positions:
            return {}

        pos = self.positions[code]
        market_value = pos['shares'] * current_price
        cost = pos['shares'] * pos['avg_cost']
        pnl = market_value - cost
        pnl_pct = (pnl / cost * 100) if cost > 0 else 0

        return {
            'code': code,
            'name': pos['name'],
            'shares': pos['shares'],
            'avg_cost': pos['avg_cost'],
            'current_price': current_price,
            'market_value': market_value,
            'cost': cost,
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'holding_days': (datetime.now() - datetime.strptime(pos['date'], '%Y-%m-%d')).days
        }

    def get_sector_allocation(self, prices: Dict[str, float]) -> List[SectorAllocation]:
        """
        获取行业配置分析
        """
        sector_data: Dict[str, Dict] = {}

        for code, pos in self.positions.items():
            sector = pos.get('sector', SECTOR_CLASSIFICATION.get(code, '其他'))
            current_price = prices.get(code, pos['avg_cost'])
            market_value = pos['shares'] * current_price
            cost = pos['shares'] * pos['avg_cost']
            pnl_pct = (market_value - cost) / cost * 100 if cost > 0 else 0

            if sector not in sector_data:
                sector_data[sector] = {
                    'market_value': 0,
                    'positions': [],
                    'costs': [],
                    'returns': []
                }

            sector_data[sector]['market_value'] += market_value
            sector_data[sector]['positions'].append(code)
            sector_data[sector]['costs'].append(cost)
            sector_data[sector]['returns'].append(pnl_pct)

        total_market_value = sum(s['market_value'] for s in sector_data.values())

        allocations = []
        for sector, data in sector_data.items():
            if total_market_value > 0:
                alloc_pct = data['market_value'] / total_market_value * 100
            else:
                alloc_pct = 0

            allocations.append(SectorAllocation(
                sector=sector,
                market_value=data['market_value'],
                allocation_pct=alloc_pct,
                position_count=len(data['positions']),
                avg_cost=sum(data['costs']) / len(data['costs']) if data['costs'] else 0,
                avg_return_pct=sum(data['returns']) / len(data['returns']) if data['returns'] else 0,
                sector_risk=0,  # 需要历史数据计算
                top_holding=data['positions'][0] if data['positions'] else '',
                sector_trend='neutral'
            ))

        # 按市值排序
        allocations.sort(key=lambda x: x.market_value, reverse=True)
        return allocations

    def calculate_portfolio_correlation(
        self,
        price_history: Dict[str, pd.DataFrame]
    ) -> List[CorrelationPair]:
        """
        计算持仓间的相关性
        需要历史价格数据
        """
        if len(self.positions) < 2 or not price_history:
            return []

        # 提取收盘价序列
        codes = [code for code in self.positions.keys() if code in price_history]
        if len(codes) < 2:
            return []

        # 对齐价格数据
        aligned_prices = pd.DataFrame()
        for code in codes:
            df = price_history[code]
            if 'close' in df.columns:
                aligned_prices[code] = df['close']

        if aligned_prices.empty or aligned_prices.shape[0] < 10:
            return []

        # 计算收益率相关性
        returns = aligned_prices.pct_change().dropna()

        if returns.shape[1] < 2 or returns.shape[0] < 10:
            return []

        corr_matrix = returns.corr()

        correlation_pairs = []
        seen = set()
        for i, code1 in enumerate(corr_matrix.columns):
            for j, code2 in enumerate(corr_matrix.columns):
                if i >= j:
                    continue
                pair_key = tuple(sorted([code1, code2]))
                if pair_key in seen:
                    continue
                seen.add(pair_key)

                corr = corr_matrix.loc[code1, code2]
                if pd.notna(corr):
                    # 相关性风险：如果两只股票高度相关，同时下跌风险大
                    risk_conc = abs(corr) if corr > 0.7 else 0
                    correlation_pairs.append(CorrelationPair(
                        code1=code1,
                        code2=code2,
                        correlation=corr,
                        risk_concentration=risk_conc
                    ))

        # 按相关性排序
        correlation_pairs.sort(key=lambda x: x.risk_concentration, reverse=True)
        return correlation_pairs

    def calculate_beta_for_position(
        self,
        code: str,
        price_history: pd.DataFrame,
        benchmark_code: str = '000001',
        benchmark_history: pd.DataFrame = None
    ) -> float:
        """
        计算单个持仓的Beta值
        需要个股和基准的历史数据
        """
        if code not in self.positions or 'close' not in price_history.columns:
            return 1.0

        if benchmark_history is None or 'close' not in benchmark_history.columns:
            return 1.0  # 默认Beta=1

        # 对齐数据
        stock_returns = price_history['close'].pct_change().dropna()
        bench_returns = benchmark_history['close'].pct_change().dropna()

        min_len = min(len(stock_returns), len(bench_returns))
        if min_len < 20:
            return 1.0

        stock_ret = stock_returns.iloc[-min_len:].reset_index(drop=True)
        bench_ret = bench_returns.iloc[-min_len:].reset_index(drop=True)

        # 计算Beta
        covariance = stock_ret.cov(bench_ret)
        bench_variance = bench_ret.var()

        if bench_variance == 0:
            return 1.0

        beta = covariance / bench_variance
        return float(beta)

    def generate_rebalancing_suggestions(
        self,
        target_weights: Dict[str, float],
        prices: Dict[str, float],
        tolerance: float = 0.05
    ) -> List[Dict]:
        """
        生成调仓建议
        返回需要买入/卖出的股票列表
        """
        total_assets = sum(
            pos['shares'] * prices.get(code, pos['avg_price'])
            for code, pos in self.positions.items()
        ) + self.cash

        if total_assets <= 0:
            return []

        suggestions = []

        # 现有持仓权重
        current_weights = {}
        for code, pos in self.positions.items():
            mv = pos['shares'] * prices.get(code, pos['avg_price'])
            current_weights[code] = mv / total_assets

        # 目标持仓权重
        all_codes = set(list(current_weights.keys()) + list(target_weights.keys()))

        for code in all_codes:
            current_w = current_weights.get(code, 0)
            target_w = target_weights.get(code, 0)
            diff = target_w - current_w

            if abs(diff) > tolerance:
                current_price = prices.get(code, 0)
                if current_price <= 0:
                    continue

                value_diff = diff * total_assets
                shares_diff = int(abs(value_diff) / current_price / 100) * 100

                suggestions.append({
                    'code': code,
                    'name': self.positions.get(code, {}).get('name', code),
                    'action': 'BUY' if diff > 0 else 'SELL',
                    'shares': shares_diff,
                    'value': shares_diff * current_price,
                    'current_weight': round(current_w * 100, 2),
                    'target_weight': round(target_w * 100, 2),
                    'weight_diff': round(diff * 100, 2)
                })

        # 按权重变化排序
        suggestions.sort(key=lambda x: abs(x['weight_diff']), reverse=True)
        return suggestions

    def analyze_sector_rotation(
        self,
        sector_performance: Dict[str, float]  # 行业近N日涨跌幅
    ) -> Dict[str, str]:
        """
        分析行业轮动，给出配置建议
        sector_performance: 行业 -> 涨跌幅
        """
        if not sector_performance:
            return {}

        # 获取当前行业配置
        sector_current = {}
        for code, pos in self.positions.items():
            sector = pos.get('sector', SECTOR_CLASSIFICATION.get(code, '其他'))
            mv = pos['shares'] * pos['avg_price']
            sector_current[sector] = sector_current.get(sector, 0) + mv

        # 找出强势行业和弱势行业
        sorted_sectors = sorted(sector_performance.items(), key=lambda x: x[1], reverse=True)

        recommendations = {}
        strong_sectors = [s[0] for s in sorted_sectors[:3]]
        weak_sectors = [s[0] for s in sorted_sectors[-3:]]

        for sector in sector_current:
            if sector in strong_sectors:
                recommendations[sector] = 'OVERWEIGHT'  # 超配
            elif sector in weak_sectors:
                recommendations[sector] = 'UNDERWEIGHT'  # 低配
            else:
                recommendations[sector] = 'NEUTRAL'

        return recommendations

    def calculate_portfolio_metrics(
        self,
        prices: Dict[str, float],
        benchmark_returns: pd.Series = None
    ) -> Dict[str, float]:
        """
        计算组合综合指标
        """
        total_market_value = sum(
            pos['shares'] * prices.get(code, pos['avg_price'])
            for code, pos in self.positions.items()
        )
        total_assets = total_market_value + self.cash

        if total_assets <= 0:
            return {}

        # 组合收益率
        total_cost = sum(pos['shares'] * pos['avg_cost'] for pos in self.positions.values())
        portfolio_return = (total_market_value - total_cost) / total_cost if total_cost > 0 else 0

        # 简化波动率估算（使用持仓分散度）
        if len(self.positions) > 1:
            returns_list = []
            for code, pos in self.positions.items():
                pnl_pct = (prices.get(code, pos['avg_price']) - pos['avg_cost']) / pos['avg_cost']
                returns_list.append(pnl_pct)

            portfolio_volatility = np.std(returns_list) * np.sqrt(252) if len(returns_list) > 1 else 0
        else:
            portfolio_volatility = 0.2  # 默认20%波动率

        # 夏普比率
        risk_free_rate = 0.03
        if portfolio_volatility > 0:
            sharpe = (portfolio_return - risk_free_rate) / portfolio_volatility
        else:
            sharpe = 0

        return {
            'total_market_value': round(total_market_value, 2),
            'total_cost': round(total_cost, 2),
            'total_assets': round(total_assets, 2),
            'cash': round(self.cash, 2),
            'cash_pct': round(self.cash / total_assets, 4),
            'position_pct': round(total_market_value / total_assets, 4),
            'portfolio_return': round(portfolio_return, 4),
            'portfolio_return_pct': round(portfolio_return * 100, 2),
            'portfolio_volatility': round(portfolio_volatility, 4),
            'sharpe_ratio': round(sharpe, 2),
            'position_count': len(self.positions),
            'sector_count': len(set(pos.get('sector', '其他') for pos in self.positions.values()))
        }

    def export_portfolio_report(self, prices: Dict[str, float]) -> Dict[str, Any]:
        """
        导出完整组合报告
        """
        # 持仓分析
        portfolio_analysis = self.update_prices(prices)

        # 风险警报
        risk_alerts = self.check_risk_alerts(portfolio_analysis)

        # 行业配置
        sector_alloc = self.get_sector_allocation(prices)

        # 组合指标
        metrics = self.calculate_portfolio_metrics(prices)

        # 持仓摘要
        summary = self.get_position_summary()

        return {
            'timestamp': datetime.now().isoformat(),
            'portfolio': portfolio_analysis.to_dict(),
            'risk_alerts': [
                {'type': a.alert_type, 'severity': a.severity, 'message': a.message}
                for a in risk_alerts
            ],
            'sector_allocation': [
                {
                    'sector': s.sector,
                    'market_value': round(s.market_value, 2),
                    'allocation_pct': round(s.allocation_pct, 2),
                    'position_count': s.position_count,
                    'avg_return_pct': round(s.avg_return_pct, 2)
                }
                for s in sector_alloc
            ],
            'metrics': metrics,
            'summary': summary,
            'trade_history': self.export_trade_history().to_dict('records') if len(self.trades) > 0 else []
        }