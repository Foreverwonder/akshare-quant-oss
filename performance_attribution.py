"""
绩效归因分析模块 (JoinQuant风格)
提供多维度、多层级的绩效归因分析
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from dataclasses import dataclass
import pandas as pd
import numpy as np


@dataclass
class AttributionResult:
    """归因分析结果"""
    total_return: float          # 总收益
    benchmark_return: float      # 基准收益
    excess_return: float         # 超额收益 (Alpha)
    attribution: Dict            # 归因分解
    risk_contribution: Dict       # 风险贡献

    def to_dict(self) -> Dict:
        return {
            'total_return': round(self.total_return * 100, 2),
            'benchmark_return': round(self.benchmark_return * 100, 2),
            'excess_return': round(self.excess_return * 100, 2),
            'attribution': self.attribution,
            'risk_contribution': self.risk_contribution
        }


@dataclass
class SectorAttribution:
    """行业归因"""
    sector: str
    weight: float                # 权重
    return_contribution: float   # 收益贡献
    selection_effect: float      # 选股效应
    allocation_effect: float     # 配置效应
    interaction_effect: float    # 交互效应


@dataclass
class FactorAttribution:
    """因子归因"""
    factor: str
    exposure: float              # 因子暴露度
    return_contribution: float    # 因子收益贡献
    risk_contribution: float     # 因子风险贡献


class PerformanceAttribution:
    """
    绩效归因分析器 (JoinQuant风格)

    支持:
    1. Brinson归因 - 行业配置、选股效应
    2. 因子归因 - 市场、市值、价值、动量等
    3. 风险归因 - 波动率、Beta等
    4. 持仓归因 - 个股权重收益分解
    """

    def __init__(self, risk_free_rate: float = 0.03):
        self.risk_free_rate = risk_free_rate

    def calculate_brinson_attribution(
        self,
        portfolio_weights: Dict[str, float],  # code -> weight
        portfolio_returns: Dict[str, float],  # code -> return
        benchmark_weights: Dict[str, float],  # code -> weight
        benchmark_returns: Dict[str, float],   # code -> return
        sector_map: Dict[str, str] = None     # code -> sector
    ) -> Dict:
        """
        Brinson归因分析

        收益分解:
        - 配置效应 (Allocation): 行业权重偏离带来的收益
        - 选股效应 (Selection): 行业内选股带来的收益
        - 交互效应 (Interaction): 配置和选股的交叉影响
        """
        if sector_map is None:
            # 默认所有股票在同一行业
            sector_map = {code: '全市场' for code in portfolio_weights.keys()}

        # 按行业分组
        portfolio_sectors: Dict[str, List[str]] = {}
        benchmark_sectors: Dict[str, List[str]] = {}

        for code, weight in portfolio_weights.items():
            sector = sector_map.get(code, '未分类')
            if sector not in portfolio_sectors:
                portfolio_sectors[sector] = []
            portfolio_sectors[sector].append(code)

        for code, weight in benchmark_weights.items():
            sector = sector_map.get(code, '未分类')
            if sector not in benchmark_sectors:
                benchmark_sectors[sector] = []
            benchmark_sectors[sector].append(code)

        # 计算各行业效应
        allocation_effects = {}
        selection_effects = {}
        interaction_effects = {}

        all_sectors = set(portfolio_sectors.keys()) | set(benchmark_sectors.keys())

        for sector in all_sectors:
            # 组合权重
            port_codes = portfolio_sectors.get(sector, [])
            bench_codes = benchmark_sectors.get(sector, [])

            port_weight = sum(portfolio_weights.get(c, 0) for c in port_codes)
            bench_weight = sum(benchmark_weights.get(c, 0) for c in bench_codes)

            # 组合收益
            port_return = np.mean([portfolio_returns.get(c, 0) for c in port_codes]) if port_codes else 0
            bench_return = np.mean([benchmark_returns.get(c, 0) for c in bench_codes]) if bench_codes else 0

            # 全市场平均收益
            market_return = np.mean(list(portfolio_returns.values())) if portfolio_returns else 0

            # 配置效应: (组合权重 - 基准权重) * 全市场收益
            alloc_eff = (port_weight - bench_weight) * market_return

            # 选股效应: 基准权重 * (组合收益 - 全市场收益)
            select_eff = bench_weight * (port_return - market_return)

            # 交互效应: (组合权重 - 基准权重) * (组合收益 - 全市场收益)
            interact_eff = (port_weight - bench_weight) * (port_return - market_return)

            allocation_effects[sector] = alloc_eff
            selection_effects[sector] = select_eff
            interaction_effects[sector] = interact_eff

        # 汇总
        total_alloc = sum(allocation_effects.values())
        total_select = sum(selection_effects.values())
        total_interact = sum(interaction_effects.values())

        return {
            'total_allocation_effect': round(total_alloc * 100, 4),
            'total_selection_effect': round(total_select * 100, 4),
            'total_interaction_effect': round(total_interact * 100, 4),
            'details': {
                sector: {
                    'allocation': round(allocation_effects[sector] * 100, 4),
                    'selection': round(selection_effects[sector] * 100, 4),
                    'interaction': round(interaction_effects[sector] * 100, 4)
                }
                for sector in all_sectors
            }
        }

    def calculate_factor_attribution(
        self,
        portfolio_returns: pd.Series,
        benchmark_returns: pd.Series,
        factor_exposures: Dict[str, float] = None  # 因子暴露度
    ) -> Dict:
        """
        因子归因分析

        常见因子:
        - 市场因子 (MKT): Beta
        - 市值因子 (SMB): 小盘股效应
        - 价值因子 (HML): 市净率效应
        - 动量因子 (MOM): 短期动量
        """
        if factor_exposures is None:
            # 使用简化假设
            factor_exposures = {
                'market_beta': 1.0,
                'size_effect': 0.0,
                'value_effect': 0.0,
                'momentum_effect': 0.0
            }

        # 对齐收益率序列
        aligned_port = portfolio_returns.dropna()
        aligned_bench = benchmark_returns.reindex(aligned_port.index).dropna()

        min_len = min(len(aligned_port), len(aligned_bench))
        if min_len < 10:
            return {'error': '数据长度不足'}

        aligned_port = aligned_port.iloc[-min_len:]
        aligned_bench = aligned_bench.iloc[-min_len:]

        # 计算超额收益
        excess_returns = aligned_port - aligned_bench

        # 市场因子贡献 (Beta * 基准收益)
        covariance = np.cov(aligned_port, aligned_bench)[0][1]
        bench_variance = np.var(aligned_bench)
        beta = covariance / bench_variance if bench_variance > 0 else 1.0
        market_contribution = beta * aligned_bench.mean() * 252

        # Alpha (超额收益的均值)
        alpha = excess_returns.mean() * 252

        # 残差收益 (无法被因子解释的部分)
        residual_return = alpha  # 简化处理

        # 风险贡献
        total_risk = excess_returns.std() * np.sqrt(252)
        market_risk_contribution = beta * aligned_bench.std() * np.sqrt(252)
        residual_risk = np.sqrt(max(0, total_risk**2 - market_risk_contribution**2))

        return {
            'alpha': round(alpha * 100, 2),
            'beta': round(beta, 3),
            'market_contribution': round(market_contribution * 100, 2),
            'residual_return': round(residual_return * 100, 2),
            'total_excess_return': round(excess_returns.mean() * 252 * 100, 2),
            'risk_contribution': {
                'market_risk': round(market_risk_contribution * 100, 2),
                'residual_risk': round(residual_risk * 100, 2)
            },
            'factor_exposures': factor_exposures
        }

    def calculate_risk_attribution(
        self,
        portfolio_weights: Dict[str, float],
        stock_returns: Dict[str, pd.Series],
        benchmark_returns: pd.Series = None
    ) -> Dict:
        """
        风险归因分析

        计算各股票/行业对组合风险的贡献
        """
        if not portfolio_weights or not stock_returns:
            return {'error': '数据不足'}

        # 计算各股票收益率
        returns_df = pd.DataFrame(stock_returns)
        if returns_df.empty:
            return {'error': '无收益率数据'}

        # 组合收益率
        port_returns = pd.Series({
            date: sum(
                portfolio_weights.get(code, 0) * returns_df.loc[date, code]
                for code in returns_df.columns
                if code in portfolio_weights and date in returns_df.index
            )
            for date in returns_df.index
        })

        # 波动率
        port_volatility = port_returns.std() * np.sqrt(252)

        # 各股票风险贡献 (使用边际风险贡献 MRC)
        marginal_risk_contributions = {}
        component_risks = {}

        for code in portfolio_weights.keys():
            if code in returns_df.columns:
                cov_with_port = np.cov(returns_df[code], port_returns)[0][1]
                weight = portfolio_weights[code]
                mrc = cov_with_port / port_volatility if port_volatility > 0 else 0
                component_risk = weight * mrc
                marginal_risk_contributions[code] = round(mrc, 4)
                component_risks[code] = round(component_risk, 4)

        # 按风险贡献排序
        sorted_risks = sorted(
            component_risks.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )

        return {
            'portfolio_volatility': round(port_volatility * 100, 2),
            'component_risks': dict(sorted_risks[:10]),  # 前10大风险来源
            'marginal_risk_contributions': marginal_risk_contributions,
            'risk_concentration': round(
                sum(rc**2 for rc in component_risks.values()) / (port_volatility**2)
                if port_volatility > 0 else 0,
                4
            )
        }

    def calculate_holding_attribution(
        self,
        initial_weights: Dict[str, float],
        final_weights: Dict[str, float],
        stock_returns: Dict[str, float],
        benchmark_return: float
    ) -> Dict:
        """
        持仓归因分析

        分解收益来源:
        1. 持仓变动收益 (Trade Return)
        2. 持仓权重收益 (Weight Return)
        3. 个股选择收益 (Selection Return)
        """
        all_codes = set(initial_weights.keys()) | set(final_weights.keys())

        trade_effect = 0.0
        weight_effect = 0.0
        selection_effect = 0.0

        for code in all_codes:
            init_w = initial_weights.get(code, 0)
            final_w = final_weights.get(code, 0)
            stock_ret = stock_returns.get(code, 0)

            # 权重变化带来的收益
            weight_effect += (final_w - init_w) * stock_ret

            # 交易带来的收益 (简化)
            if final_w > init_w:
                # 增持
                trade_effect += (final_w - init_w) * stock_ret
            else:
                # 减持
                trade_effect += (final_w - init_w) * stock_ret

            # 选股收益
            selection_effect += final_w * (stock_ret - benchmark_return)

        return {
            'weight_effect': round(weight_effect * 100, 4),
            'trade_effect': round(trade_effect * 100, 4),
            'selection_effect': round(selection_effect * 100, 4),
            'total_attribution': round(
                (weight_effect + trade_effect + selection_effect) * 100, 4
            )
        }

    def generate_attribution_report(
        self,
        portfolio_values: List[Dict],  # [{date, value}]
        benchmark_values: List[Dict],
        positions_history: List[Dict],  # 各时点的持仓
        stock_returns: Dict[str, pd.Series],  # code -> returns
        sector_map: Dict[str, str] = None
    ) -> Dict:
        """
        生成完整归因报告

        Returns:
            包含所有归因分析结果的字典
        """
        if not portfolio_values or len(portfolio_values) < 2:
            return {'error': '数据不足'}

        # 计算收益率序列
        port_values = pd.Series([p['value'] for p in portfolio_values])
        bench_values = pd.Series([p['value'] for p in benchmark_values])

        port_returns = port_values.pct_change().dropna()
        bench_returns = bench_values.pct_change().dropna()

        # 总收益
        total_return = (port_values.iloc[-1] / port_values.iloc[0] - 1)
        bench_return = (bench_values.iloc[-1] / bench_values.iloc[0] - 1)
        excess_return = total_return - bench_return

        # 获取最新持仓权重
        if positions_history:
            latest_positions = positions_history[-1]
            port_weights = latest_positions.get('weights', {})
        else:
            # 使用默认等权
            port_weights = {code: 1.0/len(stock_returns) for code in stock_returns.keys()}

        # 基准持仓 (等权或自定义)
        bench_weights = {code: 1.0/len(stock_returns) for code in stock_returns.keys()}

        # 各股票收益
        stock_rets = {}
        for code, ret_series in stock_returns.items():
            stock_rets[code] = (ret_series.iloc[-1] / ret_series.iloc[0] - 1) if len(ret_series) > 0 else 0

        # Brinson归因
        brinson = self.calculate_brinson_attribution(
            port_weights, stock_rets, bench_weights, stock_rets, sector_map
        )

        # 因子归因
        factor = self.calculate_factor_attribution(port_returns, bench_returns)

        # 风险归因
        risk = self.calculate_risk_attribution(port_weights, stock_returns, bench_returns)

        # 汇总报告
        return {
            'summary': {
                'total_return': round(total_return * 100, 2),
                'benchmark_return': round(bench_return * 100, 2),
                'excess_return': round(excess_return * 100, 2),
                'annualized_return': round((1 + total_return) ** (252 / len(port_returns)) - 1, 4) * 100,
                'annualized_bench': round((1 + bench_return) ** (252 / len(bench_returns)) - 1, 4) * 100
            },
            'brinson_attribution': brinson,
            'factor_attribution': factor,
            'risk_attribution': risk,
            'recommendations': self._generate_recommendations(
                brinson, factor, risk, port_weights
            )
        }

    def _generate_recommendations(
        self,
        brinson: Dict,
        factor: Dict,
        risk: Dict,
        weights: Dict[str, float]
    ) -> List[str]:
        """生成归因解读和建议"""
        recommendations = []

        # 基于Brinson归因
        if brinson.get('total_allocation_effect', 0) > 0.5:
            recommendations.append("✓ 行业配置效应为正，超配行业表现优于市场")
        elif brinson.get('total_allocation_effect', 0) < -0.5:
            recommendations.append("✗ 行业配置效应为负，需优化行业配置")

        if brinson.get('total_selection_effect', 0) > 0.5:
            recommendations.append("✓ 选股效应为正，选股能力良好")
        elif brinson.get('total_selection_effect', 0) < -0.5:
            recommendations.append("✗ 选股效应为负，需提升选股能力")

        # 基于因子归因
        if 'alpha' in factor:
            if factor['alpha'] > 2:
                recommendations.append("✓ Alpha显著为正，投资能力良好")
            elif factor['alpha'] < -2:
                recommendations.append("✗ Alpha显著为负，需改进策略")

        if 'beta' in factor:
            if factor['beta'] > 1.2:
                recommendations.append("⚠ Beta偏高，市场敏感度高，可考虑降低风险敞口")
            elif factor['beta'] < 0.8:
                recommendations.append("⚠ Beta偏低，与市场相关性低，可适当提高")

        # 基于风险归因
        if 'risk_concentration' in risk:
            if risk['risk_concentration'] > 0.5:
                recommendations.append("⚠ 风险集中度高，前10持仓占总风险70%以上，建议分散")

        # 基于权重
        if weights:
            max_weight = max(weights.values()) if weights else 0
            if max_weight > 0.3:
                recommendations.append(f"⚠ 最大持仓权重{max_weight:.1%}过高，建议不超过30%")

        return recommendations


def demo():
    """演示函数"""
    print("=" * 60)
    print("Performance Attribution Demo (JoinQuant Style)")
    print("=" * 60)

    import random
    random.seed(42)

    # 模拟数据
    codes = ['600519', '000858', '601318', '000333', '600036']
    sectors = {
        '600519': '白酒', '000858': '白酒',
        '601318': '金融', '000333': '家电', '600036': '银行'
    }

    # 模拟持仓权重
    port_weights = {c: random.uniform(0.1, 0.25) for c in codes}
    total = sum(port_weights.values())
    port_weights = {c: w/total for c, w in port_weights.items()}

    bench_weights = {c: 1/len(codes) for c in codes}

    # 模拟收益率
    port_rets = {c: random.uniform(-0.1, 0.3) for c in codes}
    bench_rets = {c: random.uniform(-0.05, 0.2) for c in codes}

    analyzer = PerformanceAttribution()

    # Brinson归因
    print("\n[Brinson Attribution]")
    brinson = analyzer.calculate_brinson_attribution(
        port_weights, port_rets, bench_weights, bench_rets, sectors
    )
    print(f"  配置效应: {brinson['total_allocation_effect']:.2f}%")
    print(f"  选股效应: {brinson['total_selection_effect']:.2f}%")
    print(f"  交互效应: {brinson['total_interaction_effect']:.2f}%")

    # 因子归因
    print("\n[Factor Attribution]")
    dates = pd.date_range('2024-01-01', periods=100)
    port_returns = pd.Series(random.gauss(0.001, 0.02) for _ in range(100))
    bench_returns = pd.Series(random.gauss(0.0008, 0.015) for _ in range(100))
    factor = analyzer.calculate_factor_attribution(port_returns, bench_returns)
    print(f"  Alpha: {factor.get('alpha', 0):.2f}%")
    print(f"  Beta: {factor.get('beta', 0):.3f}")

    # 风险归因
    print("\n[Risk Attribution]")
    stock_rets = {c: pd.Series(random.gauss(0.001, 0.02) for _ in range(100)) for c in codes}
    risk = analyzer.calculate_risk_attribution(port_weights, stock_rets)
    print(f"  组合波动率: {risk.get('portfolio_volatility', 0):.2f}%")
    if 'component_risks' in risk:
        print("  前3风险来源:")
        for code, risk_val in list(risk['component_risks'].items())[:3]:
            print(f"    {code}: {risk_val:.2f}%")


if __name__ == '__main__':
    demo()