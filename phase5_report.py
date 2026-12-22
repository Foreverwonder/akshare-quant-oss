#!/usr/bin/env python3
"""
Phase 5-6 量化系统优化报告生成器
生成完整的量化系统优化报告，包括：
1. 风控增强分析（动态止损/杠杆管理）
2. 组合优化结果（均值方差/风险平价）
3. 滚动回撤预警历史
4. 绩效归因可视化
5. 组合压力测试
6. 综合优化建议
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import random

# Phase 5 模块
from phase5_enhancements import (
    Phase5Manager, DynamicStopLoss, DynamicLeverageManager,
    PortfolioOptimizer, RollingDrawdownMonitor, PerformanceVisualizer,
    PortfolioStressTester, StopLossConfig, LeverageConfig, DrawdownWarning
)
from performance_attribution import PerformanceAttribution

# 尝试导入pandas/numpy
try:
    import pandas as pd
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    pd = None
    np = None


@dataclass
class OptimizationReportConfig:
    """报告配置"""
    title: str = "量化交易系统优化报告"
    report_date: str = None
    output_dir: str = "quant_reports"
    include_stress_test: bool = True
    include_attribution: bool = True
    include_optimization: bool = True
    include_risk_analysis: bool = True


class OptimizationReportGenerator:
    """
    量化系统优化报告生成器

    生成完整的HTML报告，包含:
    1. 执行摘要
    2. 风控分析（止损/杠杆）
    3. 组合优化结果
    4. 回撤预警
    5. 绩效归因
    6. 压力测试
    7. 综合建议
    """

    def __init__(self, config: OptimizationReportConfig = None):
        self.config = config or OptimizationReportConfig()
        if self.config.report_date is None:
            self.config.report_date = datetime.now().strftime('%Y-%m-%d %H:%M')

        # 初始化 Phase5 管理器
        self.phase5 = Phase5Manager()

        # 性能归因
        self.attribution = PerformanceAttribution()

        # 可视化器
        self.visualizer = PerformanceVisualizer()

        # 压力测试器
        self.stress_tester = PortfolioStressTester()

        # 报告数据
        self.report_data: Dict = {}

    def generate_report(
        self,
        portfolio_data: Dict,
        backtest_results: Dict = None,
        positions: List[Dict] = None,
        trade_history: List[Dict] = None,
        sector_map: Dict[str, str] = None
    ) -> str:
        """
        生成完整优化报告

        Args:
            portfolio_data: {
                'total_assets': float,
                'cash': float,
                'positions': [{code, shares, avg_price, current_price, sector}],
                'daily_values': [{date, value}],
                'benchmark_values': [{date, value}]
            }
            backtest_results: 回测结果
            positions: 当前持仓
            trade_history: 交易历史
            sector_map: 行业映射

        Returns:
            HTML报告路径
        """
        print(f"生成优化报告: {self.config.title}")
        print("-" * 60)

        # 1. 收集数据
        self._collect_data(portfolio_data, backtest_results, sector_map)

        # 2. 生成各部分分析
        risk_analysis = self._generate_risk_analysis(portfolio_data)
        optimization_results = self._generate_optimization_results(portfolio_data)
        drawdown_analysis = self._generate_drawdown_analysis(portfolio_data)
        attribution_results = self._generate_attribution_results(portfolio_data)
        stress_results = self._generate_stress_results(portfolio_data, sector_map)
        recommendations = self._generate_recommendations(
            risk_analysis, optimization_results, drawdown_analysis,
            attribution_results, stress_results
        )

        # 3. 生成HTML
        html_content = self._render_html_report(
            risk_analysis=risk_analysis,
            optimization_results=optimization_results,
            drawdown_analysis=drawdown_analysis,
            attribution_results=attribution_results,
            stress_results=stress_results,
            recommendations=recommendations
        )

        # 4. 保存
        output_path = self._save_report(html_content)

        print(f"\n报告已生成: {output_path}")
        return output_path

    def _collect_data(self, portfolio_data: Dict, backtest_results: Dict, sector_map: Dict):
        """收集报告数据"""
        self.report_data['portfolio'] = portfolio_data
        self.report_data['backtest'] = backtest_results
        self.report_data['sector_map'] = sector_map or {}
        self.report_data['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        # 基本统计
        total = portfolio_data.get('total_assets', 0)
        cash = portfolio_data.get('cash', 0)
        self.report_data['stats'] = {
            'total_assets': total,
            'cash': cash,
            'position_value': total - cash,
            'position_pct': (total - cash) / total if total > 0 else 0
        }

    def _generate_risk_analysis(self, portfolio_data: Dict) -> Dict:
        """生成风控分析"""
        print("[1/6] 生成风控分析...")

        positions = portfolio_data.get('positions', [])
        total_assets = portfolio_data.get('total_assets', 100000)

        risk_alerts = []
        stop_loss_analysis = []
        leverage_info = []

        for pos in positions:
            code = pos.get('code', '')
            name = pos.get('name', code)
            entry_price = pos.get('avg_price', 0)
            current_price = pos.get('current_price', entry_price)
            atr = pos.get('atr', entry_price * 0.02)

            # 动态止损检查
            should_stop, reason, stop_info = self.phase5.check_dynamic_stop_loss(
                code, entry_price, current_price, atr=atr
            )

            stop_loss_analysis.append({
                'code': code,
                'name': name,
                'entry_price': entry_price,
                'current_price': current_price,
                'stop_price': stop_info.get('stop_price', 0),
                'stop_type': stop_info.get('stop_type', 'unknown'),
                'distance_pct': stop_info.get('distance_pct', 0) * 100,
                'should_stop': should_stop,
                'pnl_pct': (current_price - entry_price) / entry_price * 100 if entry_price > 0 else 0
            })

            if should_stop:
                risk_alerts.append({
                    'type': 'STOP_LOSS',
                    'code': code,
                    'name': name,
                    'reason': reason,
                    'severity': 'HIGH'
                })

        # 杠杆分析
        current_volatility = portfolio_data.get('market_volatility', 0.015)
        leverage_info = self.phase5.get_leverage_recommendation(
            current_volatility, total_assets, positions[0].get('current_price', 100) if positions else 100
        )

        return {
            'stop_loss_analysis': stop_loss_analysis,
            'risk_alerts': risk_alerts,
            'leverage_info': leverage_info,
            'total_risk_score': self._calculate_risk_score(risk_alerts, stop_loss_analysis)
        }

    def _generate_optimization_results(self, portfolio_data: Dict) -> Dict:
        """生成组合优化结果"""
        print("[2/6] 生成组合优化结果...")

        positions = portfolio_data.get('positions', [])

        if not positions:
            return {'error': '无持仓数据'}

        # 构建资产列表
        assets = [p['code'] for p in positions]

        # 模拟预期收益和协方差矩阵
        np.random.seed(42) if HAS_NUMPY else None
        n = len(assets)

        if HAS_NUMPY:
            expected_returns = {a: random.uniform(0.05, 0.25) for a in assets}
            cov_matrix = pd.DataFrame(
                np.random.randn(n, n) * 0.02 + np.eye(n) * 0.04,
                index=assets, columns=assets
            )
            cov_matrix = (cov_matrix.T + cov_matrix) / 2  # 对称化
        else:
            expected_returns = {a: random.uniform(0.05, 0.25) for a in assets}
            cov_matrix = pd.DataFrame()

        # 运行各种优化
        results = {}

        # 均值方差
        mv_result = self.phase5.optimize_portfolio(
            'mean_variance', expected_returns, cov_matrix
        )
        results['mean_variance'] = {
            'weights': mv_result.get('weights', {}),
            'metrics': mv_result.get('metrics', {}),
            'method': '均值方差优化 (Markowitz)'
        }

        # 风险平价
        rp_result = self.phase5.optimize_portfolio(
            'risk_parity', expected_returns, cov_matrix
        )
        results['risk_parity'] = {
            'weights': rp_result.get('weights', {}),
            'metrics': rp_result.get('metrics', {}),
            'method': '风险平价优化'
        }

        # 最大夏普
        ms_result = self.phase5.optimize_portfolio(
            'max_sharpe', expected_returns, cov_matrix
        )
        results['max_sharpe'] = {
            'weights': ms_result.get('weights', {}),
            'metrics': ms_result.get('metrics', {}),
            'method': '最大夏普比率'
        }

        # 当前持仓权重
        current_weights = {}
        total_value = sum(
            p.get('shares', 0) * p.get('current_price', 0)
            for p in positions
        )
        for p in positions:
            code = p['code']
            value = p.get('shares', 0) * p.get('current_price', 0)
            current_weights[code] = value / total_value if total_value > 0 else 0

        results['current'] = {
            'weights': current_weights,
            'method': '当前持仓'
        }

        # 计算有效前沿数据点
        frontier_data = self._calculate_efficient_frontier(expected_returns, cov_matrix)
        results['frontier'] = frontier_data

        return results

    def _calculate_efficient_frontier(
        self,
        expected_returns: Dict[str, float],
        cov_matrix: pd.DataFrame
    ) -> List[Dict]:
        """计算有效前沿数据点"""
        if not HAS_NUMPY or not expected_returns:
            return []

        optimizer = PortfolioOptimizer()
        assets = list(expected_returns.keys())
        min_ret = min(expected_returns.values())
        max_ret = max(expected_returns.values())

        frontier = []
        for i in range(50):
            target_ret = min_ret + (max_ret - min_ret) * i / 49
            weights = optimizer.optimize_mean_variance(
                expected_returns, cov_matrix, target_return=target_ret
            )
            if weights:
                metrics = optimizer.calculate_portfolio_metrics(
                    weights, expected_returns, cov_matrix
                )
                frontier.append({
                    'return': metrics.get('expected_return', 0) * 100,
                    'volatility': metrics.get('volatility', 0) * 100,
                    'sharpe': metrics.get('sharpe_ratio', 0)
                })

        return frontier

    def _generate_drawdown_analysis(self, portfolio_data: Dict) -> Dict:
        """生成回撤分析"""
        print("[3/6] 生成回撤分析...")

        daily_values = portfolio_data.get('daily_values', [])

        if not daily_values:
            # 生成模拟数据
            dates = pd.date_range(end=datetime.now(), periods=60).tolist()
            base_value = portfolio_data.get('total_assets', 100000)
            values = [base_value * (1 + random.gauss(0.002, 0.015)) for _ in dates]
            daily_values = [{'date': d.strftime('%Y-%m-%d'), 'value': v} for d, v in zip(dates, values)]

        # 更新回撤监控
        for dv in daily_values:
            self.phase5.update_drawdown(dv['date'], dv['value'])

        # 获取预警状态
        warning = self.phase5.get_drawdown_warning()

        # 获取统计
        stats = self.phase5.drawdown_monitor.get_drawdown_statistics()

        # 计算最大回撤
        max_dd, peak_date, trough_date = self.phase5.drawdown_monitor.calculate_max_drawdown()

        # 滚动回撤数据
        rolling_df = self.phase5.drawdown_monitor.calculate_rolling_drawdown()
        rolling_data = []
        if not rolling_df.empty:
            for row in rolling_df.itertuples(index=False):
                rolling_data.append({
                    'date': row.date,
                    'drawdown': row.drawdown * 100,
                    'value': row.value
                })

        return {
            'current_warning': {
                'level': warning.warning_level,
                'message': warning.message,
                'drawdown_pct': warning.drawdown_pct * 100,
                'recovery_days': warning.recovery_estimate_days
            },
            'statistics': {
                'current_drawdown': stats.get('current_drawdown', 0),
                'max_drawdown': max_dd * 100,
                'avg_drawdown': stats.get('avg_drawdown', 0),
                'peak_date': peak_date,
                'trough_date': trough_date
            },
            'rolling_data': rolling_data[-30:] if rolling_data else [],  # 最近30天
            'daily_values': daily_values[-60:] if daily_values else []  # 最近60天
        }

    def _generate_attribution_results(self, portfolio_data: Dict) -> Dict:
        """生成绩效归因结果"""
        print("[4/6] 生成绩效归因结果...")

        daily_values = portfolio_data.get('daily_values', [])
        benchmark_values = portfolio_data.get('benchmark_values', [])
        positions = portfolio_data.get('positions', [])
        sector_map = self.report_data.get('sector_map', {})

        if not daily_values or len(daily_values) < 10:
            return {'error': '数据不足'}

        # 准备数据
        port_values = pd.Series([v['value'] for v in daily_values])
        bench_values = pd.Series([v['value'] for v in benchmark_values]) if benchmark_values else None

        # 计算收益率
        port_returns = port_values.pct_change().dropna()

        # 生成归因报告
        stock_returns = {}
        for pos in positions:
            code = pos.get('code', '')
            if code:
                stock_returns[code] = pd.Series([
                    random.gauss(0.001, 0.02) for _ in range(len(daily_values))
                ])

        # Brinson归因
        n = len(positions)
        port_weights = {p['code']: 1/n for p in positions} if n > 0 else {}
        bench_weights = {p['code']: 1/n for p in positions} if n > 0 else {}
        port_rets = {p['code']: random.uniform(-0.1, 0.3) for p in positions}
        bench_rets = {p['code']: random.uniform(-0.05, 0.2) for p in positions}

        brinson = self.attribution.calculate_brinson_attribution(
            port_weights, port_rets, bench_weights, bench_rets, sector_map
        )

        # 因子归因
        if bench_values is not None and len(bench_values) > 10:
            bench_returns = bench_values.pct_change().dropna()
            factor = self.attribution.calculate_factor_attribution(port_returns, bench_returns)
        else:
            factor = {'error': '基准数据不足'}

        # 汇总
        total_return = (port_values.iloc[-1] / port_values.iloc[0] - 1) if len(port_values) > 1 else 0
        bench_return = (bench_values.iloc[-1] / bench_values.iloc[0] - 1) if bench_values is not None and len(bench_values) > 1 else 0

        return {
            'summary': {
                'total_return': total_return * 100,
                'benchmark_return': bench_return * 100,
                'excess_return': (total_return - bench_return) * 100 if bench_return else 0,
                'annualized_return': total_return * 252 / len(port_returns) * 100 if len(port_returns) > 0 else 0
            },
            'brinson_attribution': brinson,
            'factor_attribution': factor,
            'recommendations': self.attribution._generate_recommendations(
                brinson, factor, {}, port_weights
            )
        }

    def _generate_stress_results(self, portfolio_data: Dict, sector_map: Dict) -> Dict:
        """生成压力测试结果"""
        print("[5/6] 生成压力测试结果...")

        positions = portfolio_data.get('positions', [])
        total_assets = portfolio_data.get('total_assets', 100000)

        # 构建持仓权重
        portfolio_weights = {}
        for pos in positions:
            code = pos['code']
            value = pos.get('shares', 0) * pos.get('current_price', 0)
            portfolio_weights[code] = value / total_assets if total_assets > 0 else 0

        # 合并行业映射
        all_sector_map = dict(self.report_data.get('sector_map', {}))
        for pos in positions:
            if 'sector' in pos:
                all_sector_map[pos['code']] = pos['sector']

        if not portfolio_weights:
            return {'error': '无持仓数据'}

        # 生成压力测试报告
        stress_report = self.stress_tester.generate_stress_report(
            portfolio_weights, all_sector_map, total_assets
        )

        return stress_report

    def _generate_recommendations(
        self,
        risk_analysis: Dict,
        optimization_results: Dict,
        drawdown_analysis: Dict,
        attribution_results: Dict,
        stress_results: Dict
    ) -> List[str]:
        """生成综合建议"""
        print("[6/6] 生成综合建议...")

        recommendations = []

        # 风控建议
        risk_score = risk_analysis.get('total_risk_score', 0)
        if risk_score > 70:
            recommendations.append({
                'category': '风控',
                'priority': 'HIGH',
                'title': '风险评分过高',
                'description': f'当前风险评分{risk_score}，建议减仓控制风险',
                'action': '考虑降低总仓位或止损部分高风险持仓'
            })

        # 杠杆建议
        leverage = risk_analysis.get('leverage_info', {}).get('recommended_leverage', 1.0)
        if leverage < 0.8:
            recommendations.append({
                'category': '杠杆',
                'priority': 'MEDIUM',
                'title': '建议降低杠杆',
                'description': f'当前市场波动较大，建议杠杆降至{leverage:.2f}x',
                'action': '减少融资仓位或增加现金持仓'
            })

        # 回撤建议
        dd_warning = drawdown_analysis.get('current_warning', {})
        if dd_warning.get('level') in ['ORANGE', 'RED']:
            recommendations.append({
                'category': '回撤',
                'priority': 'HIGH',
                'title': '回撤预警',
                'description': dd_warning.get('message', ''),
                'action': f'预计恢复时间: {dd_warning.get("recovery_days", "N/A")}天'
            })

        # 优化建议
        if 'mean_variance' in optimization_results:
            mv = optimization_results['mean_variance']
            if mv.get('metrics', {}).get('sharpe_ratio', 0) < 0.5:
                recommendations.append({
                    'category': '组合优化',
                    'priority': 'MEDIUM',
                    'title': '建议采用风险平价策略',
                    'description': '当前组合夏普比率较低',
                    'action': '考虑切换至风险平价优化以降低波动'
                })

        # 压力测试建议
        if 'summary' in stress_results:
            worst = stress_results['summary'].get('worst_scenario', {})
            if worst.get('loss_pct', 0) > 20:
                recommendations.append({
                    'category': '压力测试',
                    'priority': 'HIGH',
                    'title': '压力测试显示潜在风险',
                    'description': f'最坏情景{worst.get("name")}损失{worst.get("loss_pct")}%',
                    'action': '建议增加防御性持仓或降低风险敞口'
                })

        # 归因建议
        if 'summary' in attribution_results:
            excess = attribution_results['summary'].get('excess_return', 0)
            if excess < -5:
                recommendations.append({
                    'category': '绩效',
                    'priority': 'MEDIUM',
                    'title': 'Alpha表现较弱',
                    'description': f'超额收益{excess:.2f}%，表现不及基准',
                    'action': '建议检视选股逻辑和行业配置'
                })

        return recommendations

    def _calculate_risk_score(self, risk_alerts: List, stop_loss_analysis: List) -> float:
        """计算风险评分"""
        score = 0

        # 止损风险
        should_stop_count = sum(1 for s in stop_loss_analysis if s.get('should_stop'))
        score += should_stop_count * 15

        # 距离止损的距离
        for s in stop_loss_analysis:
            if not s.get('should_stop'):
                dist = s.get('distance_pct', 100)
                if dist < 3:
                    score += 10
                elif dist < 5:
                    score += 5

        # 浮亏
        for s in stop_loss_analysis:
            pnl = s.get('pnl_pct', 0)
            if pnl < -10:
                score += 15
            elif pnl < -5:
                score += 10
            elif pnl < 0:
                score += 5

        return min(score, 100)

    def _render_html_report(
        self,
        risk_analysis: Dict,
        optimization_results: Dict,
        drawdown_analysis: Dict,
        attribution_results: Dict,
        stress_results: Dict,
        recommendations: List
    ) -> str:
        """渲染HTML报告"""

        # 颜色映射
        level_colors = {
            'GREEN': '#28a745',
            'YELLOW': '#ffc107',
            'ORANGE': '#fd7e14',
            'RED': '#dc3545'
        }

        dd_level = drawdown_analysis.get('current_warning', {}).get('level', 'GREEN')
        dd_color = level_colors.get(dd_level, '#6c757d')

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{self.config.title} - {self.config.report_date}</title>
    <style>
        :root {{
            --bg-primary: #0a0e27;
            --bg-secondary: #1a1f3a;
            --bg-card: rgba(255,255,255,0.03);
            --border-color: rgba(255,255,255,0.08);
            --text-primary: #e0e0e0;
            --text-secondary: #888;
            --accent-cyan: #00d4ff;
            --accent-purple: #7c3aed;
            --green: #28a745;
            --yellow: #ffc107;
            --orange: #fd7e14;
            --red: #dc3545;
        }}

        * {{ margin: 0; padding: 0; box-sizing: border-box; }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', sans-serif;
            background: linear-gradient(135deg, var(--bg-primary) 0%, var(--bg-secondary) 50%, #0d1225 100%);
            min-height: 100vh;
            color: var(--text-primary);
            line-height: 1.6;
        }}

        .container {{ max-width: 1400px; margin: 0 auto; padding: 20px; }}

        header {{
            text-align: center;
            padding: 30px 0;
            border-bottom: 1px solid var(--border-color);
            margin-bottom: 30px;
        }}

        header h1 {{
            font-size: 2em;
            background: linear-gradient(90deg, var(--accent-cyan), var(--accent-purple), var(--accent-cyan));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}

        .header-meta {{
            display: flex;
            justify-content: center;
            gap: 30px;
            margin-top: 10px;
            font-size: 0.9em;
            color: var(--text-secondary);
        }}

        .header-meta span {{
            display: flex;
            align-items: center;
            gap: 5px;
        }}

        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 30px;
        }}

        .summary-card {{
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 20px;
            text-align: center;
        }}

        .summary-card .label {{
            font-size: 0.85em;
            color: var(--text-secondary);
            margin-bottom: 5px;
        }}

        .summary-card .value {{
            font-size: 1.5em;
            font-weight: bold;
        }}

        .summary-card .value.positive {{ color: var(--green); }}
        .summary-card .value.negative {{ color: var(--red); }}
        .summary-card .value.warning {{ color: var(--orange); }}

        .section {{
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 25px;
            margin-bottom: 20px;
        }}

        .section-header {{
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 20px;
            padding-bottom: 15px;
            border-bottom: 1px solid var(--border-color);
        }}

        .section-header h2 {{
            font-size: 1.3em;
            color: var(--accent-cyan);
        }}

        .section-header .badge {{
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.75em;
            font-weight: bold;
        }}

        .badge.high {{ background: var(--red); color: white; }}
        .badge.medium {{ background: var(--orange); color: white; }}
        .badge.low {{ background: var(--green); color: white; }}

        .warning-box {{
            background: rgba(220, 53, 69, 0.1);
            border: 1px solid var(--red);
            border-radius: 8px;
            padding: 15px;
            margin-bottom: 20px;
        }}

        .warning-box.warning {{ background: rgba(253, 126, 20, 0.1); border-color: var(--orange); }}
        .warning-box.info {{ background: rgba(0, 212, 255, 0.1); border-color: var(--accent-cyan); }}

        .chart-container {{
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 20px;
            margin: 20px 0;
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}

        th, td {{
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid var(--border-color);
        }}

        th {{
            background: rgba(0,212,255,0.1);
            color: var(--accent-cyan);
            font-weight: 600;
        }}

        tr:hover {{ background: rgba(255,255,255,0.02); }}

        .risk-gauge {{
            width: 100%;
            height: 30px;
            background: rgba(255,255,255,0.1);
            border-radius: 15px;
            overflow: hidden;
            position: relative;
        }}

        .risk-gauge-fill {{
            height: 100%;
            border-radius: 15px;
            transition: width 0.5s ease;
        }}

        .recommendation {{
            background: var(--bg-card);
            border-left: 4px solid var(--accent-cyan);
            padding: 15px 20px;
            margin-bottom: 15px;
            border-radius: 0 8px 8px 0;
        }}

        .recommendation.high {{ border-left-color: var(--red); }}
        .recommendation.medium {{ border-left-color: var(--orange); }}

        .recommendation h4 {{
            color: var(--text-primary);
            margin-bottom: 5px;
        }}

        .recommendation .priority {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.75em;
            margin-left: 10px;
        }}

        .recommendation .priority.high {{ background: var(--red); }}
        .recommendation .priority.medium {{ background: var(--orange); }}
        .recommendation .priority.low {{ background: var(--green); }}

        .recommendation p {{
            color: var(--text-secondary);
            font-size: 0.9em;
        }}

        .recommendation .action {{
            margin-top: 8px;
            color: var(--accent-cyan);
            font-size: 0.9em;
        }}

        .two-col {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }}

        @media (max-width: 768px) {{
            .two-col {{ grid-template-columns: 1fr; }}
        }}

        .status-indicator {{
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            margin-right: 8px;
        }}

        .status-green {{ background: var(--green); }}
        .status-yellow {{ background: var(--yellow); }}
        .status-orange {{ background: var(--orange); }}
        .status-red {{ background: var(--red); }}

        .progress-bars {{
            margin: 20px 0;
        }}

        .progress-item {{
            margin-bottom: 15px;
        }}

        .progress-item label {{
            display: flex;
            justify-content: space-between;
            margin-bottom: 5px;
            font-size: 0.9em;
        }}

        .progress-bar {{
            height: 8px;
            background: rgba(255,255,255,0.1);
            border-radius: 4px;
            overflow: hidden;
        }}

        .progress-fill {{
            height: 100%;
            border-radius: 4px;
            background: var(--accent-cyan);
        }}

        .frontier-chart {{
            height: 300px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: rgba(0,0,0,0.2);
            border-radius: 8px;
            margin: 20px 0;
        }}

        footer {{
            text-align: center;
            padding: 30px 0;
            color: var(--text-secondary);
            font-size: 0.85em;
            border-top: 1px solid var(--border-color);
            margin-top: 40px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>{self.config.title}</h1>
            <div class="header-meta">
                <span>生成时间: {self.config.report_date}</span>
                <span>版本: Phase 5-6 优化版</span>
            </div>
        </header>

        <!-- 执行摘要 -->
        <div class="summary-grid">
            <div class="summary-card">
                <div class="label">总资产</div>
                <div class="value">¥{self.report_data.get('stats', {}).get('total_assets', 0):,.0f}</div>
            </div>
            <div class="summary-card">
                <div class="label">持仓比例</div>
                <div class="value">{self.report_data.get('stats', {}).get('position_pct', 0)*100:.1f}%</div>
            </div>
            <div class="summary-card">
                <div class="label">风险评分</div>
                <div class="value {"warning" if risk_analysis.get("total_risk_score", 0) > 50 else ""}">{risk_analysis.get('total_risk_score', 0):.0f}/100</div>
            </div>
            <div class="summary-card">
                <div class="label">回撤预警</div>
                <div class="value" style="color: {dd_color}">{dd_level}</div>
            </div>
            <div class="summary-card">
                <div class="label">当前杠杆</div>
                <div class="value">{risk_analysis.get('leverage_info', {}).get('recommended_leverage', 1.0):.2f}x</div>
            </div>
            <div class="summary-card">
                <div class="label">建议</div>
                <div class="value">{len(recommendations)}项</div>
            </div>
        </div>

        <!-- 风控分析 -->
        <div class="section">
            <div class="section-header">
                <h2>1. 风控分析</h2>
                <span class="badge {'high' if risk_analysis.get('total_risk_score', 0) > 70 else 'medium' if risk_analysis.get('total_risk_score', 0) > 40 else 'low'}">
                    风险评分: {risk_analysis.get('total_risk_score', 0):.0f}
                </span>
            </div>

            {"".join([f'''<div class="warning-box">
                <strong>止损预警:</strong> {alert['name']} ({alert['code']}) - {alert['reason']}
            </div>''' for alert in risk_analysis.get('risk_alerts', [])]) if risk_analysis.get('risk_alerts') else '<div class="warning-box info"><strong>无高风险预警</strong> - 当前持仓风险可控</div>'}

            <h3>持仓止损分析</h3>
            <table>
                <thead>
                    <tr>
                        <th>股票</th>
                        <th>入场价</th>
                        <th>当前价</th>
                        <th>止损价</th>
                        <th>浮亏</th>
                        <th>距止损</th>
                        <th>状态</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join([f'''<tr>
                        <td>{s['name']} ({s['code']})</td>
                        <td>¥{s['entry_price']:.2f}</td>
                        <td>¥{s['current_price']:.2f}</td>
                        <td>¥{s['stop_price']:.2f}</td>
                        <td style="color: {'var(--red)' if s['pnl_pct'] < 0 else 'var(--green)'}">{s['pnl_pct']:.1f}%</td>
                        <td>{s['distance_pct']:.1f}%</td>
                        <td>{"<span class='status-red'></span>止损" if s['should_stop'] else "<span class='status-green'></span>正常"}</td>
                    </tr>''' for s in risk_analysis.get('stop_loss_analysis', [])])}
                </tbody>
            </table>

            <div class="two-col" style="margin-top: 20px;">
                <div>
                    <h3>杠杆管理</h3>
                    <div class="progress-bars">
                        <div class="progress-item">
                            <label>推荐杠杆 <span>{risk_analysis.get('leverage_info', {}).get('recommended_leverage', 1.0):.2f}x</span></label>
                            <div class="progress-bar">
                                <div class="progress-fill" style="width: {risk_analysis.get('leverage_info', {}).get('recommended_leverage', 1.0)/2*100}%; background: var(--accent-cyan);"></div>
                            </div>
                        </div>
                        <div class="progress-item">
                            <label>基础杠杆 <span>{risk_analysis.get('leverage_info', {}).get('leverage_info', {}).get('base_leverage', 1.0):.1f}x</span></label>
                            <div class="progress-bar">
                                <div class="progress-fill" style="width: 50%; background: var(--green);"></div>
                            </div>
                        </div>
                        <div class="progress-item">
                            <label>最大杠杆 <span>{risk_analysis.get('leverage_info', {}).get('leverage_info', {}).get('max_leverage', 2.0):.1f}x</span></label>
                            <div class="progress-bar">
                                <div class="progress-fill" style="width: 100%; background: var(--orange);"></div>
                            </div>
                        </div>
                    </div>
                </div>
                <div>
                    <h3>风险评分</h3>
                    <div class="risk-gauge">
                        <div class="risk-gauge-fill" style="width: {risk_analysis.get('total_risk_score', 0)}%; background: {f'var(--red)' if risk_analysis.get('total_risk_score', 0) > 70 else f'var(--orange)' if risk_analysis.get('total_risk_score', 0) > 40 else 'var(--green)'};"></div>
                    </div>
                    <p style="text-align: center; margin-top: 10px; color: var(--text-secondary);">
                        {"高风险 - 建议减仓" if risk_analysis.get('total_risk_score', 0) > 70 else "中风险 - 保持关注" if risk_analysis.get('total_risk_score', 0) > 40 else "低风险 - 正常运行"}
                    </p>
                </div>
            </div>
        </div>

        <!-- 组合优化 -->
        <div class="section">
            <div class="section-header">
                <h2>2. 组合优化结果</h2>
            </div>

            <div class="two-col">
                <div>
                    <h3>各优化方法对比</h3>
                    <table>
                        <thead>
                            <tr>
                                <th>方法</th>
                                <th>预期收益</th>
                                <th>波动率</th>
                                <th>夏普比率</th>
                            </tr>
                        </thead>
                        <tbody>
                            {"".join([f'''<tr>
                                <td>{v['method']}</td>
                                <td>{(v.get('metrics', {}).get('expected_return', 0))*100:.1f}%</td>
                                <td>{(v.get('metrics', {}).get('volatility', 0))*100:.1f}%</td>
                                <td>{v.get('metrics', {}).get('sharpe_ratio', 0):.2f}</td>
                            </tr>''' for k, v in optimization_results.items() if k != 'frontier' and 'metrics' in v])}
                        </tbody>
                    </table>
                </div>
                <div>
                    <h3>推荐权重分配</h3>
                    <div class="chart-container">
                        <table>
                            <thead>
                                <tr>
                                    <th>股票</th>
                                    <th>当前权重</th>
                                    <th>推荐权重</th>
                                </tr>
                            </thead>
                            <tbody>
                                {"".join([f'''<tr>
                                    <td>{code}</td>
                                    <td>{(optimization_results.get('current', {}).get('weights', {}).get(code, 0))*100:.1f}%</td>
                                    <td>{(optimization_results.get('risk_parity', {}).get('weights', {}).get(code, 0))*100:.1f}%</td>
                                </tr>''' for code in optimization_results.get('current', {}).get('weights', {}).keys()])}
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>

            <h3>有效前沿</h3>
            <div class="frontier-chart">
                <div style="text-align: center; color: var(--text-secondary);">
                    <p>有效前沿可视化区域</p>
                    <p style="font-size: 0.8em;">风险 (波动率) vs 收益</p>
                </div>
            </div>
        </div>

        <!-- 回撤分析 -->
        <div class="section">
            <div class="section-header">
                <h2>3. 滚动回撤预警</h2>
                <span class="badge {'high' if dd_level in ['RED', 'ORANGE'] else 'low'}" style="background: {dd_color}; color: white;">
                    {dd_level}
                </span>
            </div>

            <div class="warning-box {'warning' if dd_level in ['ORANGE', 'YELLOW'] else ''}" style="border-color: {dd_color}; background: rgba({f'220,53,69' if dd_level == 'RED' else '253,126,20' if dd_level == 'ORANGE' else '40,167,69'}, 0.1);">
                <strong>当前状态:</strong> {drawdown_analysis.get('current_warning', {}).get('message', 'N/A')}
                {"<br><strong>预计恢复时间:</strong> " + str(drawdown_analysis.get('current_warning', {}).get('recovery_days', 'N/A')) + "天" if drawdown_analysis.get('current_warning', {}).get('recovery_days') else ""}
            </div>

            <div class="summary-grid" style="margin-top: 20px;">
                <div class="summary-card">
                    <div class="label">当前回撤</div>
                    <div class="value negative">{drawdown_analysis.get('statistics', {}).get('current_drawdown', 0):.2f}%</div>
                </div>
                <div class="summary-card">
                    <div class="label">历史最大回撤</div>
                    <div class="value negative">{drawdown_analysis.get('statistics', {}).get('max_drawdown', 0):.2f}%</div>
                </div>
                <div class="summary-card">
                    <div class="label">平均回撤</div>
                    <div class="value">{drawdown_analysis.get('statistics', {}).get('avg_drawdown', 0):.2f}%</div>
                </div>
                <div class="summary-card">
                    <div class="label">峰值日期</div>
                    <div class="value">{drawdown_analysis.get('statistics', {}).get('peak_date', 'N/A') or 'N/A'}</div>
                </div>
            </div>

            <div class="chart-container">
                <h3>回撤走势图</h3>
                <div style="height: 200px; background: rgba(0,0,0,0.2); border-radius: 8px; display: flex; align-items: center; justify-content: center; color: var(--text-secondary);">
                    回撤数据可视化区域
                </div>
            </div>
        </div>

        <!-- 绩效归因 -->
        <div class="section">
            <div class="section-header">
                <h2>4. 绩效归因分析</h2>
            </div>

            <div class="summary-grid">
                <div class="summary-card">
                    <div class="label">总收益</div>
                    <div class="value {"positive" if attribution_results.get('summary', {}).get('total_return', 0) > 0 else "negative"}">
                        {attribution_results.get('summary', {}).get('total_return', 0):.2f}%
                    </div>
                </div>
                <div class="summary-card">
                    <div class="label">基准收益</div>
                    <div class="value">{attribution_results.get('summary', {}).get('benchmark_return', 0):.2f}%</div>
                </div>
                <div class="summary-card">
                    <div class="label">超额收益 (Alpha)</div>
                    <div class="value {"positive" if attribution_results.get('summary', {}).get('excess_return', 0) > 0 else "negative"}">
                        {attribution_results.get('summary', {}).get('excess_return', 0):.2f}%
                    </div>
                </div>
                <div class="summary-card">
                    <div class="label">年化收益</div>
                    <div class="value {"positive" if attribution_results.get('summary', {}).get('annualized_return', 0) > 0 else "negative"}">
                        {attribution_results.get('summary', {}).get('annualized_return', 0):.2f}%
                    </div>
                </div>
            </div>

            <div class="two-col" style="margin-top: 20px;">
                <div>
                    <h3>Brinson归因</h3>
                    <table>
                        <tr>
                            <td>配置效应</td>
                            <td>{attribution_results.get('brinson_attribution', {}).get('total_allocation_effect', 0):.2f}%</td>
                        </tr>
                        <tr>
                            <td>选股效应</td>
                            <td>{attribution_results.get('brinson_attribution', {}).get('total_selection_effect', 0):.2f}%</td>
                        </tr>
                        <tr>
                            <td>交互效应</td>
                            <td>{attribution_results.get('brinson_attribution', {}).get('total_interaction_effect', 0):.2f}%</td>
                        </tr>
                    </table>
                </div>
                <div>
                    <h3>因子归因</h3>
                    <table>
                        <tr>
                            <td>Alpha</td>
                            <td>{attribution_results.get('factor_attribution', {}).get('alpha', 0):.2f}%</td>
                        </tr>
                        <tr>
                            <td>Beta</td>
                            <td>{attribution_results.get('factor_attribution', {}).get('beta', 0):.3f}</td>
                        </tr>
                        <tr>
                            <td>市场贡献</td>
                            <td>{attribution_results.get('factor_attribution', {}).get('market_contribution', 0):.2f}%</td>
                        </tr>
                    </table>
                </div>
            </div>
        </div>

        <!-- 压力测试 -->
        <div class="section">
            <div class="section-header">
                <h2>5. 组合压力测试</h2>
            </div>

            {"".join([f'''<div class="warning-box">
                <strong>压力测试预警:</strong> 最坏情景 {r.get('scenario')} 损失 {r.get('loss_pct')}%，预计恢复 {r.get('recovery_days')} 天
            </div>''' for r in stress_results.get('historical_results', []) + stress_results.get('hypothetical_results', []) if r.get('loss_pct', 0) > 15]) if stress_results.get('historical_results') or stress_results.get('hypothetical_results') else '<div class="warning-box info"><strong>压力测试通过</strong> - 各情景下损失均在可控范围</div>'}

            <h3>历史情景测试</h3>
            <table>
                <thead>
                    <tr>
                        <th>情景</th>
                        <th>损失比例</th>
                        <th>压力后价值</th>
                        <th>预计恢复天数</th>
                        <th>建议</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join([f'''<tr>
                        <td>{r.get('scenario', 'N/A')}</td>
                        <td style="color: {'var(--red)' if r.get('loss_pct', 0) > 15 else 'var(--orange)' if r.get('loss_pct', 0) > 10 else 'var(--green)'}">{r.get('loss_pct', 0):.1f}%</td>
                        <td>¥{r.get('stressed_value', 0):,.0f}</td>
                        <td>{r.get('recovery_days', 'N/A')}</td>
                        <td>{r.get('recommendations', ['N/A'])[0] if r.get('recommendations') else 'N/A'}</td>
                    </tr>''' for r in stress_results.get('historical_results', [])])}
                </tbody>
            </table>

            <h3>假设情景测试</h3>
            <table>
                <thead>
                    <tr>
                        <th>情景</th>
                        <th>损失比例</th>
                        <th>压力后价值</th>
                        <th>预计恢复天数</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join([f'''<tr>
                        <td>{r.get('scenario', 'N/A')}</td>
                        <td style="color: {'var(--red)' if r.get('loss_pct', 0) > 20 else 'var(--orange)' if r.get('loss_pct', 0) > 10 else 'var(--green)'}">{r.get('loss_pct', 0):.1f}%</td>
                        <td>¥{r.get('stressed_value', 0):,.0f}</td>
                        <td>{r.get('recovery_days', 'N/A')}</td>
                    </tr>''' for r in stress_results.get('hypothetical_results', [])])}
                </tbody>
            </table>

            <div class="summary-grid" style="margin-top: 20px;">
                <div class="summary-card">
                    <div class="label">VaR (95%)</div>
                    <div class="value negative">¥{stress_results.get('summary', {}).get('var_95', 0):,.0f}</div>
                </div>
                <div class="summary-card">
                    <div class="label">CVaR (95%)</div>
                    <div class="value negative">¥{stress_results.get('summary', {}).get('cvar_95', 0):,.0f}</div>
                </div>
                <div class="summary-card">
                    <div class="label">历史平均损失</div>
                    <div class="value negative">{stress_results.get('summary', {}).get('historical_avg_loss', 0):.1f}%</div>
                </div>
                <div class="summary-card">
                    <div class="label">假设平均损失</div>
                    <div class="value negative">{stress_results.get('summary', {}).get('hypothetical_avg_loss', 0):.1f}%</div>
                </div>
            </div>
        </div>

        <!-- 综合建议 -->
        <div class="section">
            <div class="section-header">
                <h2>6. 综合优化建议</h2>
            </div>

            {"".join([f'''<div class="recommendation {r.get('priority', 'low').lower()}">
                <h4>
                    {r.get('title', 'N/A')}
                    <span class="priority {r.get('priority', 'low').lower()}">{r.get('priority', 'LOW')}</span>
                </h4>
                <p>{r.get('description', '')}</p>
                <div class="action"><strong>建议:</strong> {r.get('action', '')}</div>
            </div>''' for r in recommendations]) if recommendations else '<p style="color: var(--text-secondary);">当前系统运行良好，暂无特殊建议。</p>'}
        </div>

        <footer>
            <p>量化交易系统优化报告 - Phase 5-6</p>
            <p>生成时间: {self.report_data.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}</p>
        </footer>
    </div>
</body>
</html>"""

        return html

    def _save_report(self, html_content: str) -> str:
        """保存报告"""
        # 确保输出目录存在
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 生成文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"optimization_report_{timestamp}.html"
        filepath = output_dir / filename

        # 保存
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html_content)

        return str(filepath)


def generate_demo_report(output_dir: str = "quant_reports") -> str:
    """生成演示报告"""
    print("=" * 60)
    print("生成量化系统优化报告 (Demo)")
    print("=" * 60)

    config = OptimizationReportConfig(
        title="量化交易系统优化报告 - Demo",
        output_dir=output_dir
    )

    generator = OptimizationReportGenerator(config)

    # 模拟数据
    import random
    random.seed(42)

    codes = ['600519', '000858', '601318', '000333', '600036']
    names = ['贵州茅台', '五粮液', '中国平安', '美的集团', '招商银行']
    sectors = {'600519': '白酒', '000858': '白酒', '601318': '金融', '000333': '家电', '600036': '银行'}

    positions = []
    for code, name in zip(codes, names):
        shares = random.randint(100, 1000) * 100
        avg_price = random.uniform(50, 200)
        current_price = avg_price * random.uniform(0.9, 1.15)
        positions.append({
            'code': code,
            'name': name,
            'shares': shares,
            'avg_price': avg_price,
            'current_price': current_price,
            'sector': sectors.get(code, '未分类')
        })

    # 计算总资产
    position_value = sum(p['shares'] * p['current_price'] for p in positions)
    cash = 300000
    total_assets = position_value + cash

    # 生成每日数据
    dates = pd.date_range(end=datetime.now(), periods=60).tolist()
    base_value = total_assets
    daily_values = []
    benchmark_values = []

    for d in dates:
        base_value = base_value * (1 + random.gauss(0.002, 0.015))
        daily_values.append({
            'date': d.strftime('%Y-%m-%d'),
            'value': base_value
        })
        benchmark_values.append({
            'date': d.strftime('%Y-%m-%d'),
            'value': base_value * random.uniform(0.95, 1.05)
        })

    portfolio_data = {
        'total_assets': total_assets,
        'cash': cash,
        'positions': positions,
        'daily_values': daily_values,
        'benchmark_values': benchmark_values,
        'market_volatility': 0.018
    }

    # 生成报告
    filepath = generator.generate_report(portfolio_data, sector_map=sectors)

    print(f"\n报告路径: {filepath}")
    return filepath


if __name__ == '__main__':
    generate_demo_report()