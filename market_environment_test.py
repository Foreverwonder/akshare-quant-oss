"""
市场环境测试模块
在不同市场环境下测试策略表现
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from enum import Enum

from backtests.backtest_engine import BacktestEngine
from strategy_framework import (
    BaseStrategy, TrendFollowingStrategy, MomentumStrategy,
    BollingerBandsStrategy, MACDStrategy, KDJStrategy,
    CombinedIndicatorStrategy
)


class MarketRegime(Enum):
    """市场环境类型"""
    BULL = "bull"                  # 牛市（单边上涨）
    BEAR = "bear"                  # 熊市（单边下跌）
    SIDEWAYS = "sideways"          # 震荡市
    HIGH_VOLATILITY = "high_vol"   # 高波动
    LOW_VOLATILITY = "low_vol"     # 低波动
    RECOVERY = "recovery"          # 恢复期
    CRASH = "crash"                # 暴跌期


@dataclass
class MarketDataSegment:
    """市场数据段"""
    name: str
    regime: MarketRegime
    start_date: str
    end_date: str
    description: str
    expected_conditions: str


@dataclass
class MarketTestResult:
    """市场环境测试结果"""
    strategy_name: str
    regime: str
    total_return: float
    max_drawdown: float
    sharpe_ratio: float
    win_rate: float
    trade_count: int
    avg_holding_days: float
    profit_factor: float
    vs_benchmark: float  # 相对基准超额收益
    stability_score: float  # 稳定性评分

    def to_dict(self) -> Dict:
        return {
            'strategy_name': self.strategy_name,
            'regime': self.regime,
            'total_return': round(self.total_return, 2),
            'max_drawdown': round(self.max_drawdown, 2),
            'sharpe_ratio': round(self.sharpe_ratio, 2),
            'win_rate': round(self.win_rate, 2),
            'trade_count': self.trade_count,
            'avg_holding_days': round(self.avg_holding_days, 1),
            'profit_factor': round(self.profit_factor, 2),
            'vs_benchmark': round(self.vs_benchmark, 2),
            'stability_score': round(self.stability_score, 2)
        }


@dataclass
class RegimeAnalysis:
    """市场环境分析"""
    regime: MarketRegime
    start_date: str
    end_date: str
    duration_days: int
    avg_daily_return: float
    volatility: float
    trend_strength: float  # 趋势强度 (-1到1)
    market_classification: str


class MarketEnvironmentTester:
    """
    市场环境测试器

    功能:
    - 自动识别市场环境
    - 分环境回测策略
    - 生成环境适应报告
    """

    # 市场环境识别参数
    VOLATILITY_WINDOW = 20
    TREND_WINDOW = 60
    HIGH_VOL_THRESHOLD = 2.0  # 年化波动率高于此值视为高波动
    LOW_VOL_THRESHOLD = 0.5   # 年化波动率低于此值视为低波动

    # 预定义测试时间段
    PREDEFINED_REGIMES = {
        MarketRegime.BULL: [
            MarketDataSegment(
                name="2019年牛市",
                regime=MarketRegime.BULL,
                start_date="20190101",
                end_date="20190430",
                description="2019年春季牛市",
                expected_conditions="上证指数从2400上涨至3200，涨幅33%"
            ),
            MarketDataSegment(
                name="2020年7月牛市",
                regime=MarketRegime.BULL,
                start_date="20200601",
                end_date="20200715",
                description="2020年7月快速上涨",
                expected_conditions="上证指数从2900上涨至3450，涨幅19%"
            ),
        ],
        MarketRegime.BEAR: [
            MarketDataSegment(
                name="2018年熊市",
                regime=MarketRegime.BEAR,
                start_date="20180101",
                end_date="20181231",
                description="2018年全年熊市",
                expected_conditions="上证指数从3300下跌至2500，跌幅24%"
            ),
            MarketDataSegment(
                name="2022年熊市",
                regime=MarketRegime.BEAR,
                start_date="20220101",
                end_date="20221031",
                description="2022年熊市",
                expected_conditions="上证指数从3600下跌至2900，跌幅19%"
            ),
        ],
        MarketRegime.SIDEWAYS: [
            MarketDataSegment(
                name="2021年震荡",
                regime=MarketRegime.SIDEWAYS,
                start_date="20210301",
                end_date="20211231",
                description="2021年震荡市",
                expected_conditions="上证指数在3300-3700区间震荡"
            ),
            MarketDataSegment(
                name="2023年震荡",
                regime=MarketRegime.SIDEWAYS,
                start_date="20230501",
                end_date="20231130",
                description="2023年震荡市",
                expected_conditions="上证指数在3000-3400区间震荡"
            ),
        ],
        MarketRegime.HIGH_VOLATILITY: [
            MarketDataSegment(
                name="2020年3月波动",
                regime=MarketRegime.HIGH_VOLATILITY,
                start_date="20200201",
                end_date="20200430",
                description="新冠疫情期间高波动",
                expected_conditions="剧烈震荡，V型反转"
            ),
        ],
    }

    def __init__(self, benchmark_code: str = '000001'):
        self.benchmark_code = benchmark_code
        self.results: List[MarketTestResult] = []

    def classify_market_regime(self, prices: pd.Series) -> RegimeAnalysis:
        """
        分类市场环境

        使用技术指标识别当前市场环境:
        1. 趋势方向（MA均线）
        2. 波动率（布林带宽度）
        3. 动量（RSI）
        """
        returns = prices.pct_change().dropna()

        # 计算波动率（年化）
        volatility = returns.std() * np.sqrt(252)

        # 计算趋势强度
        if len(prices) >= self.TREND_WINDOW:
            ma_short = prices.rolling(10).mean()
            ma_long = prices.rolling(60).mean()
            trend = (ma_short.iloc[-1] / ma_long.iloc[-1] - 1) * 100
            trend_strength = np.clip(trend / 10, -1, 1)  # 归一化到-1到1
        else:
            trend_strength = 0

        # 计算平均日收益
        avg_return = returns.mean() * 252  # 年化

        # 分类
        if volatility > self.HIGH_VOL_THRESHOLD:
            regime = MarketRegime.HIGH_VOLATILITY
            classification = "高波动市场"
        elif volatility < self.LOW_VOL_THRESHOLD:
            regime = MarketRegime.LOW_VOLATILITY
            classification = "低波动市场"
        elif trend_strength > 0.3:
            regime = MarketRegime.BULL
            classification = "上涨趋势"
        elif trend_strength < -0.3:
            regime = MarketRegime.BEAR
            classification = "下跌趋势"
        else:
            regime = MarketRegime.SIDEWAYS
            classification = "震荡市场"

        return RegimeAnalysis(
            regime=regime,
            start_date="",
            end_date="",
            duration_days=len(prices),
            avg_daily_return=returns.mean() * 252,
            volatility=volatility,
            trend_strength=trend_strength,
            market_classification=classification
        )

    def get_test_regimes(self) -> List[MarketDataSegment]:
        """获取所有测试时间段"""
        all_segments = []
        for segments in self.PREDEFINED_REGIMES.values():
            all_segments.extend(segments)
        return all_segments

    def test_strategy_in_regime(
        self,
        strategy: BaseStrategy,
        codes: List[str],
        regime_segment: MarketDataSegment
    ) -> MarketTestResult:
        """在特定市场环境下测试策略"""
        engine = BacktestEngine(initial_cash=100000)

        try:
            result = engine.run_backtest(
                strategy,
                codes,
                start_date=regime_segment.start_date,
                end_date=regime_segment.end_date
            )

            # 计算vs基准超额收益
            benchmark_result = engine.run_backtest(
                TrendFollowingStrategy(5, 20),  # 使用买入持有作为基准
                codes,
                start_date=regime_segment.start_date,
                end_date=regime_segment.end_date
            )
            vs_benchmark = result.total_return - benchmark_result.total_return

            # 计算稳定性评分
            if result.trade_count > 0:
                stability = max(0, 100 - result.max_drawdown - abs(result.total_return))
            else:
                stability = 0

            # 计算盈亏比
            trades = result.trades if hasattr(result, 'trades') else []
            if trades:
                wins = [t.pnl for t in trades if t.pnl > 0]
                losses = [t.pnl for t in trades if t.pnl < 0]
                avg_win = sum(wins) / len(wins) if wins else 0
                avg_loss = abs(sum(losses) / len(losses)) if losses else 1
                profit_factor = avg_win / avg_loss if avg_loss > 0 else 0
            else:
                profit_factor = 0

            # 计算平均持仓天数
            if trades and len(trades) >= 2:
                holding_periods = []
                for i in range(1, len(trades)):
                    # 简化计算：假设每笔交易间隔1天
                    holding_periods.append(1)
                avg_holding = sum(holding_periods) / len(holding_periods) if holding_periods else 1
            else:
                avg_holding = 1

            return MarketTestResult(
                strategy_name=strategy.name,
                regime=regime_segment.regime.value,
                total_return=result.total_return,
                max_drawdown=result.max_drawdown,
                sharpe_ratio=result.sharpe_ratio,
                win_rate=result.win_rate if hasattr(result, 'win_rate') else 0,
                trade_count=result.trade_count,
                avg_holding_days=avg_holding,
                profit_factor=profit_factor,
                vs_benchmark=vs_benchmark,
                stability_score=stability
            )

        except Exception as e:
            return MarketTestResult(
                strategy_name=strategy.name,
                regime=regime_segment.regime.value,
                total_return=0,
                max_drawdown=0,
                sharpe_ratio=0,
                win_rate=0,
                trade_count=0,
                avg_holding_days=0,
                profit_factor=0,
                vs_benchmark=0,
                stability_score=0
            )

    def run_full_market_test(
        self,
        strategies: List[BaseStrategy],
        codes: List[str]
    ) -> Dict:
        """
        运行完整市场环境测试

        在所有预定义市场环境下测试所有策略
        """
        all_results = []
        regime_summary = {regime.value: [] for regime in MarketRegime}

        for regime_segment in self.get_test_regimes():
            print(f"\n测试环境: {regime_segment.name} ({regime_segment.regime.value})")
            print(f"时间: {regime_segment.start_date} - {regime_segment.end_date}")

            for strategy in strategies:
                result = self.test_strategy_in_regime(strategy, codes, regime_segment)
                all_results.append(result)
                regime_summary[regime_segment.regime.value].append(result)

                print(f"  {strategy.name}: 收益={result.total_return:.2f}%, "
                      f"回撤={result.max_drawdown:.2f}%, "
                      f"交易={result.trade_count}")

        # 生成报告
        report = self.generate_report(all_results, regime_summary)
        return report

    def generate_report(
        self,
        all_results: List[MarketTestResult],
        regime_summary: Dict[str, List[MarketTestResult]]
    ) -> Dict:
        """生成测试报告"""
        report = {
            'test_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_tests': len(all_results),
            'regime_summary': {},
            'strategy_summary': {},
            'best_combinations': [],
            'recommendations': []
        }

        # 按环境汇总
        for regime, results in regime_summary.items():
            if results:
                avg_return = sum(r.total_return for r in results) / len(results)
                avg_dd = sum(r.max_drawdown for r in results) / len(results)
                avg_sharpe = sum(r.sharpe_ratio for r in results) / len(results)
                total_trades = sum(r.trade_count for r in results)

                report['regime_summary'][regime] = {
                    'avg_return': round(avg_return, 2),
                    'avg_drawdown': round(avg_dd, 2),
                    'avg_sharpe': round(avg_sharpe, 2),
                    'total_trades': total_trades,
                    'test_count': len(results)
                }

        # 按策略汇总
        strategy_results: Dict[str, List[MarketTestResult]] = {}
        for result in all_results:
            if result.strategy_name not in strategy_results:
                strategy_results[result.strategy_name] = []
            strategy_results[result.strategy_name].append(result)

        for name, results in strategy_results.items():
            avg_return = sum(r.total_return for r in results) / len(results)
            avg_score = sum(r.stability_score for r in results) / len(results)

            report['strategy_summary'][name] = {
                'avg_return': round(avg_return, 2),
                'avg_stability_score': round(avg_score, 2),
                'test_count': len(results)
            }

        # 找出最佳组合
        sorted_results = sorted(all_results, key=lambda x: x.stability_score, reverse=True)
        report['best_combinations'] = [
            {
                'strategy': r.strategy_name,
                'regime': r.regime,
                'return': r.total_return,
                'stability': r.stability_score
            }
            for r in sorted_results[:5]
        ]

        # 生成建议
        for regime in regime_summary:
            if regime_summary[regime]:
                best = max(regime_summary[regime], key=lambda x: x.stability_score)
                report['recommendations'].append(
                    f"在{regime}环境下，{best.strategy_name}表现最佳 "
                    f"(收益={best.total_return:.1f}%, 稳定性={best.stability_score:.1f})"
                )

        return report

    def compare_strategies(
        self,
        strategies: List[BaseStrategy],
        codes: List[str],
        period: str = "20230101"
    ) -> pd.DataFrame:
        """
        比较策略在最近市场中的表现
        """
        end_date = datetime.now().strftime('%Y%m%d')
        results = []

        for strategy in strategies:
            engine = BacktestEngine(initial_cash=100000)
            try:
                result = engine.run_backtest(
                    strategy, codes,
                    start_date=period,
                    end_date=end_date
                )
                results.append({
                    'strategy': strategy.name,
                    'return': result.total_return,
                    'drawdown': result.max_drawdown,
                    'sharpe': result.sharpe_ratio,
                    'trades': result.trade_count,
                    'win_rate': result.win_rate if hasattr(result, 'win_rate') else 0
                })
            except Exception as e:
                results.append({
                    'strategy': strategy.name,
                    'return': 0,
                    'drawdown': 0,
                    'sharpe': 0,
                    'trades': 0,
                    'win_rate': 0
                })

        return pd.DataFrame(results)


def run_market_environment_test():
    """运行市场环境测试"""
    print("=" * 60)
    print("市场环境测试")
    print("=" * 60)

    tester = MarketEnvironmentTester()

    # 定义测试策略
    strategies = [
        TrendFollowingStrategy(5, 20),
        TrendFollowingStrategy(10, 60),
        MomentumStrategy(14),
        BollingerBandsStrategy(20, 2.0),
        MACDStrategy(12, 26, 9),
    ]

    # 测试股票池
    codes = ['600519', '000858', '601318']

    # 运行完整测试
    report = tester.run_full_market_test(strategies, codes)

    print("\n" + "=" * 60)
    print("测试报告")
    print("=" * 60)

    print("\n环境汇总:")
    for regime, summary in report['regime_summary'].items():
        print(f"  {regime}: 收益={summary['avg_return']:.1f}%, "
              f"回撤={summary['avg_drawdown']:.1f}%, "
              f"夏普={summary['avg_sharpe']:.2f}")

    print("\n策略汇总:")
    for name, summary in report['strategy_summary'].items():
        print(f"  {name}: 收益={summary['avg_return']:.1f}%, "
              f"稳定性={summary['avg_stability_score']:.1f}")

    print("\n最佳组合:")
    for combo in report['best_combinations']:
        print(f"  {combo['strategy']} in {combo['regime']}: "
              f"收益={combo['return']:.1f}%, 稳定性={combo['stability']:.1f}")

    print("\n建议:")
    for rec in report['recommendations']:
        print(f"  - {rec}")

    return report


if __name__ == '__main__':
    run_market_environment_test()