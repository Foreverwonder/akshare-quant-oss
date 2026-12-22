"""
基金定投模拟模块 - 米筐风格
支持多种定投策略：定期定额、定期定量、趋势定投、价值平均
"""

from typing import List, Dict, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import pandas as pd
import numpy as np

from core.utils.vectorization import safe_itertuples


class DCAFrequency(Enum):
    """定投频率"""
    DAILY = "daily"
    WEEKLY = "weekly"
    BIWEEKLY = "biweekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"


class DCAVariant(Enum):
    """定投策略变体"""
    FIXED_AMOUNT = "fixed_amount"           # 定期定额
    FIXED_QUANTITY = "fixed_quantity"       # 定期定量
    TREND_FOLLOWING = "trend_following"     # 趋势定投
    VALUE_AVERAGING = "value_averaging"     # 价值平均
    MEAN_REVERSION = "mean_reversion"        # 均值回归
    MARTINGALE = "martingale"               # 马丁格尔


@dataclass
class DCATrade:
    """定投交易记录"""
    date: str
    action: str           # BUY / SELL / ADJUST
    price: float
    shares: int
    amount: float         # 投入金额
    cumulative_shares: int  # 累计份额
    cumulative_invested: float  # 累计投入
    nav: float           # 基金净值
    remark: str = ""


@dataclass
class DCAResult:
    """定投回测结果"""
    strategy_name: str
    variant: DCAVariant

    # 投资统计
    total_invested: float          # 总投入
    final_value: float             # 最终市值
    total_return: float            # 总收益
    total_return_pct: float        # 总收益率

    # 份额统计
    total_shares: float           # 总份额
    avg_cost: float               # 单位成本

    # 交易记录
    trades: List[DCATrade]

    # 时间序列
    nav_series: List[Dict]        # 净值序列
    value_series: List[Dict]      # 价值序列
    invested_series: List[Dict]    # 投入序列

    # 风险指标
    max_drawdown: float           # 最大回撤
    volatility: float            # 波动率
    sharpe_ratio: float          # 夏普比率

    def to_dict(self) -> Dict:
        return {
            'strategy_name': self.strategy_name,
            'variant': self.variant.value,
            'total_invested': round(self.total_invested, 2),
            'final_value': round(self.final_value, 2),
            'total_return': round(self.total_return, 2),
            'total_return_pct': round(self.total_return_pct, 2),
            'total_shares': round(self.total_shares, 2),
            'avg_cost': round(self.avg_cost, 4),
            'max_drawdown': round(self.max_drawdown, 2),
            'volatility': round(self.volatility, 2),
            'sharpe_ratio': round(self.sharpe_ratio, 2),
            'trade_count': len(self.trades)
        }


@dataclass
class DCAConfig:
    """定投配置"""
    variant: DCAVariant = DCAVariant.FIXED_AMOUNT
    frequency: DCAFrequency = DCAFrequency.MONTHLY

    # 基础定投参数
    fixed_amount: float = 1000.0      # 定期定额：每次投入金额
    fixed_quantity: int = 100        # 定期定量：每次买入份额

    # 趋势定投参数
    trend_window: int = 20            # 趋势判断窗口
    trend_scale: float = 2.0          # 趋势强度放大因子

    # 价值平均参数
    target_growth_rate: float = 0.01  # 每月目标增长率
    max_adjustment: float = 3.0       # 最大调整倍数

    # 马丁格尔参数
    martingale_ratio: float = 2.0     # 亏损后加倍比例
    max_loss_streak: int = 5          # 最大连续亏损次数

    # 止盈止损
    take_profit_pct: float = 0.50     # 止盈线50%
    stop_loss_pct: float = -0.20      # 止损线-20%


class FundDCASimulator:
    """
    基金定投模拟器
    支持多种定投策略的回测和对比
    """

    def __init__(self, initial_capital: float = 100000.0):
        self.initial_capital = initial_capital
        self.commission_rate = 0.001  # 基金申购费通常0.1%
        self.nav = 1.0  # 初始净值

    def run_dca_backtest(
        self,
        nav_data: pd.DataFrame,
        config: DCAConfig,
        start_date: str = None,
        end_date: str = None,
        fund_name: str = "基金"
    ) -> DCAResult:
        """
        运行定投回测

        参数:
        - nav_data: 基金净值数据，DataFrame，需要包含 date, nav 列
        - config: 定投配置
        - start_date: 开始日期
        - end_date: 结束日期
        - fund_name: 基金名称
        """
        if nav_data is None or len(nav_data) == 0:
            return self._empty_result(config, fund_name)

        df = nav_data.copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')

        # 日期过滤
        if start_date:
            df = df[df['date'] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df['date'] <= pd.to_datetime(end_date)]

        if len(df) < 10:
            return self._empty_result(config, fund_name)

        # 根据频率确定交易日期
        trade_dates = self._generate_trade_dates(df['date'], config.frequency)

        # 运行对应策略
        if config.variant == DCAVariant.FIXED_AMOUNT:
            return self._fixed_amount_backtest(df, trade_dates, config, fund_name)
        elif config.variant == DCAVariant.FIXED_QUANTITY:
            return self._fixed_quantity_backtest(df, trade_dates, config, fund_name)
        elif config.variant == DCAVariant.TREND_FOLLOWING:
            return self._trend_following_backtest(df, trade_dates, config, fund_name)
        elif config.variant == DCAVariant.VALUE_AVERAGING:
            return self._value_averaging_backtest(df, trade_dates, config, fund_name)
        elif config.variant == DCAVariant.MEAN_REVERSION:
            return self._mean_reversion_backtest(df, trade_dates, config, fund_name)
        elif config.variant == DCAVariant.MARTINGALE:
            return self._martingale_backtest(df, trade_dates, config, fund_name)
        else:
            return self._fixed_amount_backtest(df, trade_dates, config, fund_name)

    def _generate_trade_dates(
        self,
        dates: pd.DatetimeIndex,
        frequency: DCAFrequency
    ) -> List[datetime]:
        """生成交易日期列表"""
        if frequency == DCAFrequency.DAILY:
            return dates.tolist()

        trade_dates = []
        prev_month = -1
        prev_week = -1

        for date in dates:
            should_trade = False

            if frequency == DCAFrequency.WEEKLY:
                # 每周一
                if date.weekday() == 0:
                    should_trade = True

            elif frequency == DCAFrequency.BIWEEKLY:
                # 每两周周一
                week_num = date.isocalendar()[1]
                if date.weekday() == 0 and (prev_week == -1 or week_num - prev_week >= 2):
                    should_trade = True
                    prev_week = week_num

            elif frequency == DCAFrequency.MONTHLY:
                # 每月第一个交易日
                month = date.month
                if month != prev_month:
                    trade_dates.append(date)
                    prev_month = month

            elif frequency == DCAFrequency.QUARTERLY:
                # 每季度第一个交易日
                quarter = (date.month - 1) // 3
                if quarter != prev_month:
                    trade_dates.append(date)
                    prev_month = quarter

            if should_trade:
                trade_dates.append(date)

        return trade_dates

    def _fixed_amount_backtest(
        self,
        df: pd.DataFrame,
        trade_dates: List[datetime],
        config: DCAConfig,
        fund_name: str
    ) -> DCAResult:
        """定期定额策略"""
        trades = []
        total_shares = 0.0
        total_invested = 0.0
        nav_series = []
        value_series = []
        invested_series = []

        prev_date = None
        prev_nav = None
        for row in safe_itertuples(df):
            date = row.date
            nav = row.nav

            # 更新净值序列
            current_value = total_shares * nav
            nav_series.append({'date': date.strftime('%Y-%m-%d'), 'nav': nav})
            value_series.append({
                'date': date.strftime('%Y-%m-%d'),
                'value': round(current_value, 2),
                'invested': round(total_invested, 2)
            })

            # 检查是否需要定投
            if date in trade_dates:
                amount = config.fixed_amount
                shares = amount * (1 - self.commission_rate) / nav
                shares = int(shares * 100) / 100  # 保留2位小数

                total_shares += shares
                total_invested += amount

                trades.append(DCATrade(
                    date=date.strftime('%Y-%m-%d'),
                    action='BUY',
                    price=nav,
                    shares=shares,
                    amount=amount,
                    cumulative_shares=total_shares,
                    cumulative_invested=total_invested,
                    nav=nav,
                    remark='定投'
                ))

            prev_date = date
            prev_nav = nav

        return self._build_result(
            fund_name, config, trades, nav_series, value_series, [],
            total_shares, total_invested
        )

    def _fixed_quantity_backtest(
        self,
        df: pd.DataFrame,
        trade_dates: List[datetime],
        config: DCAConfig,
        fund_name: str
    ) -> DCAResult:
        """定期定量策略"""
        trades = []
        total_shares = 0.0
        total_invested = 0.0
        nav_series = []
        value_series = []

        prev_nav = None
        for row in safe_itertuples(df):
            date = row.date
            nav = row.nav

            current_value = total_shares * nav
            nav_series.append({'date': date.strftime('%Y-%m-%d'), 'nav': nav})
            value_series.append({
                'date': date.strftime('%Y-%m-%d'),
                'value': round(current_value, 2),
                'invested': round(total_invested, 2)
            })

            if date in trade_dates:
                shares = config.fixed_quantity
                amount = shares * nav * (1 + self.commission_rate)

                total_shares += shares
                total_invested += amount

                trades.append(DCATrade(
                    date=date.strftime('%Y-%m-%d'),
                    action='BUY',
                    price=nav,
                    shares=shares,
                    amount=amount,
                    cumulative_shares=total_shares,
                    cumulative_invested=total_invested,
                    nav=nav,
                    remark='定投'
                ))

            prev_nav = nav

        return self._build_result(
            fund_name, config, trades, nav_series, value_series, [],
            total_shares, total_invested
        )

    def _trend_following_backtest(
        self,
        df: pd.DataFrame,
        trade_dates: List[datetime],
        config: DCAConfig,
        fund_name: str
    ) -> DCAResult:
        """趋势定投策略 - 根据均线趋势调整定投金额"""
        trades = []
        total_shares = 0.0
        total_invested = 0.0
        nav_series = []
        value_series = []

        # 计算移动平均
        df['ma'] = df['nav'].rolling(window=config.trend_window).mean()

        prev_nav = None
        for row in safe_itertuples(df):
            date = row.date
            nav = row.nav
            ma = getattr(row, 'ma', nav)
            if pd.isna(ma):
                ma = nav

            current_value = total_shares * nav
            nav_series.append({'date': date.strftime('%Y-%m-%d'), 'nav': nav})
            value_series.append({
                'date': date.strftime('%Y-%m-%d'),
                'value': round(current_value, 2),
                'invested': round(total_invested, 2)
            })

            if date in trade_dates and pd.notna(ma):
                # 趋势强度：当前价格/均线
                trend_ratio = nav / ma

                # 趋势越强，买入越少（避免追高）
                # 趋势越弱，买入越多（逢低加仓）
                if trend_ratio > 1.0:
                    # 价格上涨，减少投入
                    amount = config.fixed_amount / (1 + (trend_ratio - 1) * config.trend_scale)
                else:
                    # 价格下跌，增加投入
                    amount = config.fixed_amount * (1 + (1 - trend_ratio) * config.trend_scale)

                amount = max(config.fixed_amount * 0.5, min(amount, config.fixed_amount * 3))

                shares = amount * (1 - self.commission_rate) / nav
                shares = int(shares * 100) / 100

                total_shares += shares
                total_invested += amount

                trades.append(DCATrade(
                    date=date.strftime('%Y-%m-%d'),
                    action='BUY',
                    price=nav,
                    shares=shares,
                    amount=amount,
                    cumulative_shares=total_shares,
                    cumulative_invested=total_invested,
                    nav=nav,
                    remark=f'趋势{trend_ratio:.2f}'
                ))

            prev_nav = nav

        return self._build_result(
            fund_name, config, trades, nav_series, value_series, [],
            total_shares, total_invested
        )

    def _value_averaging_backtest(
        self,
        df: pd.DataFrame,
        trade_dates: List[datetime],
        config: DCAConfig,
        fund_name: str
    ) -> DCAResult:
        """价值平均策略 - 目标是让市值按固定速率增长"""
        trades = []
        total_shares = 0.0
        total_invested = 0.0
        nav_series = []
        value_series = []

        target_value = self.initial_capital  # 初始目标市值

        prev_nav = None
        for row in safe_itertuples(df):
            date = row.date
            nav = row.nav

            current_value = total_shares * nav
            nav_series.append({'date': date.strftime('%Y-%m-%d'), 'nav': nav})
            value_series.append({
                'date': date.strftime('%Y-%m-%d'),
                'value': round(current_value, 2),
                'invested': round(total_invested, 2)
            })

            if date in trade_dates:
                # 目标市值增长
                target_value *= (1 + config.target_growth_rate)

                # 需要调整的金额
                value_diff = target_value - current_value

                # 限制调整幅度
                max_invest = config.fixed_amount * config.max_adjustment
                min_invest = -config.fixed_amount * 0.5  # 允许卖出一部分

                amount = max(min_invest, min(max_invest, value_diff))

                if amount > 0:
                    shares = amount * (1 - self.commission_rate) / nav
                else:
                    shares = amount * (1 + self.commission_rate) / nav

                shares = int(shares * 100) / 100

                if abs(shares) >= 0.01:
                    total_shares += shares
                    total_invested += max(0, amount)

                    trades.append(DCATrade(
                        date=date.strftime('%Y-%m-%d'),
                        action='BUY' if amount > 0 else 'SELL',
                        price=nav,
                        shares=abs(shares),
                        amount=abs(amount),
                        cumulative_shares=total_shares,
                        cumulative_invested=total_invested,
                        nav=nav,
                        remark=f'目标差额{value_diff:.0f}'
                    ))

            prev_nav = nav

        return self._build_result(
            fund_name, config, trades, nav_series, value_series, [],
            total_shares, total_invested
        )

    def _mean_reversion_backtest(
        self,
        df: pd.DataFrame,
        trade_dates: List[datetime],
        config: DCAConfig,
        fund_name: str
    ) -> DCAResult:
        """均值回归策略 - 在价格偏离均值时调整"""
        trades = []
        total_shares = 0.0
        total_invested = 0.0
        nav_series = []
        value_series = []

        # 计算布林带
        df['ma'] = df['nav'].rolling(window=config.trend_window).mean()
        df['std'] = df['nav'].rolling(window=config.trend_window).std()
        df['upper'] = df['ma'] + 2 * df['std']
        df['lower'] = df['ma'] - 2 * df['std']

        prev_nav = None
        for row in safe_itertuples(df):
            date = row.date
            nav = row.nav
            ma = getattr(row, 'ma', nav)
            if pd.isna(ma):
                ma = nav
            upper = getattr(row, 'upper', nav)
            if pd.isna(upper):
                upper = nav
            lower = getattr(row, 'lower', nav)
            if pd.isna(lower):
                lower = nav

            current_value = total_shares * nav
            nav_series.append({'date': date.strftime('%Y-%m-%d'), 'nav': nav})
            value_series.append({
                'date': date.strftime('%Y-%m-%d'),
                'value': round(current_value, 2),
                'invested': round(total_invested, 2)
            })

            if date in trade_dates and pd.notna(ma):
                price_position = (nav - lower) / (upper - lower) if upper > lower else 0.5

                # 价格低位增加投入，高位减少投入
                if price_position < 0.3:
                    amount = config.fixed_amount * 1.5
                    remark = '严重低估'
                elif price_position < 0.5:
                    amount = config.fixed_amount * 1.2
                    remark = '轻度低估'
                elif price_position > 0.7:
                    amount = config.fixed_amount * 0.5
                    remark = '轻度高估'
                else:
                    amount = config.fixed_amount
                    remark = '正常估值'

                shares = amount * (1 - self.commission_rate) / nav
                shares = int(shares * 100) / 100

                total_shares += shares
                total_invested += amount

                trades.append(DCATrade(
                    date=date.strftime('%Y-%m-%d'),
                    action='BUY',
                    price=nav,
                    shares=shares,
                    amount=amount,
                    cumulative_shares=total_shares,
                    cumulative_invested=total_invested,
                    nav=nav,
                    remark=remark
                ))

            prev_nav = nav

        return self._build_result(
            fund_name, config, trades, nav_series, value_series, [],
            total_shares, total_invested
        )

    def _martingale_backtest(
        self,
        df: pd.DataFrame,
        trade_dates: List[datetime],
        config: DCAConfig,
        fund_name: str
    ) -> DCAResult:
        """马丁格尔策略 - 亏损后加倍投入"""
        trades = []
        total_shares = 0.0
        total_invested = 0.0
        nav_series = []
        value_series = []

        current_amount = config.fixed_amount
        loss_streak = 0
        prev_nav = None

        for row in safe_itertuples(df):
            date = row.date
            nav = row.nav

            current_value = total_shares * nav
            nav_series.append({'date': date.strftime('%Y-%m-%d'), 'nav': nav})
            value_series.append({
                'date': date.strftime('%Y-%m-%d'),
                'value': round(current_value, 2),
                'invested': round(total_invested, 2)
            })

            if date in trade_dates:
                shares = current_amount * (1 - self.commission_rate) / nav
                shares = int(shares * 100) / 100

                total_shares += shares
                total_invested += current_amount

                trades.append(DCATrade(
                    date=date.strftime('%Y-%m-%d'),
                    action='BUY',
                    price=nav,
                    shares=shares,
                    amount=current_amount,
                    cumulative_shares=total_shares,
                    cumulative_invested=total_invested,
                    nav=nav,
                    remark=f'连续亏损{loss_streak}次'
                ))

                # 更新状态
                if prev_nav is not None:
                    if nav < prev_nav:
                        loss_streak += 1
                        current_amount = min(
                            current_amount * config.martingale_ratio,
                            config.fixed_amount * config.max_adjustment
                        )
                    else:
                        loss_streak = max(0, loss_streak - 1)
                        current_amount = max(
                            config.fixed_amount,
                            current_amount / config.martingale_ratio
                        )

            prev_nav = nav

        return self._build_result(
            fund_name, config, trades, nav_series, value_series, [],
            total_shares, total_invested
        )

    def _build_result(
        self,
        fund_name: str,
        config: DCAConfig,
        trades: List[DCATrade],
        nav_series: List[Dict],
        value_series: List[Dict],
        invested_series: List[Dict],
        total_shares: float,
        total_invested: float
    ) -> DCAResult:
        """构建回测结果"""
        if not nav_series:
            return self._empty_result(config, fund_name)

        final_nav = nav_series[-1]['nav']
        final_value = total_shares * final_nav

        total_return = final_value - total_invested
        total_return_pct = total_return / total_invested if total_invested > 0 else 0

        avg_cost = total_invested / total_shares if total_shares > 0 else 0

        # 计算最大回撤
        values = [v['value'] for v in value_series]
        max_drawdown = 0.0
        peak = values[0] if values else 0
        for v in values:
            if v > peak:
                peak = v
            drawdown = (peak - v) / peak if peak > 0 else 0
            max_drawdown = max(max_drawdown, drawdown)

        # 波动率
        if len(values) > 1:
            returns = pd.Series(values).pct_change().dropna()
            volatility = returns.std() * np.sqrt(252)
        else:
            volatility = 0

        # 夏普比率（假设无风险利率3%）
        if volatility > 0:
            sharpe = (total_return_pct * 100 - 3) / (volatility * 100)
        else:
            sharpe = 0

        return DCAResult(
            strategy_name=fund_name,
            variant=config.variant,
            total_invested=total_invested,
            final_value=final_value,
            total_return=total_return,
            total_return_pct=total_return_pct,
            total_shares=total_shares,
            avg_cost=avg_cost,
            trades=trades,
            nav_series=nav_series,
            value_series=value_series,
            invested_series=invested_series,
            max_drawdown=max_drawdown,
            volatility=volatility,
            sharpe_ratio=sharpe
        )

    def _empty_result(self, config: DCAConfig, fund_name: str) -> DCAResult:
        """返回空结果"""
        return DCAResult(
            strategy_name=fund_name,
            variant=config.variant,
            total_invested=0,
            final_value=0,
            total_return=0,
            total_return_pct=0,
            total_shares=0,
            avg_cost=0,
            trades=[],
            nav_series=[],
            value_series=[],
            invested_series=[],
            max_drawdown=0,
            volatility=0,
            sharpe_ratio=0
        )

    def compare_strategies(
        self,
        nav_data: pd.DataFrame,
        start_date: str = None,
        end_date: str = None,
        fund_name: str = "基金"
    ) -> List[DCAResult]:
        """对比所有定投策略"""
        variants = [
            DCAVariant.FIXED_AMOUNT,
            DCAVariant.FIXED_QUANTITY,
            DCAVariant.TREND_FOLLOWING,
            DCAVariant.VALUE_AVERAGING,
            DCAVariant.MEAN_REVERSION,
        ]

        results = []
        for variant in variants:
            config = DCAConfig(variant=variant)
            result = self.run_dca_backtest(nav_data, config, start_date, end_date, fund_name)
            results.append(result)

        return results


def simulate_fund_dca(
    fund_code: str,
    start_date: str,
    end_date: str,
    monthly_amount: float = 1000.0,
    variant: DCAVariant = DCAVariant.FIXED_AMOUNT
) -> DCAResult:
    """
    便捷函数：模拟基金定投
    需要传入基金净值数据
    """
    # 这里应该从数据源获取基金净值
    # 简化版：生成模拟数据
    dates = pd.date_range(start_date, end_date, freq='D')
    nav_data = pd.DataFrame({
        'date': dates,
        'nav': [1.0 + i * 0.001 + np.random.randn() * 0.01 for i in range(len(dates))]
    })

    config = DCAConfig(
        variant=variant,
        fixed_amount=monthly_amount,
        frequency=DCAFrequency.MONTHLY
    )

    simulator = FundDCASimulator()
    return simulator.run_dca_backtest(nav_data, config, start_date, end_date, fund_code)
