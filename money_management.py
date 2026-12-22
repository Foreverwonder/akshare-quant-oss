"""
资金管理模块 - 高级版
提供组合风险管理、相关性仓位管理、动态仓位调整等功能
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import pandas as pd
import numpy as np


@dataclass
class SectorExposure:
    """行业敞口"""
    sector: str
    position_value: float
    exposure_pct: float  # 占总资产比例
    max_exposure_pct: float  # 行业上限


@dataclass
class RiskLimit:
    """风险限制配置"""
    max_sector_exposure: float = 0.30  # 单行业最大敞口30%
    max_single_position: float = 0.20  # 单只股票最大20%
    max_total_position: float = 0.85   # 总仓位最大85%
    max_leverage: float = 1.0         # 最大杠杆
    max_drawdown_stop: float = 0.15   # 回撤止损线15%
    var_confidence: float = 0.95      # VaR置信度
    correlation_threshold: float = 0.7 # 相关性阈值


@dataclass
class PortfolioRisk:
    """组合风险状态"""
    total_exposure: float           # 总敞口
    sector_exposures: List[SectorExposure]  # 行业敞口
    correlation_risk: float         # 相关性风险
    var_daily: float               # 日VaR
    var_weekly: float             # 周VaR
    max_drawdown_current: float    # 当前回撤
    leverage: float                # 当前杠杆
    risk_status: str               # NORMAL/WARNING/DANGER


class MoneyManager:
    """
    高级资金管理器
    功能：
    - 组合风险控制（行业敞口、相关性）
    - 动态仓位调整（波动率、趋势强度）
    - 回撤保护（自动减仓）
    - 优先级队列（仓位再平衡）
    """

    def __init__(
        self,
        initial_cash: float = 100000.0,
        risk_limit: RiskLimit = None
    ):
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.risk_limit = risk_limit or RiskLimit()
        self.positions: Dict[str, Dict] = {}  # code -> {shares, avg_price, sector, entry_date}
        self.sector_map: Dict[str, str] = {}  # code -> sector

        # 风险状态
        self.peak_value = initial_cash
        self.current_drawdown = 0.0

        # 相关性矩阵缓存
        self.correlation_cache: Dict[str, float] = {}

        # 交易历史（用于计算统计）
        self.trade_history: List[Dict] = []

        # 手续费率
        self.commission_rate = 0.0003
        self.stamp_tax = 0.001

    def set_sector(self, code: str, sector: str):
        """设置股票行业分类"""
        self.sector_map[code] = sector

    def calculate_portfolio_risk(self, prices: Dict[str, float]) -> PortfolioRisk:
        """计算组合风险状态"""
        total_assets = self.get_total_assets(prices)
        if total_assets <= 0:
            return PortfolioRisk(0, [], 0, 0, 0, 0, 0, "NORMAL")

        # 总敞口
        total_exposure = 0.0
        sector_exposures: Dict[str, float] = {}
        position_values = {}

        for code, pos in self.positions.items():
            if code in prices:
                mv = pos['shares'] * prices[code]
                position_values[code] = mv
                total_exposure += mv

                sector = self.sector_map.get(code, "未分类")
                sector_exposures[sector] = sector_exposures.get(sector, 0) + mv

        # 行业敞口列表
        sector_list = []
        for sector, value in sector_exposures.items():
            exposure_pct = value / total_assets
            sector_list.append(SectorExposure(
                sector=sector,
                position_value=value,
                exposure_pct=exposure_pct,
                max_exposure_pct=self.risk_limit.max_sector_exposure
            ))

        # 相关性风险（简化版：高度相关持仓的数量）
        correlation_risk = self._calculate_correlation_risk(position_values)

        # VaR计算（简化版）
        var_daily = total_exposure * 0.02  # 假设日波动2%
        var_weekly = var_daily * np.sqrt(5)

        # 当前回撤
        self.current_drawdown = (self.peak_value - total_assets) / self.peak_value
        max_dd = self.current_drawdown

        # 杠杆
        leverage = total_exposure / total_assets if total_assets > 0 else 0

        # 风险状态
        if max_dd > self.risk_limit.max_drawdown_stop:
            risk_status = "DANGER"
        elif max_dd > self.risk_limit.max_drawdown_stop * 0.6:
            risk_status = "WARNING"
        else:
            risk_status = "NORMAL"

        return PortfolioRisk(
            total_exposure=total_exposure / total_assets,
            sector_exposures=sector_list,
            correlation_risk=correlation_risk,
            var_daily=var_daily,
            var_weekly=var_weekly,
            max_drawdown_current=max_dd,
            leverage=leverage,
            risk_status=risk_status
        )

    def _calculate_correlation_risk(self, position_values: Dict[str, float]) -> float:
        """计算相关性风险（简化版）"""
        if len(position_values) < 2:
            return 0.0

        # 这里应该计算实际相关性，但简化版返回持仓集中度
        total_value = sum(position_values.values())
        if total_value <= 0:
            return 0.0

        # Herfindahl集中度指数
        concentration = sum((v / total_value) ** 2 for v in position_values.values())
        return concentration

    def get_total_assets(self, prices: Dict[str, float]) -> float:
        """计算总资产"""
        position_value = sum(
            pos['shares'] * prices.get(code, pos['avg_price'])
            for code, pos in self.positions.items()
        )
        return self.cash + position_value

    def can_open_position(
        self,
        code: str,
        shares: int,
        price: float,
        prices: Dict[str, float]
    ) -> Tuple[bool, str]:
        """
        检查是否可以开仓（组合风险视角）
        返回: (可以开仓, 原因)
        """
        total_assets = self.get_total_assets(prices)
        if total_assets <= 0:
            return False, "总资产为0"

        position_value = shares * price
        position_pct = position_value / total_assets

        # 1. 单只仓位限制
        if position_pct > self.risk_limit.max_single_position:
            return False, f"单只仓位{position_pct:.1%}超过限制{self.risk_limit.max_single_position:.1%}"

        # 2. 总仓位限制
        current_exposure = sum(
            pos['shares'] * prices.get(c, pos['avg_price'])
            for c, pos in self.positions.items()
        )
        new_exposure = current_exposure + position_value
        new_total_pct = new_exposure / total_assets
        if new_total_pct > self.risk_limit.max_total_position:
            return False, f"总仓位{new_total_pct:.1%}超过限制{self.risk_limit.max_total_position:.1%}"

        # 3. 行业敞口限制
        sector = self.sector_map.get(code, "未分类")
        sector_exposure = sum(
            pos['shares'] * prices.get(c, pos['avg_price'])
            for c, pos in self.positions.items()
            if self.sector_map.get(c, "未分类") == sector
        )
        new_sector_pct = (sector_exposure + position_value) / total_assets
        if new_sector_pct > self.risk_limit.max_sector_exposure:
            return False, f"行业{sector}敞口{new_sector_pct:.1%}超过限制{self.risk_limit.max_sector_exposure:.1%}"

        # 4. 回撤保护
        if self.current_drawdown > self.risk_limit.max_drawdown_stop * 0.8:
            return False, f"当前回撤{self.current_drawdown:.1%}接近止损线，禁止开新仓"

        # 5. 杠杆限制
        new_leverage = new_exposure / total_assets
        if new_leverage > self.risk_limit.max_leverage:
            return False, f"杠杆{new_leverage:.2f}超过限制{self.risk_limit.max_leverage:.2f}"

        return True, "可以开仓"

    def calculate_position_size_volatility(
        self,
        code: str,
        price: float,
        volatility: float,  # 历史波动率
        target_risk_pct: float = 0.02
    ) -> int:
        """
        基于波动率的动态仓位计算
        波动率越高，仓位越小
        """
        total_assets = self.cash + sum(
            pos['shares'] * price  # 简化用当前价格
            for code, pos in self.positions.items()
        )

        # 风险金额 = 总资产 * 目标风险比例
        risk_amount = total_assets * target_risk_pct

        # 止损空间 = 价格 * 波动率 * 系数
        stop_distance = price * volatility * 2  # 2倍波动率作为止损

        if stop_distance > 0:
            shares = int(risk_amount / stop_distance / 100) * 100
        else:
            shares = int(total_assets * 0.1 / price / 100) * 100

        return max(shares, 0)

    def calculate_position_size_trend(
        self,
        code: str,
        price: float,
        trend_strength: float,  # 0-1, 趋势强度
        base_position_pct: float = 0.10
    ) -> int:
        """
        基于趋势强度的仓位调整
        趋势越强，仓位越大
        """
        # 趋势强度映射到仓位比例: 0 -> 50% base, 1 -> 150% base
        position_pct = base_position_pct * (0.5 + trend_strength)

        total_assets = self.cash + sum(
            pos['shares'] * price
            for code, pos in self.positions.items()
        )

        target_value = total_assets * position_pct
        shares = int(target_value / price / 100) * 100

        return max(shares, 0)

    def rebalance_portfolio(
        self,
        target_weights: Dict[str, float],
        prices: Dict[str, float],
        tolerance: float = 0.05
    ) -> List[Dict]:
        """
        组合再平衡
        返回需要执行的交易列表
        """
        total_assets = self.get_total_assets(prices)
        if total_assets <= 0:
            return []

        trades = []
        current_weights = {}

        # 计算当前权重
        for code in set(list(self.positions.keys()) + list(target_weights.keys())):
            if code in self.positions:
                mv = self.positions[code]['shares'] * prices.get(code, self.positions[code]['avg_price'])
                current_weights[code] = mv / total_assets
            else:
                current_weights[code] = 0.0

        # 检查每个目标持仓
        for code, target_weight in target_weights.items():
            current_weight = current_weights.get(code, 0.0)
            diff = target_weight - current_weight

            # 超过容忍度才交易
            if abs(diff) > tolerance:
                target_value = total_assets * target_weight
                current_value = total_assets * current_weight
                value_diff = target_value - current_value

                price = prices.get(code)
                if price is None:
                    continue

                shares_diff = int(value_diff / price / 100) * 100

                if shares_diff > 0:
                    trades.append({
                        'action': 'BUY',
                        'code': code,
                        'shares': shares_diff,
                        'price': price
                    })
                elif shares_diff < 0:
                    trades.append({
                        'action': 'SELL',
                        'code': code,
                        'shares': abs(shares_diff),
                        'price': price
                    })

        return trades

    def apply_drawdown_protection(self, prices: Dict[str, float]) -> List[Dict]:
        """
        回撤保护：超过止损线时自动减仓
        返回需要平仓的股票列表
        """
        total_assets = self.get_total_assets(prices)
        if total_assets <= 0:
            return []

        # 更新峰值
        if total_assets > self.peak_value:
            self.peak_value = total_assets

        drawdown = (self.peak_value - total_assets) / self.peak_value

        # 未超过回撤限制
        if drawdown < self.risk_limit.max_drawdown_stop:
            return []

        # 需要减仓
        liquidation_trades = []
        reduction_pct = min(drawdown / self.risk_limit.max_drawdown_stop, 1.0)

        for code, pos in list(self.positions.items()):
            if code in prices:
                shares_to_sell = int(pos['shares'] * reduction_pct / 100) * 100
                if shares_to_sell > 0:
                    liquidation_trades.append({
                        'action': 'SELL',
                        'code': code,
                        'shares': shares_to_sell,
                        'price': prices[code],
                        'reason': 'drawdown_protection'
                    })

        return liquidation_trades

    def execute_trade(
        self,
        action: str,
        code: str,
        shares: int,
        price: float,
        sector: str = "未分类",
        date: str = None
    ):
        """执行交易"""
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')

        cost = shares * price
        if action == 'BUY':
            commission = cost * self.commission_rate
            tax = cost * self.stamp_tax
            total_cost = cost + commission + tax
            if total_cost > self.cash:
                return False

            self.cash -= total_cost

            if code in self.positions:
                old = self.positions[code]
                total_shares = old['shares'] + shares
                total_cost_basis = old['shares'] * old['avg_price'] + shares * price
                new_avg = total_cost_basis / total_shares
                self.positions[code] = {
                    'shares': total_shares,
                    'avg_price': new_avg,
                    'sector': sector,
                    'entry_date': old.get('entry_date', date)
                }
            else:
                self.positions[code] = {
                    'shares': shares,
                    'avg_price': price,
                    'sector': sector,
                    'entry_date': date
                }

            self.sector_map[code] = sector

        elif action == 'SELL':
            if code not in self.positions:
                return False

            revenue = shares * price
            commission = revenue * self.commission_rate
            tax = revenue * self.stamp_tax
            net_revenue = revenue - commission - tax

            self.cash += net_revenue

            pos = self.positions[code]
            if shares >= pos['shares']:
                del self.positions[code]
            else:
                pos['shares'] -= shares

        self.trade_history.append({
            'date': date,
            'action': action,
            'code': code,
            'shares': shares,
            'price': price
        })

        return True

    def get_position_sizing_recommendation(
        self,
        code: str,
        price: float,
        prices: Dict[str, float],
        volatility: float = 0.02,
        trend_strength: float = 0.5,
        win_rate: float = 0.5
    ) -> Dict:
        """获取仓位建议"""
        total_assets = self.get_total_assets(prices)

        # Kelly仓位
        kelly_pct = self._calculate_kelly(win_rate, 1.5, 1.0)  # 假设盈亏比1.5

        # 波动率仓位
        vol_shares = self.calculate_position_size_volatility(
            code, price, volatility, target_risk_pct=0.02
        )

        # 趋势仓位
        trend_shares = self.calculate_position_size_trend(
            code, price, trend_strength, base_position_pct=0.10
        )

        # 风险限制仓位
        risk_limit_shares = int(
            total_assets * self.risk_limit.max_single_position / price / 100
        ) * 100

        # 综合建议（取最小值）
        recommended_shares = min(vol_shares, trend_shares, risk_limit_shares)

        return {
            'kelly_pct': kelly_pct,
            'kelly_shares': int(total_assets * kelly_pct / price / 100) * 100,
            'volatility_shares': vol_shares,
            'trend_shares': trend_shares,
            'risk_limit_shares': risk_limit_shares,
            'recommended_shares': recommended_shares,
            'recommended_value': recommended_shares * price,
            'recommended_pct': recommended_shares * price / total_assets if total_assets > 0 else 0
        }

    def _calculate_kelly(self, win_rate: float, avg_win: float, avg_loss: float) -> float:
        """Kelly公式计算最优仓位比例"""
        if win_rate <= 0 or win_rate >= 1:
            return 0.0

        b = avg_win / avg_loss if avg_loss > 0 else 1.0
        if b <= 0:
            return 0.0

        q = 1 - win_rate
        kelly = (win_rate * b - q) / b

        # 半Kelly（降低波动）
        return max(0.0, min(kelly * 0.5, 0.25))

    def get_portfolio_summary(self, prices: Dict[str, float]) -> Dict:
        """获取组合摘要"""
        total_assets = self.get_total_assets(prices)
        position_value = total_assets - self.cash

        return {
            'cash': round(self.cash, 2),
            'position_value': round(position_value, 2),
            'total_assets': round(total_assets, 2),
            'cash_pct': round(self.cash / total_assets, 4) if total_assets > 0 else 0,
            'position_pct': round(position_value / total_assets, 4) if total_assets > 0 else 0,
            'position_count': len(self.positions),
            'current_drawdown': round(self.current_drawdown, 4),
            'peak_value': round(self.peak_value, 2)
        }


class PortfolioOptimizer:
    """
    组合优化器 - 基于均值方差优化
    """

    def __init__(self, risk_free_rate: float = 0.03):
        self.risk_free_rate = risk_free_rate

    def optimize_weights(
        self,
        expected_returns: Dict[str, float],
        cov_matrix: pd.DataFrame,
        target_return: float = None,
        risk_aversion: float = 1.0
    ) -> Dict[str, float]:
        """
        均值方差优化
        最大化: (E[r] - r_f) - 0.5 * risk_aversion * E[r]' * Cov * E[r]

        参数:
        - expected_returns: 预期收益 dict
        - cov_matrix: 协方差矩阵 DataFrame
        - target_return: 目标收益（可选）
        - risk_aversion: 风险厌恶系数

        返回: 最优权重 dict
        """
        if not expected_returns or cov_matrix.empty:
            return {}

        assets = list(expected_returns.keys())
        n = len(assets)

        if n == 0:
            return {}
        elif n == 1:
            return {assets[0]: 1.0}

        # 如果只有两个资产，简化处理
        if n == 2:
            return self._optimize_two_assets(expected_returns, cov_matrix, risk_aversion)

        # 多个资产：使用解析解（无约束）
        # w* = (1/risk_aversion) * Cov^(-1) * (E - r_f * 1)
        try:
            cov_inv = np.linalg.inv(cov_matrix.values + np.eye(n) * 1e-6)

            # 预期收益向量
            mu = np.array([expected_returns[a] for a in assets])

            # 无风险利率向量
            rf_vector = np.full(n, self.risk_free_rate)

            # 最大化收益 - 风险
            excess_returns = mu - rf_vector
            raw_weights = cov_inv @ excess_returns

            # 归一化
            total = raw_weights.sum()
            if abs(total) < 1e-10:
                return {a: 1.0 / n for a in assets}

            weights = raw_weights / total

            # 限制在 [0, 1] 范围内
            weights = np.clip(weights, 0, 1)

            # 再次归一化
            weights = weights / weights.sum()

            return {assets[i]: max(0, weights[i]) for i in range(n)}

        except np.linalg.LinAlgError:
            # 矩阵奇异，使用等权重
            return {a: 1.0 / n for a in assets}

    def _optimize_two_assets(
        self,
        expected_returns: Dict[str, float],
        cov_matrix: pd.DataFrame,
        risk_aversion: float
    ) -> Dict[str, float]:
        """两个资产的解析解"""
        assets = list(expected_returns.keys())
        r1, r2 = expected_returns[assets[0]], expected_returns[assets[1]]

        cov_12 = cov_matrix.iloc[0, 1] if not cov_matrix.empty else 0
        var_1 = cov_matrix.iloc[0, 0] if not cov_matrix.empty else 1
        var_2 = cov_matrix.iloc[1, 1] if not cov_matrix.empty else 1

        # 无约束解析解
        denom = var_1 + var_2 - 2 * cov_12
        if abs(denom) < 1e-10:
            return {assets[0]: 0.5, assets[1]: 0.5}

        w1 = (r1 - r2 - risk_aversion * (var_1 - cov_12)) / denom

        # 限制在 [0, 1]
        w1 = max(0, min(1, w1))
        w2 = 1 - w1

        return {assets[0]: w1, assets[1]: w2}

    def calculate_efficient_frontier(
        self,
        expected_returns: Dict[str, float],
        cov_matrix: pd.DataFrame,
        n_points: int = 50
    ) -> Tuple[List[float], List[float]]:
        """
        计算有效前沿
        返回: (收益率列表, 波动率列表)
        """
        if not expected_returns:
            return [], []

        assets = list(expected_returns.keys())
        returns = list(expected_returns.values())

        # 简单方法：生成不同目标收益下的最优组合
        min_return = min(returns)
        max_return = max(returns)

        efficient_returns = []
        efficient_volatilities = []

        for i in range(n_points):
            target = min_return + (max_return - min_return) * i / (n_points - 1)

            weights = self.optimize_weights(
                expected_returns,
                cov_matrix,
                target_return=target
            )

            if weights:
                # 计算组合收益和波动率
                port_return = sum(weights[a] * expected_returns[a] for a in assets)

                # 组合波动率
                weights_arr = np.array([weights.get(a, 0) for a in assets])
                cov_arr = cov_matrix.values if not cov_matrix.empty else np.eye(len(assets))
                port_var = weights_arr @ cov_arr @ weights_arr
                port_vol = np.sqrt(port_var)

                efficient_returns.append(port_return)
                efficient_volatilities.append(port_vol)

        return efficient_returns, efficient_volatilities

    def calculate_portfolio_metrics(
        self,
        weights: Dict[str, float],
        expected_returns: Dict[str, float],
        cov_matrix: pd.DataFrame
    ) -> Dict[str, float]:
        """计算组合指标"""
        if not weights:
            return {}

        assets = list(weights.keys())
        weights_arr = np.array([weights.get(a, 0) for a in assets])

        # 预期收益
        port_return = sum(weights[a] * expected_returns.get(a, 0) for a in assets)

        # 波动率
        if not cov_matrix.empty:
            cov_arr = cov_matrix.values
            port_var = weights_arr @ cov_arr @ weights_arr
            port_vol = np.sqrt(port_var)
        else:
            port_vol = 0

        # 夏普比率
        sharpe = (port_return - self.risk_free_rate) / port_vol if port_vol > 0 else 0

        return {
            'expected_return': port_return,
            'volatility': port_vol,
            'sharpe_ratio': sharpe
        }
