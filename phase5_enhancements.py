"""
Phase 5 增强模块 - 风控与绩效优化
功能：
1. 动态止损与杠杆管理
2. 组合优化器 (均值方差/风险平价)
3. 滚动回撤预警系统
4. 绩效归因可视化
5. 组合压力测试
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import json

# 可视化 (可选导入)
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib import font_manager
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# ============================================================
# 第一部分：动态止损与杠杆管理
# ============================================================

@dataclass
class StopLossConfig:
    """止损配置"""
    method: str = "atr"           # atr / volatility / fixed / trailing
    atr_period: int = 14           # ATR计算周期
    atr_multiplier: float = 2.0    # ATR倍数
    volatility_period: int = 20    # 波动率计算周期
    volatility_multiplier: float = 2.0
    trailing_pct: float = 0.10    # 跟踪止损比例
    fixed_pct: float = 0.07       # 固定止损比例
    use_trailing: bool = True      # 是否使用追踪止损


@dataclass
class LeverageConfig:
    """杠杆配置"""
    base_leverage: float = 1.0
    max_leverage: float = 2.0
    min_leverage: float = 0.5
    volatility_lookback: int = 20  # 波动率回溯期
    leverage_scaling: float = 0.5   # 杠杆缩放因子 (0-1)


class DynamicStopLoss:
    """
    动态止损管理器
    支持: ATR止损、波动率止损、固定止损、追踪止损
    """

    def __init__(self, config: StopLossConfig = None):
        self.config = config or StopLossConfig()
        self._atr_cache: Dict[str, float] = {}
        self._volatility_cache: Dict[str, float] = {}
        self._peak_prices: Dict[str, float] = {}

    def calculate_stop_loss(
        self,
        code: str,
        entry_price: float,
        current_price: float,
        atr: float = None,
        volatility: float = None,
        high_price: float = None
    ) -> Dict:
        """
        计算止损价格

        Returns:
            {
                'stop_price': float,
                'stop_type': str,
                'reason': str
            }
        """
        method = self.config.method

        if method == "atr":
            if atr is None:
                atr = self._atr_cache.get(code, entry_price * 0.02)
            stop_price = current_price - self.config.atr_multiplier * atr
            reason = f"ATR({self.config.atr_multiplier}x)"

        elif method == "volatility":
            if volatility is None:
                volatility = self._volatility_cache.get(code, 0.02)
            stop_price = current_price * (1 - self.config.volatility_multiplier * volatility)
            reason = f"Volatility({self.config.volatility_multiplier}x)"

        elif method == "fixed":
            stop_price = entry_price * (1 - self.config.fixed_pct)
            reason = f"Fixed({self.config.fixed_pct:.0%})"

        elif method == "trailing":
            # 追踪止损
            if high_price is None:
                high_price = self._peak_prices.get(code, current_price)

            # 更新峰值
            if high_price > self._peak_prices.get(code, current_price):
                self._peak_prices[code] = high_price

            # 从最高点回撤
            stop_price = high_price * (1 - self.config.trailing_pct)
            reason = f"Trailing({self.config.trailing_pct:.0%})"

        else:
            stop_price = entry_price * 0.95
            reason = "Default"

        return {
            'stop_price': stop_price,
            'stop_type': method,
            'reason': reason,
            'current_price': current_price,
            'entry_price': entry_price,
            'distance_pct': (current_price - stop_price) / current_price
        }

    def should_stop(
        self,
        code: str,
        entry_price: float,
        current_price: float,
        atr: float = None,
        volatility: float = None,
        high_price: float = None
    ) -> Tuple[bool, str]:
        """检查是否应该止损"""
        stop_info = self.calculate_stop_loss(
            code, entry_price, current_price, atr, volatility, high_price
        )

        if current_price <= stop_info['stop_price']:
            return True, f"{stop_info['reason']} 触发止损: {current_price:.2f} <= {stop_info['stop_price']:.2f}"

        return False, ""

    def update_indicators(self, code: str, atr: float = None, volatility: float = None):
        """更新缓存的指标"""
        if atr is not None:
            self._atr_cache[code] = atr
        if volatility is not None:
            self._volatility_cache[code] = volatility


class DynamicLeverageManager:
    """
    动态杠杆管理器
    根据市场波动率自动调整杠杆
    """

    def __init__(self, config: LeverageConfig = None):
        self.config = config or LeverageConfig()
        self._volatility_history: List[float] = []
        self._current_leverage = config.base_leverage if config else 1.0

    def calculate_leverage(
        self,
        current_volatility: float,
        target_volatility: float = 0.015  # 目标日波动率 1.5%
    ) -> float:
        """
        基于波动率计算目标杠杆

        原理:
        - 当市场波动率高时，降低杠杆以控制风险
        - 当市场波动率低时，可以适当提高杠杆
        """
        if current_volatility <= 0:
            return self.config.base_leverage

        # 计算杠杆 = 目标波动率 / 当前波动率
        raw_leverage = target_volatility / current_volatility

        # 应用缩放因子
        scaled_leverage = (
            self.config.base_leverage * (1 - self.config.leverage_scaling) +
            raw_leverage * self.config.leverage_scaling
        )

        # 限制在 [min, max] 范围内
        bounded_leverage = max(
            self.config.min_leverage,
            min(self.config.max_leverage, scaled_leverage)
        )

        self._current_leverage = bounded_leverage
        self._volatility_history.append(current_volatility)

        # 保持历史记录在合理范围
        if len(self._volatility_history) > 252:
            self._volatility_history = self._volatility_history[-252:]

        return bounded_leverage

    def get_current_leverage(self) -> float:
        """获取当前杠杆"""
        return self._current_leverage

    def get_recommended_position_size(
        self,
        total_assets: float,
        price: float,
        current_volatility: float,
        target_risk_pct: float = 0.02
    ) -> int:
        """
        计算推荐仓位数量（考虑杠杆）

        Returns:
            推荐的买入股数
        """
        leverage = self.calculate_leverage(current_volatility)

        # 风险金额 = 总资产 * 目标风险比例
        risk_amount = total_assets * target_risk_pct

        # 止损空间（使用2倍波动率作为估算）
        stop_distance_pct = 2 * current_volatility
        stop_distance = price * stop_distance_pct

        # 基础股数
        base_shares = int(risk_amount / stop_distance / 100) * 100

        # 应用杠杆
        leveraged_shares = int(base_shares * leverage / 100) * 100

        return max(leveraged_shares, 0)

    def get_leverage_info(self) -> Dict:
        """获取杠杆状态信息"""
        return {
            'current_leverage': round(self._current_leverage, 3),
            'base_leverage': self.config.base_leverage,
            'max_leverage': self.config.max_leverage,
            'min_leverage': self.config.min_leverage,
            'volatility_avg': round(np.mean(self._volatility_history) if self._volatility_history else 0, 4),
            'volatility_current': round(self._volatility_history[-1] if self._volatility_history else 0, 4)
        }


# ============================================================
# 第二部分：组合优化器 - 均值方差 + 风险平价
# ============================================================

class PortfolioOptimizer:
    """
    增强版组合优化器

    支持:
    1. 均值方差优化 (Mean-Variance)
    2. 风险平价优化 (Risk Parity)
    3. 最小方差组合 (Minimum Variance)
    4. 最大夏普组合 (Maximum Sharpe)
    """

    def __init__(self, risk_free_rate: float = 0.03):
        self.risk_free_rate = risk_free_rate

    def optimize_mean_variance(
        self,
        expected_returns: Dict[str, float],
        cov_matrix: pd.DataFrame,
        target_return: float = None,
        risk_aversion: float = 1.0,
        weight_constraints: Dict[str, Tuple[float, float]] = None  # code -> (min, max)
    ) -> Dict[str, float]:
        """
        均值方差优化 (Markowitz)
        最大化: (E[r] - r_f) - 0.5 * risk_aversion * w' * Cov * w
        """
        if not expected_returns or cov_matrix.empty:
            return {}

        assets = list(expected_returns.keys())
        n = len(assets)

        if n == 0:
            return {}
        elif n == 1:
            return {assets[0]: 1.0}
        elif n == 2:
            return self._optimize_two_assets(expected_returns, cov_matrix, risk_aversion)

        try:
            cov_inv = np.linalg.inv(cov_matrix.values + np.eye(n) * 1e-6)
            mu = np.array([expected_returns[a] for a in assets])
            rf_vector = np.full(n, self.risk_free_rate)
            excess_returns = mu - rf_vector
            raw_weights = cov_inv @ excess_returns

            total = raw_weights.sum()
            if abs(total) < 1e-10:
                return {a: 1.0 / n for a in assets}

            weights = raw_weights / total
            weights = np.clip(weights, 0, 1)
            weights = weights / weights.sum()

            # 应用约束
            if weight_constraints:
                for i, asset in enumerate(assets):
                    if asset in weight_constraints:
                        min_w, max_w = weight_constraints[asset]
                        weights[i] = np.clip(weights[i], min_w, max_w)
                weights = weights / weights.sum()

            return {assets[i]: max(0, weights[i]) for i in range(n)}

        except np.linalg.LinAlgError:
            return {a: 1.0 / n for a in assets}

    def optimize_risk_parity(
        self,
        cov_matrix: pd.DataFrame,
        total_risk_budget: float = 0.15,  # 年化目标风险
        weight_constraints: Dict[str, Tuple[float, float]] = None
    ) -> Dict[str, float]:
        """
        风险平价优化

        原理: 每个资产对组合风险的贡献相等
        即: w_i * (Cov * w)_i / (w' * Cov * w) = 1/n

        使用数值优化求解
        """
        if cov_matrix.empty:
            return {}

        assets = list(cov_matrix.columns)
        n = len(assets)
        cov = cov_matrix.values

        # 尝试使用scipy，否则使用梯度下降
        try:
            from scipy.optimize import minimize

            def risk_contribution(weights):
                """计算各资产风险贡献"""
                port_var = weights @ cov @ weights
                if port_var < 1e-10:
                    return np.ones(n) / n

                marginal_risks = cov @ weights
                total_risk = np.sqrt(port_var)
                risk_contrib = weights * marginal_risks / total_risk
                return risk_contrib

            def objective(weights):
                """目标函数: 风险贡献方差最小化"""
                rc = risk_contribution(weights)
                target_rc = np.ones(n) / n * sum(rc)
                return np.sum((rc - target_rc) ** 2)

            # 初始权重 (等权)
            w0 = np.ones(n) / n

            # 优化
            result = minimize(
                objective,
                w0,
                method='SLSQP',
                bounds=[(0.01, 0.5) for _ in range(n)],
                constraints={'type': 'eq', 'fun': lambda w: sum(w) - 1}
            )

            if result.success:
                weights = result.x
            else:
                weights = w0

        except ImportError:
            # 无scipy，使用简化梯度下降
            weights = self._risk_parity_gradient_descent(cov, n)

        # 归一化
        weights = weights / weights.sum()

        # 应用约束
        if weight_constraints:
            for i, asset in enumerate(assets):
                if asset in weight_constraints:
                    min_w, max_w = weight_constraints[asset]
                    weights[i] = np.clip(weights[i], min_w, max_w)
            weights = weights / weights.sum()

        return {assets[i]: max(0, weights[i]) for i in range(n)}

    def _risk_parity_gradient_descent(
        self,
        cov: np.ndarray,
        n: int,
        learning_rate: float = 0.01,
        max_iterations: int = 1000,
        tolerance: float = 1e-6
    ) -> np.ndarray:
        """使用梯度下降实现风险平价 (无scipy备选)"""
        weights = np.ones(n) / n

        for _ in range(max_iterations):
            # 计算当前风险贡献
            port_var = weights @ cov @ weights
            if port_var < 1e-10:
                break

            marginal_risks = cov @ weights
            total_risk = np.sqrt(port_var)
            risk_contrib = weights * marginal_risks / total_risk

            # 目标: 每个资产风险贡献相等 (1/n)
            target_rc = np.ones(n) / n
            gradient = 2 * (risk_contrib - target_rc) * marginal_risks / total_risk

            # 更新权重
            new_weights = weights - learning_rate * gradient

            # 归一化并确保正值
            new_weights = np.maximum(new_weights, 0.01)
            new_weights = new_weights / new_weights.sum()

            # 检查收敛
            if np.abs(new_weights - weights).sum() < tolerance:
                break

            weights = new_weights

        return weights

    def optimize_minimum_variance(
        self,
        cov_matrix: pd.DataFrame,
        weight_constraints: Dict[str, Tuple[float, float]] = None
    ) -> Dict[str, float]:
        """
        最小方差组合
        最小化: w' * Cov * w
        """
        if cov_matrix.empty:
            return {}

        assets = list(cov_matrix.columns)
        n = len(assets)
        cov = cov_matrix.values

        def objective(weights):
            return weights @ cov @ weights

        # 尝试使用scipy，否则使用简化方法
        try:
            from scipy.optimize import minimize

            w0 = np.ones(n) / n
            bounds = [(0.0, 1.0) for _ in range(n)]
            if weight_constraints:
                bounds = [
                    (weight_constraints.get(a, (0, 1))[0],
                     weight_constraints.get(a, (0, 1))[1])
                    for a in assets
                ]

            result = minimize(
                objective,
                w0,
                method='SLSQP',
                bounds=bounds,
                constraints={'type': 'eq', 'fun': lambda w: sum(w) - 1}
            )

            weights = result.x if result.success else w0
        except ImportError:
            # 无scipy，使用简化方法：按波动率倒数加权
            diag = np.diag(cov)
            inv_var = 1.0 / (diag + 1e-10)
            weights = inv_var / inv_var.sum()

        weights = weights / weights.sum()
        return {assets[i]: max(0, weights[i]) for i in range(n)}

    def optimize_maximum_sharpe(
        self,
        expected_returns: Dict[str, float],
        cov_matrix: pd.DataFrame,
        weight_constraints: Dict[str, Tuple[float, float]] = None
    ) -> Dict[str, float]:
        """
        最大夏普比率组合
        最大化: (w' * mu - r_f) / sqrt(w' * Cov * w)
        """
        if not expected_returns or cov_matrix.empty:
            return {}

        assets = list(expected_returns.keys())
        n = len(assets)
        mu = np.array([expected_returns[a] for a in assets])
        cov = cov_matrix.values

        def objective(weights):
            port_return = weights @ mu
            port_vol = np.sqrt(weights @ cov @ weights)
            if port_vol < 1e-10:
                return -1e10
            sharpe = (port_return - self.risk_free_rate) / port_vol
            return -sharpe  # 最小化负的夏普 = 最大化夏普

        # 尝试使用scipy
        try:
            from scipy.optimize import minimize

            w0 = np.ones(n) / n
            bounds = [(0.0, 1.0) for _ in range(n)]
            if weight_constraints:
                bounds = [
                    (weight_constraints.get(a, (0, 1))[0],
                     weight_constraints.get(a, (0, 1))[1])
                    for a in assets
                ]

            result = minimize(
                objective,
                w0,
                method='SLSQP',
                bounds=bounds,
                constraints={'type': 'eq', 'fun': lambda w: sum(w) - 1}
            )

            weights = result.x if result.success else w0
        except ImportError:
            # 无scipy，使用简化方法：按风险调整收益加权
            diag = np.diag(cov)
            vol = np.sqrt(diag)
            # 简化: 权重与 (mu - r_f) / vol 成正比
            excess = mu - self.risk_free_rate
            risk_adj = excess / (vol + 1e-10)
            weights = np.maximum(risk_adj, 0)
            if weights.sum() > 0:
                weights = weights / weights.sum()
            else:
                weights = np.ones(n) / n

        weights = weights / weights.sum()
        return {assets[i]: max(0, weights[i]) for i in range(n)}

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

        port_return = sum(weights[a] * expected_returns.get(a, 0) for a in assets)

        if not cov_matrix.empty:
            cov_arr = cov_matrix.values
            port_var = weights_arr @ cov_arr @ weights_arr
            port_vol = np.sqrt(port_var)
        else:
            port_vol = 0

        sharpe = (port_return - self.risk_free_rate) / port_vol if port_vol > 0 else 0

        # 最大回撤估算 (使用波动率简化)
        max_dd_estimate = port_vol * 2 if port_vol > 0 else 0

        return {
            'expected_return': round(port_return * 100, 2),
            'volatility': round(port_vol * 100, 2),
            'sharpe_ratio': round(sharpe, 3),
            'max_drawdown_estimate': round(max_dd_estimate * 100, 2)
        }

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

        denom = var_1 + var_2 - 2 * cov_12
        if abs(denom) < 1e-10:
            return {assets[0]: 0.5, assets[1]: 0.5}

        w1 = (r1 - r2 - risk_aversion * (var_1 - cov_12)) / denom
        w1 = max(0, min(1, w1))

        return {assets[0]: w1, assets[1]: 1 - w1}

    def calculate_efficient_frontier(
        self,
        expected_returns: Dict[str, float],
        cov_matrix: pd.DataFrame,
        n_points: int = 50
    ) -> Tuple[List[float], List[float]]:
        """计算有效前沿"""
        if not expected_returns:
            return [], []

        assets = list(expected_returns.keys())
        returns = list(expected_returns.values())
        min_return = min(returns)
        max_return = max(returns)

        efficient_returns = []
        efficient_volatilities = []

        for i in range(n_points):
            target = min_return + (max_return - min_return) * i / (n_points - 1)
            weights = self.optimize_mean_variance(
                expected_returns, cov_matrix, target_return=target
            )

            if weights:
                port_return = sum(weights[a] * expected_returns[a] for a in assets)
                weights_arr = np.array([weights.get(a, 0) for a in assets])
                cov_arr = cov_matrix.values if not cov_matrix.empty else np.eye(len(assets))
                port_var = weights_arr @ cov_arr @ weights_arr
                port_vol = np.sqrt(port_var)

                efficient_returns.append(port_return)
                efficient_volatilities.append(port_vol)

        return efficient_returns, efficient_volatilities


# ============================================================
# 第三部分：滚动回撤预警系统
# ============================================================

@dataclass
class DrawdownWarning:
    """回撤预警"""
    timestamp: str
    drawdown_pct: float
    warning_level: str  # GREEN / YELLOW / ORANGE / RED
    message: str
    peak_value: float
    current_value: float
    recovery_estimate_days: int = None


class RollingDrawdownMonitor:
    """
    滚动回撤预警系统

    功能:
    - 计算滚动最大回撤
    - 滚动窗口回撤分析
    - 回撤预警触发
    - 回撤恢复时间估算
    """

    def __init__(
        self,
        window_days: int = 252,  # 滚动窗口 (1年)
        warning_thresholds: Dict[str, float] = None
    ):
        self.window_days = window_days
        self.warning_thresholds = warning_thresholds or {
            'GREEN': 0.05,    # 0-5% 回撤: 正常
            'YELLOW': 0.10,   # 5-10% 回撤: 关注
            'ORANGE': 0.15,   # 10-15% 回撤: 警告
            'RED': 0.20       # >15% 回撤: 危险
        }

        self._value_history: List[Tuple[str, float]] = []  # (date, value)
        self._peak_history: List[Tuple[str, float]] = []   # (date, peak)

    def add_value(self, date: str, value: float):
        """添加资产价值记录"""
        self._value_history.append((date, value))

        # 更新峰值
        if not self._peak_history:
            self._peak_history.append((date, value))
        else:
            last_peak = self._peak_history[-1][1]
            new_peak = max(last_peak, value)
            self._peak_history.append((date, new_peak))

        # 保持窗口内的数据
        if len(self._value_history) > self.window_days * 2:
            self._value_history = self._value_history[-self.window_days:]
            self._peak_history = self._peak_history[-self.window_days:]

    def calculate_current_drawdown(self) -> Tuple[float, float, float]:
        """
        计算当前回撤

        Returns: (drawdown_pct, peak_value, current_value)
        """
        if not self._value_history:
            return 0.0, 0.0, 0.0

        current_value = self._value_history[-1][1]
        peak_value = self._peak_history[-1][1]

        if peak_value <= 0:
            return 0.0, peak_value, current_value

        drawdown = (peak_value - current_value) / peak_value
        return drawdown, peak_value, current_value

    def calculate_rolling_drawdown(
        self,
        window_days: int = None
    ) -> pd.DataFrame:
        """
        计算滚动窗口内的回撤

        Returns:
            DataFrame with columns: [date, drawdown, peak, value]
        """
        window = window_days or self.window_days

        if len(self._value_history) < 2:
            return pd.DataFrame()

        dates = [v[0] for v in self._value_history]
        values = [v[1] for v in self._value_history]

        results = []
        for i in range(len(values)):
            start_idx = max(0, i - window + 1)
            window_values = values[start_idx:i+1]

            window_peak = max(window_values)
            current = values[i]
            dd = (window_peak - current) / window_peak if window_peak > 0 else 0

            results.append({
                'date': dates[i],
                'drawdown': dd,
                'peak': window_peak,
                'value': current
            })

        return pd.DataFrame(results)

    def calculate_max_drawdown(self) -> Tuple[float, str, str]:
        """
        计算历史最大回撤

        Returns: (max_dd_pct, peak_date, trough_date)
        """
        if len(self._value_history) < 2:
            return 0.0, "", ""

        dates = [v[0] for v in self._value_history]
        values = [v[1] for v in self._value_history]

        max_dd = 0.0
        peak_date = dates[0]
        trough_date = dates[0]
        peak_value = values[0]

        for i in range(len(values)):
            if values[i] > peak_value:
                peak_value = values[i]
                peak_date = dates[i]

            dd = (peak_value - values[i]) / peak_value
            if dd > max_dd:
                max_dd = dd
                trough_date = dates[i]

        return max_dd, peak_date, trough_date

    def get_warning_level(self, drawdown_pct: float = None) -> DrawdownWarning:
        """获取预警级别"""
        if drawdown_pct is None:
            drawdown_pct, peak, current = self.calculate_current_drawdown()
        else:
            _, peak, current = self.calculate_current_drawdown()

        if drawdown_pct <= self.warning_thresholds['GREEN']:
            level = 'GREEN'
            msg = "回撤正常，风险可控"
        elif drawdown_pct <= self.warning_thresholds['YELLOW']:
            level = 'YELLOW'
            msg = f"回撤{drawdown_pct:.1%}，需关注"
        elif drawdown_pct <= self.warning_thresholds['ORANGE']:
            level = 'ORANGE'
            msg = f"回撤{drawdown_pct:.1%}，警告"
        else:
            level = 'RED'
            msg = f"回撤{drawdown_pct:.1%}，危险！"

        # 估算恢复时间 (假设年化收益8%)
        recovery_days = None
        if drawdown_pct > 0:
            # 恢复需要的收益率
            recovery_return = drawdown_pct / (1 - drawdown_pct)
            # 假设日收益 8%/252
            daily_return = 0.08 / 252
            if daily_return > 0:
                recovery_days = int(recovery_return / daily_return)

        return DrawdownWarning(
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            drawdown_pct=drawdown_pct,
            warning_level=level,
            message=msg,
            peak_value=peak,
            current_value=current,
            recovery_estimate_days=recovery_days
        )

    def get_drawdown_statistics(self) -> Dict:
        """获取回撤统计"""
        df = self.calculate_rolling_drawdown()

        if df.empty:
            return {}

        return {
            'current_drawdown': round(df['drawdown'].iloc[-1] * 100, 2),
            'max_drawdown': round(df['drawdown'].max() * 100, 2),
            'avg_drawdown': round(df['drawdown'].mean() * 100, 2),
            'drawdown_days': int((df['drawdown'] > 0).sum()),
            'warning_level': self.get_warning_level(df['drawdown'].iloc[-1]).warning_level,
            'recovery_estimate_days': self.get_warning_level(df['drawdown'].iloc[-1]).recovery_estimate_days
        }


# ============================================================
# 第四部分：绩效归因可视化
# ============================================================

class PerformanceVisualizer:
    """
    绩效归因可视化

    生成:
    1. 收益瀑布图 (Waterfall Chart)
    2. 行业归因图
    3. 因子暴露图
    4. 回撤走势图
    5. 滚动收益分布图
    """

    def __init__(self, figsize: Tuple[int, int] = (12, 8), dpi: int = 100):
        self.figsize = figsize
        self.dpi = dpi
        self._font_path = None

        # 尝试设置中文字体
        if HAS_MATPLOTLIB:
            self._setup_chinese_font()

    def _setup_chinese_font(self):
        """设置中文字体"""
        if not HAS_MATPLOTLIB:
            return

        # 尝试找到可用的中文字体
        font_paths = [
            'C:/Windows/Fonts/msyh.ttc',  # 微软雅黑
            'C:/Windows/Fonts/simhei.ttf',  # 黑体
            'C:/Windows/Fonts/simsun.ttc',  # 宋体
        ]

        for path in font_paths:
            if Path(path).exists():
                self._font_path = path
                font_manager.fontManager.addfont(path)
                break

    def plot_waterfall_chart(
        self,
        attribution_data: Dict[str, float],
        title: str = "收益分解瀑布图",
        save_path: str = None
    ) -> Optional[str]:
        """
        绘制收益瀑布图

        attribution_data: {
            'initial': 100000,
            'allocation_effect': 5000,
            'selection_effect': 8000,
            'interaction_effect': 2000,
            'alpha': 3000,
            'final': 118000
        }
        """
        if not HAS_MATPLOTLIB:
            return None

        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)

        # 分解数据
        labels = list(attribution_data.keys())
        values = list(attribution_data.values())

        # 计算累积值
        cumulative = []
        running = 0
        for i, (label, val) in enumerate(zip(labels, values)):
            if i == 0 or i == len(values) - 1:  # 初始和最终值
                cumulative.append(val)
            else:
                cumulative.append(running + val)
            running += val if i > 0 and i < len(values) - 1 else 0

        # 颜色
        colors = []
        for i, val in enumerate(values):
            if i == 0 or i == len(values) - 1:
                colors.append('#2E86AB')  # 蓝色 - 开始/结束
            elif val >= 0:
                colors.append('#28A745')  # 绿色 - 正收益
            else:
                colors.append('#DC3545')  # 红色 - 负收益

        # 绘制
        x = np.arange(len(labels))
        bars = ax.bar(x, values, color=colors, edgecolor='white', linewidth=1.5)

        # 添加连接线
        for i in range(len(x) - 1):
            ax.plot([x[i] + 0.4, x[i + 1] - 0.4],
                   [cumulative[i], cumulative[i + 1]],
                   color='gray', linestyle='--', linewidth=1, alpha=0.7)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_ylabel('收益金额 (¥)')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        # 添加数值标签
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{val:,.0f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3 if height >= 0 else -15),
                       textcoords="offset points",
                       ha='center', va='bottom' if height >= 0 else 'top',
                       fontsize=9)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            plt.close()
            return save_path

        return None

    def plot_sector_attribution(
        self,
        sector_data: Dict[str, Dict],
        title: str = "行业归因分析",
        save_path: str = None
    ) -> Optional[str]:
        """
        绘制行业归因图

        sector_data: {
            '白酒': {'allocation': 0.5, 'selection': 1.2, 'interaction': 0.3},
            '金融': {'allocation': -0.2, 'selection': 0.8, 'interaction': 0.1},
            ...
        }
        """
        if not HAS_MATPLOTLIB:
            return None

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=self.dpi)

        sectors = list(sector_data.keys())

        # 左图: 堆叠条形图
        allocation = [sector_data[s].get('allocation', 0) * 100 for s in sectors]
        selection = [sector_data[s].get('selection', 0) * 100 for s in sectors]
        interaction = [sector_data[s].get('interaction', 0) * 100 for s in sectors]

        x = np.arange(len(sectors))
        width = 0.6

        ax1.bar(x, allocation, width, label='配置效应', color='#2E86AB')
        ax1.bar(x, selection, width, bottom=allocation, label='选股效应', color='#28A745')
        ax1.bar(x, interaction, width,
               bottom=[a + s for a, s in zip(allocation, selection)],
               label='交互效应', color='#FFC107')

        ax1.set_xticks(x)
        ax1.set_xticklabels(sectors, rotation=45, ha='right')
        ax1.set_ylabel('收益贡献 (%)')
        ax1.set_title('行业效应分解', fontsize=12, fontweight='bold')
        ax1.legend(loc='upper left')
        ax1.grid(axis='y', alpha=0.3)
        ax1.axhline(y=0, color='black', linewidth=0.5)

        # 右图: 饼图 - 收益来源分布
        total_allocation = sum(allocation)
        total_selection = sum(selection)
        total_interaction = sum(interaction)

        sizes = [abs(total_allocation), abs(total_selection), abs(total_interaction)]
        labels_pie = ['配置', '选股', '交互']
        colors_pie = ['#2E86AB', '#28A745', '#FFC107']
        explode = (0.05, 0.05, 0.05)

        # 只绘制非零部分
        non_zero = [(s, l, c, e) for s, l, c, e in zip(sizes, labels_pie, colors_pie, explode) if s > 0]
        if non_zero:
            sizes, labels_pie, colors_pie, explode = zip(*non_zero)
        else:
            return None

        ax2.pie(sizes, explode=explode, labels=labels_pie, colors=colors_pie,
               autopct='%1.1f%%', shadow=True, startangle=90)
        ax2.set_title('收益来源占比', fontsize=12, fontweight='bold')

        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            plt.close()
            return save_path

        return None

    def plot_factor_attribution(
        self,
        factor_data: Dict[str, float],
        title: str = "因子归因分析",
        save_path: str = None
    ) -> Optional[str]:
        """
        绘制因子归因图

        factor_data: {
            'market_beta': 0.8,
            'size_effect': 0.1,
            'value_effect': 0.2,
            'momentum_effect': -0.1,
            'alpha': 0.3
        }
        """
        if not HAS_MATPLOTLIB:
            return None

        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)

        factors = list(factor_data.keys())
        values = list(factor_data.values())

        # 按值排序
        sorted_pairs = sorted(zip(factors, values), key=lambda x: x[1])
        factors, values = zip(*sorted_pairs)

        colors = ['#28A745' if v >= 0 else '#DC3545' for v in values]

        x = np.arange(len(factors))
        bars = ax.barh(x, values, color=colors, edgecolor='white', height=0.6)

        ax.set_yticks(x)
        ax.set_yticklabels(factors)
        ax.set_xlabel('收益贡献 (%)')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        ax.axvline(x=0, color='black', linewidth=0.5)

        # 添加数值标签
        for bar, val in zip(bars, values):
            width = bar.get_width()
            ax.annotate(f'{val:+.2f}%',
                       xy=(width, bar.get_y() + bar.get_height() / 2),
                       xytext=(5 if width >= 0 else -5, 0),
                       textcoords="offset points",
                       ha='left' if width >= 0 else 'right',
                       va='center', fontsize=10)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            plt.close()
            return save_path

        return None

    def plot_drawdown_chart(
        self,
        drawdown_data: pd.DataFrame,
        title: str = "回撤分析",
        save_path: str = None
    ) -> Optional[str]:
        """
        绘制回撤走势图

        drawdown_data: DataFrame with [date, drawdown, peak, value]
        """
        if not HAS_MATPLOTLIB:
            return None

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), dpi=self.dpi,
                                        gridspec_kw={'height_ratios': [3, 1]})

        dates = pd.to_datetime(drawdown_data['date'])
        drawdowns = drawdown_data['drawdown'] * 100
        values = drawdown_data['value']

        # 回撤图
        ax1.fill_between(dates, drawdowns, 0, alpha=0.3, color='red')
        ax1.plot(dates, drawdowns, color='red', linewidth=1.5)
        ax1.set_ylabel('回撤 (%)')
        ax1.set_title(title, fontsize=14, fontweight='bold')
        ax1.grid(alpha=0.3)
        ax1.set_ylim(bottom=0)

        # 添加预警线
        ax1.axhline(y=5, color='green', linestyle='--', alpha=0.7, label='5% 关注线')
        ax1.axhline(y=10, color='orange', linestyle='--', alpha=0.7, label='10% 警告线')
        ax1.axhline(y=15, color='red', linestyle='--', alpha=0.7, label='15% 危险线')
        ax1.legend(loc='upper right')

        # 资产价值图
        ax2.fill_between(dates, values, alpha=0.3, color='blue')
        ax2.plot(dates, values, color='blue', linewidth=1.5)
        ax2.set_ylabel('资产价值 (¥)')
        ax2.set_xlabel('日期')
        ax2.grid(alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            plt.close()
            return save_path

        return None

    def plot_rolling_returns(
        self,
        returns_series: pd.Series,
        window: int = 20,
        title: str = "滚动收益分析",
        save_path: str = None
    ) -> Optional[str]:
        """
        绘制滚动收益分布图

        returns_series: 收益率序列
        """
        if not HAS_MATPLOTLIB:
            return None

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=self.dpi)

        # 滚动收益线图
        rolling_mean = returns_series.rolling(window).mean() * 100
        rolling_std = returns_series.rolling(window).std() * 100

        dates = returns_series.index
        ax1.plot(dates, rolling_mean, label=f'{window}日滚动均值', linewidth=1.5)
        ax1.fill_between(dates,
                         rolling_mean - rolling_std,
                         rolling_mean + rolling_std,
                         alpha=0.2, label=f'{window}日滚动±1σ')
        ax1.axhline(y=0, color='black', linewidth=0.5)
        ax1.set_ylabel('收益 (%)')
        ax1.set_title('滚动收益趋势', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)

        # 收益分布直方图
        returns_pct = returns_series * 100
        ax2.hist(returns_pct, bins=50, alpha=0.7, color='blue', edgecolor='white')
        ax2.axvline(x=returns_pct.mean(), color='red', linestyle='--',
                   label=f'均值: {returns_pct.mean():.2f}%')
        ax2.axvline(x=returns_pct.median(), color='green', linestyle='--',
                   label=f'中位数: {returns_pct.median():.2f}%')
        ax2.set_xlabel('收益 (%)')
        ax2.set_ylabel('频数')
        ax2.set_title('收益分布', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(alpha=0.3)

        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            plt.close()
            return save_path

        return None

    def generate_performance_dashboard(
        self,
        portfolio_values: List[float],
        benchmark_values: List[float],
        dates: List[str],
        attribution_data: Dict = None,
        output_dir: str = None
    ) -> Dict[str, str]:
        """
        生成完整性能仪表盘

        Returns:
            Dict of {chart_name: file_path}
        """
        if not HAS_MATPLOTLIB or not HAS_MATPLOTLIB:
            return {}

        output_dir = output_dir or 'performance_charts'
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        result = {}

        # 1. 回撤图
        df_dd = pd.DataFrame({
            'date': dates,
            'value': portfolio_values
        })

        # 计算回撤
        peak = df_dd['value'].cummax()
        df_dd['drawdown'] = (peak - df_dd['value']) / peak
        df_dd['peak'] = peak

        dd_path = f"{output_dir}/drawdown_chart.png"
        if self.plot_drawdown_chart(df_dd, save_path=dd_path):
            result['drawdown'] = dd_path

        # 2. 收益对比图
        returns = pd.Series(portfolio_values).pct_change().dropna()
        if len(returns) > 0:
            ret_path = f"{output_dir}/rolling_returns.png"
            if self.plot_rolling_returns(returns, save_path=ret_path):
                result['rolling_returns'] = ret_path

        # 3. 归因图
        if attribution_data:
            if 'brinson_attribution' in attribution_data:
                sector_path = f"{output_dir}/sector_attribution.png"
                if self.plot_sector_attribution(
                    attribution_data['brinson_attribution'].get('details', {}),
                    save_path=sector_path
                ):
                    result['sector_attribution'] = sector_path

            if 'factor_attribution' in attribution_data:
                factor_path = f"{output_dir}/factor_attribution.png"
                factor_data = {
                    'Market Beta': attribution_data['factor_attribution'].get('beta', 0) * 10,
                    'Alpha': attribution_data['factor_attribution'].get('alpha', 0)
                }
                if self.plot_factor_attribution(factor_data, save_path=factor_path):
                    result['factor_attribution'] = factor_path

        return result


# ============================================================
# 第五部分：组合压力测试
# ============================================================

@dataclass
class StressTestResult:
    """压力测试结果"""
    scenario_name: str
    scenario_type: str  # historical / hypothetical
    initial_value: float
    stressed_value: float
    loss_pct: float
    max_drawdown_pct: float
    recovery_days: int
    VaR_95: float
    CVaR_95: float
    recommendations: List[str]


class PortfolioStressTester:
    """
    组合压力测试

    功能:
    1. 历史情景测试 (2008金融危机, 2020新冠, 2015股灾等)
    2. 假设情景测试 (市场崩盘, 板块轮动等)
    3. 因子敏感度分析
    4. 风险指标计算 (VaR, CVaR)
    """

    # 历史情景定义 (日收益率)
    HISTORICAL_SCENARIOS = {
        '2008_financial_crisis': {
            'name': '2008金融危机',
            'period': '2008-09-01 to 2009-03-01',
            'description': '雷曼兄弟倒闭后的全球金融危机',
            'shock': {
                '全市场': -0.08,
                '金融': -0.12,
                '房地产': -0.10,
                '消费': -0.06,
                '科技': -0.07
            }
        },
        '2020_covid_crash': {
            'name': '2020新冠暴跌',
            'period': '2020-02-20 to 2020-03-23',
            'description': 'COVID-19引起的全球股市暴跌',
            'shock': {
                '全市场': -0.06,
                '旅游': -0.12,
                '航空': -0.15,
                '消费': -0.08,
                '科技': -0.04,
                '医疗': 0.02
            }
        },
        '2015_stock_crash': {
            'name': '2015股灾',
            'period': '2015-06-01 to 2015-08-01',
            'description': 'A股去杠杆引发的股灾',
            'shock': {
                '全市场': -0.09,
                '创业板': -0.15,
                '中小板': -0.12,
                '主板': -0.06
            }
        },
        '2018_trade_war': {
            'name': '2018贸易战',
            'period': '2018-06-01 to 2018-12-01',
            'description': '中美贸易战升级',
            'shock': {
                '全市场': -0.03,
                '科技': -0.06,
                '出口': -0.05,
                '农业': -0.04
            }
        },
        '2022_rate_hike': {
            'name': '2022加息冲击',
            'period': '2022-01-01 to 2022-10-01',
            'description': '美联储激进加息',
            'shock': {
                '全市场': -0.025,
                '债券': -0.04,
                '房地产': -0.05,
                '科技成长': -0.04
            }
        }
    }

    # 假设情景定义
    HYPOTHETICAL_SCENARIOS = {
        'market_crash_30': {
            'name': '市场暴跌30%',
            'description': '模拟市场整体下跌30%',
            'shock': {'全市场': -0.30}
        },
        'sector_rotation': {
            'name': '板块轮动',
            'description': '从成长股轮动到价值股',
            'shock': {
                '科技成长': -0.15,
                '消费成长': -0.10,
                '金融价值': 0.05,
                '能源': 0.08
            }
        },
        'liquidity_crisis': {
            'name': '流动性危机',
            'description': '模拟流动性枯竭，所有资产下跌',
            'shock': {
                '全市场': -0.15,
                '债券': -0.05,
                '黄金': 0.05,
                '现金': 0.0
            }
        },
        'black_swan': {
            'name': '黑天鹅事件',
            'description': '极端小概率事件',
            'shock': {'全市场': -0.20}
        },
        'inflation_spike': {
            'name': '通胀飙升',
            'description': '模拟通胀失控',
            'shock': {
                '全市场': -0.10,
                '债券': -0.15,
                '黄金': 0.10,
                '消费': -0.08
            }
        }
    }

    def __init__(self, confidence_level: float = 0.95):
        self.confidence_level = confidence_level

    def run_historical_stress_test(
        self,
        portfolio_weights: Dict[str, float],
        sector_map: Dict[str, str],
        initial_value: float
    ) -> List[StressTestResult]:
        """运行历史情景压力测试"""
        results = []

        for scenario_id, scenario in self.HISTORICAL_SCENARIOS.items():
            result = self._run_single_scenario(
                scenario_id,
                scenario,
                portfolio_weights,
                sector_map,
                initial_value,
                'historical'
            )
            results.append(result)

        return results

    def run_hypothetical_stress_test(
        self,
        portfolio_weights: Dict[str, float],
        sector_map: Dict[str, str],
        initial_value: float
    ) -> List[StressTestResult]:
        """运行假设情景压力测试"""
        results = []

        for scenario_id, scenario in self.HYPOTHETICAL_SCENARIOS.items():
            result = self._run_single_scenario(
                scenario_id,
                scenario,
                portfolio_weights,
                sector_map,
                initial_value,
                'hypothetical'
            )
            results.append(result)

        return results

    def _run_single_scenario(
        self,
        scenario_id: str,
        scenario: Dict,
        portfolio_weights: Dict[str, float],
        sector_map: Dict[str, str],
        initial_value: float,
        scenario_type: str
    ) -> StressTestResult:
        """运行单个压力测试情景"""

        # 计算情景损失
        total_loss = 0.0
        sector_shocks = scenario.get('shock', {})

        for code, weight in portfolio_weights.items():
            sector = sector_map.get(code, '全市场')

            # 获取该板块的冲击 (如果特定板块没有，则用全市场)
            shock = sector_shocks.get(sector, sector_shocks.get('全市场', -0.05))

            # 该持仓的损失
            loss = weight * shock
            total_loss += loss

        # 计算压力后的价值
        stressed_value = initial_value * (1 + total_loss)
        loss_pct = -total_loss  # 转为正数表示损失

        # 计算 VaR 和 CVaR (简化版)
        # 假设日收益率服从正态分布
        if loss_pct > 0:
            z_score = 1.645  # 95% confidence
            VaR_95 = loss_pct
            CVaR_95 = VaR_95 * 1.2  # 简化假设
        else:
            VaR_95 = 0
            CVaR_95 = 0

        # 估算恢复天数 (假设日收益0.03%)
        recovery_days = 0
        if loss_pct > 0:
            daily_recovery = 0.0003
            recovery_days = int(loss_pct / daily_recovery)

        # 生成建议
        recommendations = self._generate_recommendations(scenario, loss_pct, portfolio_weights)

        return StressTestResult(
            scenario_name=scenario['name'],
            scenario_type=scenario_type,
            initial_value=initial_value,
            stressed_value=stressed_value,
            loss_pct=loss_pct,
            max_drawdown_pct=loss_pct,
            recovery_days=recovery_days,
            VaR_95=VaR_95,
            CVaR_95=CVaR_95,
            recommendations=recommendations
        )

    def _generate_recommendations(
        self,
        scenario: Dict,
        loss_pct: float,
        portfolio_weights: Dict[str, float]
    ) -> List[str]:
        """生成压力测试建议"""
        recommendations = []

        if loss_pct > 0.15:
            recommendations.append("⚠️ 损失超过15%，建议大幅减仓并提高现金比例")
            recommendations.append("⚠️ 考虑启动对冲策略，如买入看跌期权")

        if loss_pct > 0.10:
            recommendations.append("⚠️ 损失超过10%，建议适当降低仓位")

        # 基于情景类型的建议
        scenario_name = scenario.get('name', '')

        if '金融' in scenario_name or '危机' in scenario_name:
            recommendations.append("📉 金融危机情景: 建议增加黄金和债券配置")

        if '新冠' in scenario_name or '疫情' in scenario_name:
            recommendations.append("🏥 疫情情景: 医疗和必需消费有防御性")

        if '通胀' in scenario_name:
            recommendations.append("💰 通胀情景: 考虑配置抗通胀资产如黄金、TIPS")

        # 基于持仓集中度
        max_weight = max(portfolio_weights.values()) if portfolio_weights else 0
        if max_weight > 0.30:
            recommendations.append(f"⚠️ 单只持仓{max_weight:.0%}过高，建议分散")

        if not recommendations:
            recommendations.append("✅ 组合抗压能力良好，维持当前配置")

        return recommendations

    def run_factor_sensitivity(
        self,
        portfolio_weights: Dict[str, float],
        factor_betas: Dict[str, float],
        factor_shocks: Dict[str, float]
    ) -> Dict[str, float]:
        """
        因子敏感度分析

        factor_betas: {factor_name: beta}
        factor_shocks: {factor_name: shock_pct}
        """
        results = {}

        for factor, beta in factor_betas.items():
            shock = factor_shocks.get(factor, 0)
            impact = beta * shock
            results[factor] = round(impact * 100, 2)

        return results

    def calculate_var_cvar(
        self,
        returns: pd.Series,
        initial_value: float,
        confidence_level: float = 0.95,
        time_horizon: int = 1
    ) -> Dict[str, float]:
        """
        计算 VaR 和 CVaR

        使用历史模拟法
        """
        if len(returns) < 30:
            return {'VaR': 0, 'CVaR': 0, 'error': '数据不足'}

        # 计算时间调整
        scaling = np.sqrt(time_horizon)

        # VaR
        var_quantile = 1 - confidence_level
        VaR = -returns.quantile(var_quantile) * initial_value * scaling

        # CVaR (Expected Shortfall)
        var_threshold = returns.quantile(var_quantile)
        cvar = -returns[returns <= var_threshold].mean() * initial_value * scaling

        return {
            'VaR': round(VaR, 2),
            'CVaR': round(cvar, 2),
            'VaR_pct': round(VaR / initial_value * 100, 2),
            'CVaR_pct': round(cvar / initial_value * 100, 2)
        }

    def generate_stress_report(
        self,
        portfolio_weights: Dict[str, float],
        sector_map: Dict[str, str],
        initial_value: float,
        returns: pd.Series = None
    ) -> Dict:
        """生成完整的压力测试报告"""

        # 运行所有测试
        historical_results = self.run_historical_stress_test(
            portfolio_weights, sector_map, initial_value
        )
        hypothetical_results = self.run_hypothetical_stress_test(
            portfolio_weights, sector_map, initial_value
        )

        # 找出最坏情景
        all_results = historical_results + hypothetical_results
        worst_result = max(all_results, key=lambda x: x.loss_pct)

        # 计算 VaR/CVaR
        var_result = {}
        if returns is not None and not returns.empty:
            var_result = self.calculate_var_cvar(returns, initial_value)

        # 汇总结果
        summary = {
            'worst_scenario': {
                'name': worst_result.scenario_name,
                'loss_pct': round(worst_result.loss_pct * 100, 2),
                'stressed_value': round(worst_result.stressed_value, 2)
            },
            'var_95': var_result.get('VaR', 0),
            'cvar_95': var_result.get('CVaR', 0),
            'historical_avg_loss': round(
                np.mean([r.loss_pct for r in historical_results]) * 100, 2
            ),
            'hypothetical_avg_loss': round(
                np.mean([r.loss_pct for r in hypothetical_results]) * 100, 2
            )
        }

        return {
            'summary': summary,
            'historical_results': [
                {
                    'scenario': r.scenario_name,
                    'loss_pct': round(r.loss_pct * 100, 2),
                    'stressed_value': round(r.stressed_value, 2),
                    'recovery_days': r.recovery_days,
                    'recommendations': r.recommendations
                }
                for r in historical_results
            ],
            'hypothetical_results': [
                {
                    'scenario': r.scenario_name,
                    'loss_pct': round(r.loss_pct * 100, 2),
                    'stressed_value': round(r.stressed_value, 2),
                    'recovery_days': r.recovery_days,
                    'recommendations': r.recommendations
                }
                for r in hypothetical_results
            ]
        }


# ============================================================
# 整合接口：Phase5Manager
# ============================================================

class Phase5Manager:
    """
    Phase 5 增强模块整合管理器

    提供统一的接口访问所有 Phase 5 功能
    """

    def __init__(self, initial_cash: float = 100000):
        self.initial_cash = initial_cash

        # 初始化各个组件
        self.stop_loss = DynamicStopLoss()
        self.leverage_manager = DynamicLeverageManager()
        self.portfolio_optimizer = PortfolioOptimizer()
        self.drawdown_monitor = RollingDrawdownMonitor()
        self.visualizer = PerformanceVisualizer()
        self.stress_tester = PortfolioStressTester()

    def check_dynamic_stop_loss(
        self,
        code: str,
        entry_price: float,
        current_price: float,
        atr: float = None,
        volatility: float = None,
        high_price: float = None
    ) -> Tuple[bool, str, Dict]:
        """检查是否触发止损"""
        should_stop, reason = self.stop_loss.should_stop(
            code, entry_price, current_price, atr, volatility, high_price
        )
        stop_info = self.stop_loss.calculate_stop_loss(
            code, entry_price, current_price, atr, volatility, high_price
        )
        return should_stop, reason, stop_info

    def get_leverage_recommendation(
        self,
        current_volatility: float,
        total_assets: float,
        price: float
    ) -> Dict:
        """获取杠杆建议"""
        leverage = self.leverage_manager.calculate_leverage(current_volatility)
        shares = self.leverage_manager.get_recommended_position_size(
            total_assets, price, current_volatility
        )

        return {
            'recommended_leverage': round(leverage, 3),
            'recommended_shares': shares,
            'leverage_info': self.leverage_manager.get_leverage_info()
        }

    def optimize_portfolio(
        self,
        method: str,
        expected_returns: Dict[str, float],
        cov_matrix: pd.DataFrame,
        constraints: Dict[str, Tuple[float, float]] = None
    ) -> Dict:
        """
        组合优化

        method: 'mean_variance' / 'risk_parity' / 'min_variance' / 'max_sharpe'
        """
        if method == 'mean_variance':
            weights = self.portfolio_optimizer.optimize_mean_variance(
                expected_returns, cov_matrix, weight_constraints=constraints
            )
        elif method == 'risk_parity':
            weights = self.portfolio_optimizer.optimize_risk_parity(
                cov_matrix, weight_constraints=constraints
            )
        elif method == 'min_variance':
            weights = self.portfolio_optimizer.optimize_minimum_variance(
                cov_matrix, weight_constraints=constraints
            )
        elif method == 'max_sharpe':
            weights = self.portfolio_optimizer.optimize_maximum_sharpe(
                expected_returns, cov_matrix, weight_constraints=constraints
            )
        else:
            return {'error': f'Unknown method: {method}'}

        metrics = self.portfolio_optimizer.calculate_portfolio_metrics(
            weights, expected_returns, cov_matrix
        )

        return {
            'weights': weights,
            'metrics': metrics
        }

    def update_drawdown(self, date: str, value: float):
        """更新回撤监控"""
        self.drawdown_monitor.add_value(date, value)

    def get_drawdown_warning(self) -> DrawdownWarning:
        """获取回撤预警"""
        return self.drawdown_monitor.get_warning_level()

    def run_stress_test(
        self,
        portfolio_weights: Dict[str, float],
        sector_map: Dict[str, str],
        returns: pd.Series = None
    ) -> Dict:
        """运行完整压力测试"""
        return self.stress_tester.generate_stress_report(
            portfolio_weights,
            sector_map,
            self.initial_cash,
            returns
        )

    def visualize_performance(
        self,
        portfolio_values: List[float],
        benchmark_values: List[float],
        dates: List[str],
        attribution_data: Dict = None,
        output_dir: str = None
    ) -> Dict[str, str]:
        """生成可视化图表"""
        return self.visualizer.generate_performance_dashboard(
            portfolio_values,
            benchmark_values,
            dates,
            attribution_data,
            output_dir
        )


# ============================================================
# Demo
# ============================================================

def demo():
    """演示 Phase 5 增强功能"""
    print("=" * 70)
    print("Phase 5 增强模块演示 - 风控与绩效优化")
    print("=" * 70)

    # 初始化管理器
    manager = Phase5Manager(initial_cash=1000000)

    # ========== 1. 动态止损演示 ==========
    print("\n[1] 动态止损演示")
    print("-" * 50)

    # 模拟持仓
    code = '600519'
    entry_price = 1800.0
    current_price = 1700.0
    atr = 30.0

    should_stop, reason, stop_info = manager.check_dynamic_stop_loss(
        code, entry_price, current_price, atr=atr
    )

    print(f"  股票: {code}")
    print(f"  入场价: {entry_price:.2f}")
    print(f"  当前价: {current_price:.2f}")
    print(f"  ATR: {atr:.2f}")
    print(f"  止损价: {stop_info['stop_price']:.2f} ({stop_info['reason']})")
    print(f"  是否止损: {'是' if should_stop else '否'}")
    if should_stop:
        print(f"  原因: {reason}")

    # ========== 2. 动态杠杆演示 ==========
    print("\n[2] 动态杠杆演示")
    print("-" * 50)

    # 高波动环境
    high_vol = 0.03
    low_vol = 0.01

    high_vol_leverage = manager.get_leverage_recommendation(
        high_vol, 1000000, 1800
    )
    low_vol_leverage = manager.get_leverage_recommendation(
        low_vol, 1000000, 1800
    )

    print(f"  高波动环境 (3%):")
    print(f"    推荐杠杆: {high_vol_leverage['recommended_leverage']:.2f}x")
    print(f"    推荐股数: {high_vol_leverage['recommended_shares']}")

    print(f"  低波动环境 (1%):")
    print(f"    推荐杠杆: {low_vol_leverage['recommended_leverage']:.2f}x")
    print(f"    推荐股数: {low_vol_leverage['recommended_shares']}")

    # ========== 3. 组合优化演示 ==========
    print("\n[3] 组合优化演示")
    print("-" * 50)

    # 模拟数据
    assets = ['600519', '000858', '601318', '000333', '600036']
    expected_returns = {
        '600519': 0.15,
        '000858': 0.12,
        '601318': 0.10,
        '000333': 0.14,
        '600036': 0.08
    }

    # 生成协方差矩阵 (模拟)
    np.random.seed(42)
    n = len(assets)
    base_vol = 0.02
    corr_matrix = np.eye(n) * 0.3 + np.eye(n) * 0.7
    vols = np.array([0.02, 0.025, 0.018, 0.022, 0.015])
    cov_matrix = np.outer(vols, vols) * corr_matrix
    cov_df = pd.DataFrame(cov_matrix, index=assets, columns=assets)

    # 风险平价优化
    rp_result = manager.optimize_portfolio(
        'risk_parity', expected_returns, cov_df
    )
    print("  风险平价优化结果:")
    for code, weight in sorted(rp_result['weights'].items(), key=lambda x: -x[1]):
        print(f"    {code}: {weight:.2%}")
    print(f"    预期收益: {rp_result['metrics']['expected_return']:.2f}%")
    print(f"    波动率: {rp_result['metrics']['volatility']:.2f}%")

    # ========== 4. 滚动回撤监控演示 ==========
    print("\n[4] 滚动回撤监控演示")
    print("-" * 50)

    # 模拟资产价值历史
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=100)
    values = [1000000]

    for i in range(1, 100):
        # 模拟涨跌
        change = np.random.normal(0.001, 0.02)
        if i > 60:  # 从第60天开始下跌
            change -= 0.005
        new_value = values[-1] * (1 + change)
        values.append(new_value)

    # 添加到监控
    for date, value in zip(dates, values):
        manager.update_drawdown(date.strftime('%Y-%m-%d'), value)

    # 获取预警
    warning = manager.get_drawdown_warning()
    stats = manager.drawdown_monitor.get_drawdown_statistics()

    print(f"  当前状态: {warning.warning_level}")
    print(f"  当前回撤: {stats['current_drawdown']:.2f}%")
    print(f"  最大回撤: {stats['max_drawdown']:.2f}%")
    print(f"  消息: {warning.message}")
    if stats['recovery_estimate_days']:
        print(f"  预估恢复天数: {stats['recovery_estimate_days']}")

    # ========== 5. 压力测试演示 ==========
    print("\n[5] 压力测试演示")
    print("-" * 50)

    # 模拟持仓
    portfolio_weights = {
        '600519': 0.20,
        '000858': 0.15,
        '601318': 0.25,
        '000333': 0.20,
        '600036': 0.20
    }

    sector_map = {
        '600519': '白酒',
        '000858': '白酒',
        '601318': '金融',
        '000333': '家电',
        '600036': '银行'
    }

    stress_report = manager.run_stress_test(portfolio_weights, sector_map)

    print(f"  最坏情景: {stress_report['summary']['worst_scenario']['name']}")
    print(f"  最坏损失: {stress_report['summary']['worst_scenario']['loss_pct']:.1f}%")
    print(f"  历史情景平均损失: {stress_report['summary']['historical_avg_loss']:.1f}%")
    print(f"  假设情景平均损失: {stress_report['summary']['hypothetical_avg_loss']:.1f}%")

    print("\n  历史情景结果:")
    for r in stress_report['historical_results']:
        print(f"    {r['scenario']}: 损失 {r['loss_pct']:.1f}%, 恢复 {r['recovery_days']}天")

    print("\n  假设情景结果:")
    for r in stress_report['hypothetical_results']:
        print(f"    {r['scenario']}: 损失 {r['loss_pct']:.1f}%, 恢复 {r['recovery_days']}天")

    print("\n" + "=" * 70)
    print("Phase 5 演示完成")
    print("=" * 70)


if __name__ == '__main__':
    demo()