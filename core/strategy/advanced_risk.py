"""
Advanced Risk Manager
=====================
高级风控管理器：ATR/波动率止损、分批止盈、多模式移动止损

命名约定 (P7-23): 统一使用 _pct 后缀（与 risk_manager.py 一致）
旧名 _percent 仍支持（向后兼容），但调用时会发出 DeprecationWarning
"""

import warnings
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ────────────────────────────────────────────────────────────────
#  P7-23: 统一命名约定
#  标准名: _pct，兼容别名: _percent (废弃)
# ────────────────────────────────────────────────────────────────
_DEPRECATED_PARAMS = {
    'stop_loss_percent': 'stop_loss_pct',
    'take_profit_percent': 'take_profit_pct',
    'trailing_stop_percent': 'trailing_stop_pct',
}


def _resolve_pct_param(kwargs: dict, old_name: str, new_name: str,
                       default: float, stacklevel: int = 3) -> float:
    """解析百分比参数，优先使用新名，兼容旧名并发出警告。"""
    new_val = kwargs.get(new_name)
    old_val = kwargs.get(old_name)

    if old_val is not None:
        warnings.warn(
            f"参数 '{old_name}' 已废弃，请使用 '{new_name}'。"
            f"将在未来版本中移除。",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
        if new_val is None:
            return old_val
        # 二者都传了，以新名为准，但也警告旧名被忽略
        warnings.warn(
            f"同时传入了 '{old_name}' 和 '{new_name}'，以 '{new_name}' 为准。",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
        return new_val

    return new_val if new_val is not None else default


class AdvancedRiskManager:
    """
    高级风控管理器
    ATR止损、波动率止损、时间止损、分批止盈、多模式移动止损、回撤控制仓位、相关性风险管理
    """

    def __init__(
        self,
        stop_loss_type: str = 'percent',
        stop_loss_pct: float = None,
        stop_loss_atr_multiplier: float = 2.0,
        stop_loss_volatility_multiplier: float = 2.0,
        take_profit_type: str = 'percent',
        take_profit_pct: float = None,
        trailing_stop_type: str = 'percent',
        trailing_stop_pct: float = None,
        trailing_stop_atr_multiplier: float = 1.5,
        time_stop_days: int = 30,
        partial_take_profit_levels: List[Dict] = None,
        max_drawdown_pct: float = 0.15,
        drawdown_position_reduction: float = 0.5,
        max_position_pct: float = 0.20,
        max_total_position_pct: float = 0.80,
        max_correlation: float = 0.7,
        # ── 向后兼容参数 (P7-23 废弃) ──
        stop_loss_percent: float = None,
        take_profit_percent: float = None,
        trailing_stop_percent: float = None,
    ):
        # ── P7-23: 解析 pct 参数（兼容旧名）──
        self.stop_loss_pct = _resolve_pct_param(
            locals(), 'stop_loss_percent', 'stop_loss_pct', 0.07)
        self.take_profit_pct = _resolve_pct_param(
            locals(), 'take_profit_percent', 'take_profit_pct', 0.15)
        self.trailing_stop_pct = _resolve_pct_param(
            locals(), 'trailing_stop_percent', 'trailing_stop_pct', 0.05)

        # ── P7-23: 向后兼容别名（读取旧名也返回对应值）──
        self._compat_aliases_installed = False

        self.stop_loss_type = stop_loss_type
        self.stop_loss_atr_multiplier = stop_loss_atr_multiplier
        self.stop_loss_volatility_multiplier = stop_loss_volatility_multiplier
        self.take_profit_type = take_profit_type
        self.trailing_stop_type = trailing_stop_type
        self.trailing_stop_atr_multiplier = trailing_stop_atr_multiplier
        self.time_stop_days = time_stop_days
        self.partial_take_profit_levels = partial_take_profit_levels or [
            {'pct': 0.10, 'ratio': 0.30},
            {'pct': 0.20, 'ratio': 0.30},
            {'pct': 0.30, 'ratio': 0.40},
        ]
        self.max_drawdown_pct = max_drawdown_pct
        self.drawdown_position_reduction = drawdown_position_reduction
        self.max_position_pct = max_position_pct
        self.max_total_position_pct = max_total_position_pct
        self.max_correlation = max_correlation
        self.positions: Dict[str, Dict] = {}

    # ── P7-23: 动态属性别名（读取旧名时不报错，但发警告）──
    def __getattribute__(self, name: str):
        # 先尝试正常获取
        try:
            return object.__getattribute__(self, name)
        except AttributeError:
            pass
        # 检查是否是废弃别名
        _alias_map = {
            'stop_loss_percent': 'stop_loss_pct',
            'take_profit_percent': 'take_profit_pct',
            'trailing_stop_percent': 'trailing_stop_pct',
        }
        if name in _alias_map:
            new_name = _alias_map[name]
            if hasattr(self, new_name):
                warnings.warn(
                    f"属性 '{name}' 已废弃，请使用 '{new_name}'。",
                    DeprecationWarning,
                    stacklevel=2,
                )
                return getattr(self, new_name)
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'")

    def calculate_atr(self, high: pd.Series, low: pd.Series,
                      close: pd.Series, period: int = 14) -> float:
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        return atr.iloc[-1] if len(atr) > 0 else 0

    def get_stop_loss_price(self, code: str, entry_price: float,
                            high: pd.Series = None, low: pd.Series = None,
                            close: pd.Series = None) -> float:
        if self.stop_loss_type == 'atr' and high is not None and low is not None and close is not None:
            atr = self.calculate_atr(high, low, close)
            if atr > 0:
                return round(entry_price - self.stop_loss_atr_multiplier * atr, 2)
        elif self.stop_loss_type == 'volatility' and close is not None:
            returns = close.pct_change()
            vol = returns.rolling(20).std().iloc[-1] * np.sqrt(252) if len(returns) > 1 else 0
            if vol > 0:
                return round(entry_price - entry_price * vol * self.stop_loss_volatility_multiplier, 2)
        return round(entry_price * (1 - self.stop_loss_pct), 2)

    def get_take_profit_price(self, code: str, entry_price: float,
                              high: pd.Series = None, low: pd.Series = None,
                              close: pd.Series = None) -> float:
        if self.take_profit_type == 'atr' and high is not None and low is not None and close is not None:
            atr = self.calculate_atr(high, low, close)
            if atr > 0:
                return round(entry_price + 3 * atr, 2)
        return round(entry_price * (1 + self.take_profit_pct), 2)

    def get_trailing_stop_price(self, code: str, current_price: float,
                                high: pd.Series = None, low: pd.Series = None,
                                close: pd.Series = None) -> float:
        if code not in self.positions:
            return 0.0
        pos = self.positions[code]
        peak = pos.get('peak_price', pos['entry_price'])
        if self.trailing_stop_type == 'atr' and high is not None and low is not None and close is not None:
            atr = self.calculate_atr(high, low, close)
            if atr > 0:
                return round(current_price - self.trailing_stop_atr_multiplier * atr, 2)
        return round(peak * (1 - self.trailing_stop_pct), 2)

    def check_partial_take_profit(self, code: str, current_price: float,
                                  entry_price: float) -> Tuple[bool, int, str]:
        if code not in self.positions:
            return False, 0, ""
        pos = self.positions[code]
        profit_pct = (current_price - entry_price) / pos['entry_price']
        executed = pos.get('executed_levels', [])
        for level in self.partial_take_profit_levels:
            level_pct = level['pct']
            if profit_pct >= level_pct and level_pct not in executed:
                sell_shares = int(pos['shares'] * level['ratio'])
                if sell_shares >= 100:
                    pos['executed_levels'] = executed + [level_pct]
                    return True, sell_shares, f"分批止盈: 盈利{profit_pct*100:.1f}%"
        return False, 0, ""

    def check_time_stop(self, code: str, current_date: str = None) -> bool:
        if code not in self.positions:
            return False
        if current_date is None:
            current_date = datetime.now().strftime('%Y-%m-%d')
        entry_date = self.positions[code].get('entry_date', current_date)
        try:
            entry_dt = datetime.strptime(entry_date, '%Y-%m-%d')
            current_dt = datetime.strptime(current_date, '%Y-%m-%d')
            return (current_dt - entry_dt).days >= self.time_stop_days
        except Exception:
            return False

    def should_stop_loss(self, code: str, current_price: float,
                         high: pd.Series = None, low: pd.Series = None,
                         close: pd.Series = None) -> bool:
        if code not in self.positions:
            return False
        stop_price = self.get_stop_loss_price(code, self.positions[code]['entry_price'],
                                               high, low, close)
        return current_price <= stop_price

    def should_take_profit(self, code: str, current_price: float,
                           high: pd.Series = None, low: pd.Series = None,
                           close: pd.Series = None) -> bool:
        if code not in self.positions:
            return False
        target = self.get_take_profit_price(code, self.positions[code]['entry_price'],
                                             high, low, close)
        return current_price >= target

    def should_trailing_stop(self, code: str, current_price: float,
                             high: pd.Series = None, low: pd.Series = None,
                             close: pd.Series = None) -> bool:
        if code not in self.positions:
            return False
        ts = self.get_trailing_stop_price(code, current_price, high, low, close)
        return current_price <= ts

    def check_portfolio_drawdown(self, current_assets: float,
                                  peak_assets: float) -> Tuple[bool, str]:
        if peak_assets <= 0:
            return False, ""
        dd = (peak_assets - current_assets) / peak_assets
        if dd >= self.max_drawdown_pct:
            return True, f"组合回撤{dd*100:.1f}%超过限制{self.max_drawdown_pct*100:.1f}%"
        elif dd >= self.max_drawdown_pct * 0.7:
            return True, f"组合回撤预警: {dd*100:.1f}%"
        return False, ""

    def update_correlation(self, code1: str, code2: str, correlation: float):
        key = tuple(sorted([code1, code2]))
        self.positions.setdefault('_corr', {})[key] = correlation

    def check_correlation_risk(self, code: str,
                                existing_positions: List[str]) -> Tuple[bool, str]:
        if not existing_positions or code in existing_positions:
            return True, ""
        corr_dict = self.positions.get('_corr', {})
        for existing in existing_positions:
            key = tuple(sorted([code, existing]))
            corr = corr_dict.get(key, 0.5)
            if abs(corr) >= self.max_correlation:
                return False, f"与{existing}相关性{corr:.2f}超过阈值{self.max_correlation}"
        return True, ""

    def open_position(self, code: str, entry_price: float, shares: int,
                      date: str = None):
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')
        self.positions[code] = {
            'entry_price': entry_price,
            'shares': shares,
            'peak_price': entry_price,
            'entry_date': date,
            'executed_levels': [],
            'cost_basis': shares * entry_price
        }

    def close_position(self, code: str) -> Optional[Dict]:
        return self.positions.pop(code, None)

    def reduce_position(self, code: str, shares: int) -> bool:
        if code not in self.positions:
            return False
        pos = self.positions[code]
        if shares >= pos['shares']:
            del self.positions[code]
        else:
            pos['shares'] -= shares
            pos['cost_basis'] = pos['shares'] * pos['entry_price']
        return True

    def get_position_info(self, code: str) -> Optional[Dict]:
        return self.positions.get(code)

    def get_all_positions(self) -> Dict[str, Dict]:
        return {k: v for k, v in self.positions.items() if k != '_corr'}

    def scan_positions(
        self,
        prices: Dict[str, float],
        high_data: Dict[str, pd.Series] = None,
        low_data: Dict[str, pd.Series] = None,
        close_data: Dict[str, pd.Series] = None,
        current_date: str = None
    ) -> Dict[str, Dict]:
        signals = {}
        for code in list(self.positions.keys()):
            if code not in prices or not isinstance(prices.get(code), (int, float)):
                continue
            current_price = prices[code]
            pos = self.positions[code]
            high = high_data.get(code) if high_data else None
            low = low_data.get(code) if low_data else None
            close = close_data.get(code) if close_data else None

            if self.should_trailing_stop(code, current_price, high, low, close):
                signals[code] = {
                    'action': 'trailing_stop', 'shares': pos['shares'],
                    'price': current_price,
                    'reason': f"触发移动止损: 当前价{current_price:.2f}"
                }
                continue

            triggered, shares, reason = self.check_partial_take_profit(
                code, current_price, pos['entry_price'])
            if triggered and shares > 0:
                signals[code] = {
                    'action': 'partial_take_profit', 'shares': shares,
                    'price': current_price, 'reason': reason
                }
                continue

            if self.should_take_profit(code, current_price, high, low, close):
                signals[code] = {
                    'action': 'take_profit', 'shares': pos['shares'],
                    'price': current_price,
                    'reason': f"触发止盈: 当前价{current_price:.2f}"
                }
                continue

            if self.should_stop_loss(code, current_price, high, low, close):
                signals[code] = {
                    'action': 'stop_loss', 'shares': pos['shares'],
                    'price': current_price,
                    'reason': f"触发止损: 当前价{current_price:.2f}"
                }
                continue

            if self.check_time_stop(code, current_date):
                signals[code] = {
                    'action': 'time_stop', 'shares': pos['shares'],
                    'price': current_price,
                    'reason': f"持仓超过{self.time_stop_days}天"
                }
                continue

        return signals
