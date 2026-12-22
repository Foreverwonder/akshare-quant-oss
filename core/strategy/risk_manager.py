"""
Risk Manager
============
基础风控管理器：止损、止盈、仓位管理
支持: 固定止损、移动止损、时间止损、固定仓位、风险仓位

新增 (P6-20 审计修复):
- 连续止损冻结机制 (consecutive_stop_loss_freeze)
- 单日最大亏损限制 (max_daily_loss_pct)
- 可配置风控参数
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple


class TradingRiskManager:
    """
    交易级风控管理器 - 包含止损、止盈、仓位管理
    支持: 固定止损、移动止损、时间止损、固定仓位、风险仓位
    职责: 单只股票的止损/止盈判断、仓位计算、连续止损冻结、单日亏损限制
    """

    def __init__(
        self,
        stop_loss_pct: float = 0.07,
        take_profit_pct: float = 0.15,
        trailing_stop_pct: float = 0.05,
        max_position_pct: float = 0.20,
        max_total_position_pct: float = 0.80,
        position_sizing: str = 'fixed',
        risk_per_trade_pct: float = 0.02,
        drawdown_sizer=None,
        # --- P6-20 新增参数 ---
        max_consecutive_losses: int = 5,
        freeze_after_consecutive: int = 5,
        freeze_duration_minutes: int = 30,
        max_daily_loss_pct: float = 0.05,
        enable_consecutive_freeze: bool = True,
        enable_daily_loss_limit: bool = True,
    ):
        self.drawdown_sizer = drawdown_sizer
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.trailing_stop_pct = trailing_stop_pct
        self.max_position_pct = max_position_pct
        self.max_total_position_pct = max_total_position_pct
        self.position_sizing = position_sizing
        self.risk_per_trade_pct = risk_per_trade_pct
        self.positions: Dict[str, Dict] = {}

        # --- P6-20 连续止损冻结机制 ---
        self.max_consecutive_losses = max_consecutive_losses
        self.freeze_after_consecutive = freeze_after_consecutive
        self.freeze_duration_minutes = freeze_duration_minutes
        self.enable_consecutive_freeze = enable_consecutive_freeze

        # --- P6-20 单日最大亏损限制 ---
        self.max_daily_loss_pct = max_daily_loss_pct
        self.enable_daily_loss_limit = enable_daily_loss_limit

        # --- 运行时状态 ---
        self.consecutive_losses: int = 0           # 连续止损次数
        self.freeze_until: Optional[datetime] = None  # 冻结截止时间
        self.daily_pnl: float = 0.0                 # 当日累计盈亏
        self.current_trade_date: Optional[str] = None  # 当前交易日

    # ============================================================
    #  P6-20: 连续止损冻结机制
    # ============================================================

    def record_stop_loss(self, code: str, trade_date: str = None):
        """
        记录止损事件，更新连续止损计数和当日亏损。
        当连续止损次数达到阈值时，触发交易冻结。
        """
        self.consecutive_losses += 1
        self._reset_daily_pnl_if_new_day(trade_date or self._today())

        if self.enable_consecutive_freeze and self.consecutive_losses >= self.freeze_after_consecutive:
            self.freeze_until = datetime.now() + timedelta(minutes=self.freeze_duration_minutes)

    def record_profit(self, trade_date: str = None):
        """记录盈利事件，重置连续止损计数。"""
        self.consecutive_losses = 0
        self._reset_daily_pnl_if_new_day(trade_date or self._today())

    def is_frozen(self) -> bool:
        """检查当前是否处于冻结状态。"""
        if not self.enable_consecutive_freeze:
            return False
        if self.freeze_until is None:
            return False
        return datetime.now() < self.freeze_until

    def unfreeze(self):
        """手动解冻。"""
        self.freeze_until = None

    def reset_consecutive_losses(self):
        """重置连续止损计数（例如每日开盘时）。"""
        self.consecutive_losses = 0

    def get_freeze_remaining_minutes(self) -> Optional[float]:
        """获取冻结剩余分钟数。"""
        if self.freeze_until is None:
            return None
        remaining = (self.freeze_until - datetime.now()).total_seconds() / 60
        return max(0.0, remaining)

    # ============================================================
    #  P6-20: 单日最大亏损限制
    # ============================================================

    def update_daily_pnl(self, pnl: float, trade_date: str = None):
        """更新当日累计盈亏，如果达到日亏损上限则触发冻结。"""
        self._reset_daily_pnl_if_new_day(trade_date or self._today())
        self.daily_pnl += pnl

    def is_daily_loss_exceeded(self) -> bool:
        """检查当日亏损是否超过限制。"""
        if not self.enable_daily_loss_limit:
            return False
        return self.daily_pnl < 0 and abs(self.daily_pnl) >= self.max_daily_loss_pct

    def get_daily_loss_remaining(self) -> float:
        """获取当日还可承受的亏损比例。"""
        if self.daily_pnl >= 0:
            return self.max_daily_loss_pct
        return max(0.0, self.max_daily_loss_pct - abs(self.daily_pnl))

    def reset_daily(self, trade_date: str = None):
        """每日开盘重置（由外部调用）。"""
        self.daily_pnl = 0.0
        self.current_trade_date = trade_date or self._today()
        self.consecutive_losses = 0
        self.freeze_until = None

    # ============================================================
    #  内部辅助方法
    # ============================================================

    def _today(self) -> str:
        return datetime.now().strftime('%Y-%m-%d')

    def _reset_daily_pnl_if_new_day(self, trade_date: str):
        """如果日期变了，重置当日统计。"""
        if self.current_trade_date != trade_date:
            self.daily_pnl = 0.0
            self.current_trade_date = trade_date

    def calculate_position_size(
        self,
        cash: float,
        price: float,
        volatility: float = 0.02,
        historical_win_rate: float = 0.5
    ) -> int:
        if self.position_sizing == 'fixed':
            target_value = cash * self.max_position_pct
        elif self.position_sizing == 'risk_based':
            risk_amount = cash * self.risk_per_trade_pct
            stop_distance = price * self.stop_loss_pct
            if stop_distance > 0:
                shares = int(risk_amount / stop_distance / 100) * 100
            else:
                shares = int(cash * self.max_position_pct / price / 100) * 100
            return max(shares, 0)
        elif self.position_sizing == 'kelly':
            if historical_win_rate >= 0.5:
                win_loss_ratio = 1.5
                kelly_pct = (historical_win_rate * win_loss_ratio - (1 - historical_win_rate)) / win_loss_ratio
                kelly_pct = max(0.01, min(kelly_pct, 0.25))
                target_value = cash * kelly_pct
            else:
                target_value = cash * self.max_position_pct
        else:
            target_value = cash * self.max_position_pct

        shares = int(target_value / price / 100) * 100
        return max(shares, 0)

    def check_stop_loss(self, code: str, current_price: float) -> bool:
        if code not in self.positions:
            return False
        pos = self.positions[code]
        stop_price = pos['entry_price'] * (1 - self.stop_loss_pct)
        return current_price <= stop_price

    def check_take_profit(self, code: str, current_price: float) -> bool:
        if code not in self.positions:
            return False
        pos = self.positions[code]
        target_price = pos['entry_price'] * (1 + self.take_profit_pct)
        return current_price >= target_price

    def check_trailing_stop(self, code: str, current_price: float) -> bool:
        if code not in self.positions:
            return False
        pos = self.positions[code]
        peak_price = pos.get('peak_price', pos['entry_price'])
        trailing_stop_price = peak_price * (1 - self.trailing_stop_pct)
        if current_price > peak_price:
            self.positions[code]['peak_price'] = current_price
        if current_price <= trailing_stop_price and current_price > pos['entry_price']:
            return True
        return False

    def open_position(self, code: str, entry_price: float, shares: int, date: str = None):
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')
        self.positions[code] = {
            'entry_price': entry_price,
            'shares': shares,
            'peak_price': entry_price,
            'date': date
        }

    def close_position(self, code: str, exit_price: float = None,
                        trade_date: str = None) -> Optional[Dict]:
        """
        平仓并记录风控相关统计。

        Args:
            code: 股票代码
            exit_price: 平仓价格（可选，用于计算盈亏）
            trade_date: 交易日期
        """
        if code not in self.positions:
            return None
        pos = self.positions[code]
        entry_price = pos['entry_price']
        shares = pos['shares']
        date = pos.get('date', trade_date or self._today()) if trade_date is None else trade_date

        result = dict(pos)

        # 计算已实现盈亏比例
        if exit_price is not None and entry_price > 0:
            pnl_pct = (exit_price - entry_price) / entry_price
            result['pnl_pct'] = pnl_pct
            result['pnl_amount'] = pnl_pct * entry_price * shares

            # 更新当日盈亏
            self.update_daily_pnl(pnl_pct, date)

            # 亏损交易记录连续止损
            if pnl_pct < 0:
                self.record_stop_loss(code, date)
                result['is_stop_loss'] = True
            else:
                self.record_profit(date)
                result['is_stop_loss'] = False

        del self.positions[code]
        return result

    def update_positions(self, prices: Dict[str, float]) -> Dict[str, str]:
        signals = {}
        for code, pos in list(self.positions.items()):
            if code not in prices:
                continue
            current_price = prices[code]
            if self.check_trailing_stop(code, current_price):
                signals[code] = 'trailing_stop'
            elif self.check_take_profit(code, current_price):
                signals[code] = 'take_profit'
            elif self.check_stop_loss(code, current_price):
                signals[code] = 'stop_loss'
            else:
                signals[code] = 'hold'
            if current_price > pos['peak_price']:
                self.positions[code]['peak_price'] = current_price
        return signals

    def get_position_info(self, code: str) -> Optional[Dict]:
        return self.positions.get(code)

    def get_total_exposure(
        self,
        prices: Dict[str, float],
        total_assets: float
    ) -> float:
        total_market_value = 0.0
        for code, pos in self.positions.items():
            if code in prices:
                total_market_value += pos['shares'] * prices[code]
        if total_assets <= 0:
            return 0.0
        return total_market_value / total_assets

    def can_open_position(
        self,
        code: str, shares: int, price: float,
        cash: float, prices: Dict[str, float], total_assets: float
    ) -> Tuple[bool, str]:
        # --- P6-20: 先检查冻结状态 ---
        if self.is_frozen():
            remaining = self.get_freeze_remaining_minutes()
            return False, f"连续止损冻结中，剩余约{remaining:.0f}分钟"

        # --- P6-20: 检查当日亏损是否超过限制 ---
        if self.is_daily_loss_exceeded():
            return False, f"当日亏损{abs(self.daily_pnl)*100:.1f}%超过限制{self.max_daily_loss_pct*100:.1f}%，交易暂停"

        if code in self.positions:
            return False, "已有持仓"
        cost = shares * price
        if cost > cash:
            return False, "资金不足"
        position_value = shares * price
        if total_assets > 0:
            position_pct = position_value / total_assets
            if position_pct > self.max_position_pct:
                return False, f"单只仓位超过{self.max_position_pct*100}%限制"
        current_exposure = self.get_total_exposure(prices, total_assets)
        new_exposure = (position_value + sum(
            pos['shares'] * prices.get(code, 0)
            for code, pos in self.positions.items()
        )) / total_assets if total_assets > 0 else 0
        if new_exposure > self.max_total_position_pct:
            return False, f"总仓位超过{self.max_total_position_pct*100}%限制"
        return True, "可以开仓"


# ── 向后兼容别名 ──
# core/strategy/risk_manager.py 中的 RiskManager 已重命名为 TradingRiskManager
# 以区分于 core/risk/manager.py 中的 StrategyRiskManager
# 旧代码仍可使用 RiskManager，会自动指向 TradingRiskManager
RiskManager = TradingRiskManager
