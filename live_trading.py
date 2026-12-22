"""
实盘资金管理模块 (Live Trading Capital Management)
支持：
1. 账户资金实时追踪
2. 持仓成本精确管理
3. 盈亏实时计算
4. 资金流水记录
5. 风险预警（仓位/回撤/杠杆）
6. 模拟实盘接口（可扩展到真实券商XTP/CTP接口）
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, date
from enum import Enum
import json
import os

from core.utils.validators import validate_positive, validate_range


class AccountStatus(Enum):
    """账户状态"""
    NORMAL = "normal"
    WARNING = "warning"  # 风险预警
    DANGER = "danger"    # 危险（触发止损线）
    LOCKED = "locked"    # 锁定（禁止交易）


@dataclass
class Position:
    """持仓信息"""
    code: str
    name: str
    shares: int
    avg_cost: float
    current_price: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    today_volume: int
    today_pnl: float
    position_pct: float  # 占总资产比例


@dataclass
class AccountBalance:
    """账户资金"""
    cash: float                    # 可用资金
    frozen_cash: float             # 冻结资金
    market_value: float            # 持仓市值
    total_assets: float            # 总资产 = cash + frozen + market_value
    initial_cash: float            # 初始资金
    total_pnl: float              # 总盈亏
    total_pnl_pct: float          # 总盈亏比例
    today_pnl: float              # 今日盈亏
    available_cash: float          # 可用资金（含预留）
    commission_today: float        # 今日手续费


@dataclass
class RiskAlert:
    """风险警报"""
    level: str           # WARNING / DANGER
    alert_type: str      # position/drawdown/leverage/cash
    message: str
    timestamp: str
    action_required: bool


@dataclass
class CapitalFlow:
    """资金流水"""
    timestamp: str
    flow_type: str       # deposit/withdraw/buy/sell/dividend/fee
    amount: float
    balance_after: float
    remark: str


class LiveCapitalManager:
    """
    实盘资金管理器

    功能：
    - 账户资金实时追踪（可用/冻结/市值）
    - 持仓成本精确管理（含买入均价、摊薄成本）
    - 盈亏实时计算（持仓/当日/累计）
    - 资金流水记录（充值/提现/买卖/分红/手续费）
    - 风险预警（仓位/回撤/杠杆/现金）
    - 账户状态管理（NORMAL/WARNING/DANGER/LOCKED）
    """

    def __init__(
        self,
        initial_cash: float = 100000.0,
        reserved_cash: float = 5000.0,  # 预留资金（防止资金不足）
        max_position_pct: float = 0.80,  # 最大仓位比例
        max_single_position_pct: float = 0.20,  # 单只最大仓位
        max_drawdown_pct: float = 0.15,  # 最大回撤止损线
        max_leverage: float = 1.0        # 最大杠杆
    ):
        # 输入验证
        validate_positive(initial_cash, "initial_cash")
        validate_positive(reserved_cash, "reserved_cash")
        validate_range(max_position_pct, 0.0, 1.0, "max_position_pct")
        validate_range(max_single_position_pct, 0.0, 1.0, "max_single_position_pct")
        validate_range(max_drawdown_pct, 0.0, 1.0, "max_drawdown_pct")
        validate_positive(max_leverage, "max_leverage")

        self.initial_cash = initial_cash
        self.reserved_cash = reserved_cash
        self.max_position_pct = max_position_pct
        self.max_single_position_pct = max_single_position_pct
        self.max_drawdown_pct = max_drawdown_pct
        self.max_leverage = max_leverage

        # 账户数据
        self.cash = initial_cash
        self.frozen_cash = 0.0
        self.commission_today = 0.0
        self.today_pnl = 0.0
        self.peak_assets = initial_cash  # 资金最高点

        # 持仓
        self.positions: Dict[str, Dict] = {}  # code -> {name, shares, avg_cost, today_buy_shares, today_buy_amount, today_sell_shares, today_sell_amount}

        # 资金流水
        self.capital_flows: List[CapitalFlow] = []

        # 风险警报
        self.alerts: List[RiskAlert] = []
        self.account_status = AccountStatus.NORMAL

        # 手续费率（印花税+佣金）
        self.stamp_tax_rate = 0.001    # 印花税（卖出时收取）
        self.commission_rate = 0.0003  # 佣金（买卖均收）
        self.min_commission = 5.0       # 最低佣金

        # 数据保存
        self.save_path = None

    # ========== 账户资金 ==========

    def get_account_balance(self, prices: Dict[str, float]) -> AccountBalance:
        """获取账户资金状况"""
        # 计算持仓市值
        market_value = 0.0
        today_pnl = 0.0

        for code, pos in self.positions.items():
            current_price = prices.get(code, pos['avg_cost'])
            mv = pos['shares'] * current_price
            cost = pos['shares'] * pos['avg_cost']
            pnl = mv - cost

            # 今日盈亏 = 卖出盈亏 + 持仓浮动盈亏变化
            today_buy_cost = pos.get('today_buy_amount', 0)
            today_sell_cost = pos.get('today_sell_amount', 0)
            today_pnl += pnl + today_sell_cost - today_buy_cost

            market_value += mv

        total_assets = self.cash + self.frozen_cash + market_value
        total_pnl = total_assets - self.initial_cash
        total_pnl_pct = total_pnl / self.initial_cash if self.initial_cash > 0 else 0

        # 更新峰值
        if total_assets > self.peak_assets:
            self.peak_assets = total_assets

        return AccountBalance(
            cash=round(self.cash, 2),
            frozen_cash=round(self.frozen_cash, 2),
            market_value=round(market_value, 2),
            total_assets=round(total_assets, 2),
            initial_cash=self.initial_cash,
            total_pnl=round(total_pnl, 2),
            total_pnl_pct=round(total_pnl_pct, 4),
            today_pnl=round(today_pnl, 2),
            available_cash=round(self.cash - self.reserved_cash, 2),
            commission_today=round(self.commission_today, 2)
        )

    def get_positions(self, prices: Dict[str, float]) -> List[Position]:
        """获取持仓列表"""
        total_assets = self.cash + self.frozen_cash + sum(
            pos['shares'] * prices.get(code, pos['avg_cost'])
            for code, pos in self.positions.items()
        )

        result = []
        for code, pos in self.positions.items():
            current_price = prices.get(code, pos['avg_cost'])
            market_value = pos['shares'] * current_price
            cost = pos['shares'] * pos['avg_cost']
            unrealized_pnl = market_value - cost
            unrealized_pnl_pct = unrealized_pnl / cost if cost > 0 else 0

            # 今日盈亏
            today_buy_cost = pos.get('today_buy_amount', 0)
            today_sell_cost = pos.get('today_sell_amount', 0)
            today_volume = pos.get('today_buy_shares', 0) + pos.get('today_sell_shares', 0)
            today_pnl = today_sell_cost - today_buy_cost + unrealized_pnl

            position_pct = market_value / total_assets if total_assets > 0 else 0

            result.append(Position(
                code=code,
                name=pos.get('name', code),
                shares=pos['shares'],
                avg_cost=round(pos['avg_cost'], 3),
                current_price=round(current_price, 2),
                market_value=round(market_value, 2),
                unrealized_pnl=round(unrealized_pnl, 2),
                unrealized_pnl_pct=round(unrealized_pnl_pct, 4),
                today_volume=today_volume,
                today_pnl=round(today_pnl, 2),
                position_pct=round(position_pct, 4)
            ))

        # 按市值降序
        result.sort(key=lambda x: x.market_value, reverse=True)
        return result

    def get_total_position_pct(self, prices: Dict[str, float]) -> float:
        """获取总仓位比例"""
        market_value = sum(
            pos['shares'] * prices.get(code, pos['avg_cost'])
            for code, pos in self.positions.items()
        )
        total_assets = self.cash + self.frozen_cash + market_value
        return market_value / total_assets if total_assets > 0 else 0

    # ========== 交易操作 ==========

    def can_buy(
        self,
        code: str,
        price: float,
        shares: int,
        prices: Dict[str, float]
    ) -> Tuple[bool, str]:
        """检查是否可以买入"""
        total_assets = self.cash + self.frozen_cash + sum(
            pos['shares'] * prices.get(c, pos['avg_cost'])
            for c, pos in self.positions.items()
        )

        cost = shares * price
        total_cost = cost * (1 + self.commission_rate)

        # 资金检查
        available = self.cash - self.reserved_cash
        if total_cost > available:
            return False, f"资金不足: 需要¥{total_cost:.2f}, 可用¥{available:.2f}"

        # 单只仓位检查
        position_pct = (shares * price) / total_assets if total_assets > 0 else 0
        if position_pct > self.max_single_position_pct:
            return False, f"单只仓位超限: {position_pct:.1%} > {self.max_single_position_pct:.1%}"

        # 总仓位检查
        current_position = sum(
            pos['shares'] * prices.get(c, pos['avg_cost'])
            for c, pos in self.positions.items()
        )
        new_position = current_position + shares * price
        total_position_pct = new_position / total_assets if total_assets > 0 else 0
        if total_position_pct > self.max_position_pct:
            return False, f"总仓位超限: {total_position_pct:.1%} > {self.max_position_pct:.1%}"

        # 账户状态检查
        if self.account_status == AccountStatus.LOCKED:
            return False, "账户已锁定，禁止交易"

        return True, "可以买入"

    def execute_buy(
        self,
        code: str,
        name: str,
        price: float,
        shares: int,
        timestamp: str = None
    ) -> Tuple[bool, str]:
        """执行买入"""
        if shares <= 0:
            return False, "买入股数必须大于0"

        if timestamp is None:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        cost = shares * price
        commission = max(cost * self.commission_rate, self.min_commission)
        total_cost = cost + commission

        if total_cost > self.cash:
            return False, f"资金不足"

        # 更新现金
        self.cash -= total_cost

        # 更新持仓
        if code in self.positions:
            pos = self.positions[code]
            total_shares = pos['shares'] + shares
            total_cost_basis = pos['shares'] * pos['avg_cost'] + cost
            pos['shares'] = total_shares
            pos['avg_cost'] = total_cost_basis / total_shares
            pos['today_buy_shares'] = pos.get('today_buy_shares', 0) + shares
            pos['today_buy_amount'] = pos.get('today_buy_amount', 0) + cost
        else:
            self.positions[code] = {
                'name': name,
                'shares': shares,
                'avg_cost': price,
                'today_buy_shares': shares,
                'today_buy_amount': cost,
                'today_sell_shares': 0,
                'today_sell_amount': 0,
                'entry_date': timestamp[:10]
            }

        # 更新手续费
        self.commission_today += commission

        # 记录资金流水
        balance_after = self.cash
        self.capital_flows.append(CapitalFlow(
            timestamp=timestamp,
            flow_type='buy',
            amount=-total_cost,
            balance_after=balance_after,
            remark=f"买入{code} {shares}股 @{price}"
        ))

        self._save_state()
        return True, f"买入成功"

    # ========== 置信度加权仓位管理 ==========

    def calculate_confidence_position(
        self,
        price: float,
        confidence: float,
        min_confidence: float = 0.30,
    ) -> Tuple[int, float, str]:
        """
        基于信号置信度计算建议仓位

        Args:
            price: 股票价格
            confidence: 信号置信度 (0.0-1.0)
            min_confidence: 最低置信度阈值，低于此值不建仓

        Returns:
            (shares, effective_position_pct, reason)
            - shares: 建议买入股数（100的整数倍）
            - effective_position_pct: 有效仓位比例
            - reason: 决策原因
        """
        if not (0.0 <= confidence <= 1.0):
            return 0, 0.0, f"无效置信度: {confidence}"

        if confidence < min_confidence:
            return 0, 0.0, f"置信度 {confidence:.1%} < 阈值 {min_confidence:.1%}, 不建仓"

        # 置信度线性缩放: 有效仓位 = max_single_position_pct * confidence
        effective_position_pct = self.max_single_position_pct * confidence

        # 计算可用资金（预留reserved_cash）
        available_cash = max(0, self.cash - self.reserved_cash)
        if available_cash <= 0:
            return 0, 0.0, "可用资金不足"

        # 计算目标持仓市值 = (可用现金 + 当前持仓市值) * effective_position_pct
        # 但为了简单，用当前总资产 * effective_position_pct
        total_assets = self.cash + self.frozen_cash  # 简化：不含持仓市值，避免price参数歧义
        target_market_value = total_assets * effective_position_pct

        # 计算可用资金能买入的最大股数（考虑手续费）
        max_affordable_value = available_cash / (1 + self.commission_rate)
        max_affordable_shares = int(max_affordable_value / price)

        # 取较小值（目标市值 vs 资金承受力）
        target_shares = min(target_market_value / price, max_affordable_shares)

        # A股必须100股整数倍：target >= 100时整到100的倍数；否则不建仓
        if target_shares >= 100:
            shares = (int(target_shares) // 100) * 100
        else:
            shares = 0

        if shares == 0:
            return 0, effective_position_pct, f"目标{target_shares:.0f}股 < 最小100股，不构成有效信号"

        return shares, effective_position_pct, (
            f"置信度 {confidence:.1%} → 有效仓位 {effective_position_pct:.1%} "
            f"(基准 {self.max_single_position_pct:.1%})"
        )

    def execute_buy_with_confidence(
        self,
        code: str,
        name: str,
        price: float,
        confidence: float,
        min_confidence: float = 0.30,
        timestamp: str = None,
    ) -> Tuple[bool, str, int, float]:
        """
        基于置信度加权执行买入

        Args:
            code: 股票代码
            name: 股票名称
            price: 当前价格
            confidence: 信号置信度 (0.0-1.0)
            min_confidence: 最低置信度阈值
            timestamp: 时间戳

        Returns:
            (success, reason, shares, effective_position_pct)
        """
        if timestamp is None:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        shares, effective_pct, reason = self.calculate_confidence_position(
            price, confidence, min_confidence
        )

        if shares == 0:
            return False, reason, 0, 0.0

        success, msg = self.execute_buy(code, name, price, shares, timestamp)
        return success, msg, shares, effective_pct

    def execute_sell(
        self,
        code: str,
        price: float,
        shares: int,
        timestamp: str = None
    ) -> Tuple[bool, str, float]:
        """执行卖出，返回 (成功标志, 消息, 盈亏金额)"""
        if timestamp is None:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        if code not in self.positions:
            return False, f"无持仓", 0.0

        pos = self.positions[code]
        if shares > pos['shares']:
            return False, f"持仓不足: 持有{pos['shares']}, 卖出{shares}", 0.0

        revenue = shares * price
        commission = max(revenue * self.commission_rate, self.min_commission)
        stamp_tax = revenue * self.stamp_tax_rate
        net_revenue = revenue - commission - stamp_tax

        # 计算卖出部分的盈亏
        cost_basis = shares * pos['avg_cost']
        pnl = net_revenue - cost_basis

        # 更新现金
        self.cash += net_revenue

        # 更新持仓
        pos['shares'] -= shares
        pos['today_sell_shares'] = pos.get('today_sell_shares', 0) + shares
        pos['today_sell_amount'] = pos.get('today_sell_amount', 0) + revenue

        if pos['shares'] <= 0:
            del self.positions[code]

        # 更新手续费
        self.commission_today += commission + stamp_tax

        # 记录资金流水
        self.capital_flows.append(CapitalFlow(
            timestamp=timestamp,
            flow_type='sell',
            amount=net_revenue,
            balance_after=self.cash,
            remark=f"卖出{code} {shares}股 @{price}, 盈亏{pnl:.2f}"
        ))

        self._save_state()
        return True, f"卖出成功, 盈亏¥{pnl:.2f}", pnl

    # ========== 风险控制 ==========

    def check_risk(self, prices: Dict[str, float]) -> List[RiskAlert]:
        """检查风险状态"""
        alerts = []
        total_assets = self.cash + self.frozen_cash + sum(
            pos['shares'] * prices.get(code, pos['avg_cost'])
            for code, pos in self.positions.items()
        )

        # 1. 回撤检查
        if total_assets < self.peak_assets:
            drawdown = (self.peak_assets - total_assets) / self.peak_assets
            if drawdown > self.max_drawdown_pct:
                alerts.append(RiskAlert(
                    level="DANGER",
                    alert_type="drawdown",
                    message=f"回撤超限: {drawdown:.1%} > {self.max_drawdown_pct:.1%}, 当前资产¥{total_assets:.2f}",
                    timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    action_required=True
                ))
                self.account_status = AccountStatus.DANGER
            elif drawdown > self.max_drawdown_pct * 0.7:
                alerts.append(RiskAlert(
                    level="WARNING",
                    alert_type="drawdown",
                    message=f"回撤预警: {drawdown:.1%} > {self.max_drawdown_pct * 0.7:.1%}",
                    timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    action_required=False
                ))
                if self.account_status == AccountStatus.NORMAL:
                    self.account_status = AccountStatus.WARNING

        # 2. 仓位检查
        market_value = sum(
            pos['shares'] * prices.get(code, pos['avg_cost'])
            for code, pos in self.positions.items()
        )
        position_pct = market_value / total_assets if total_assets > 0 else 0

        if position_pct > self.max_position_pct:
            alerts.append(RiskAlert(
                level="WARNING",
                alert_type="position",
                message=f"仓位超限: {position_pct:.1%} > {self.max_position_pct:.1%}",
                timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                action_required=True
            ))
        elif position_pct > self.max_position_pct * 0.9:
            alerts.append(RiskAlert(
                level="WARNING",
                alert_type="position",
                message=f"仓位偏高: {position_pct:.1%}",
                timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                action_required=False
            ))

        # 3. 单只仓位检查
        for code, pos in self.positions.items():
            current_price = prices.get(code, pos['avg_cost'])
            mv = pos['shares'] * current_price
            single_pct = mv / total_assets if total_assets > 0 else 0
            if single_pct > self.max_single_position_pct:
                alerts.append(RiskAlert(
                    level="WARNING",
                    alert_type="single_position",
                    message=f"单只仓位超限: {code} {single_pct:.1%} > {self.max_single_position_pct:.1%}",
                    timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    action_required=True
                ))

        # 4. 现金检查
        available = self.cash - self.reserved_cash
        if available < 0:
            alerts.append(RiskAlert(
                level="DANGER",
                alert_type="cash",
                message=f"可用资金为负: ¥{available:.2f}",
                timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                action_required=True
            ))

        # 5. 杠杆检查
        leverage = market_value / total_assets if total_assets > 0 else 0
        if leverage > self.max_leverage:
            alerts.append(RiskAlert(
                level="DANGER",
                alert_type="leverage",
                message=f"杠杆超限: {leverage:.2f}x > {self.max_leverage:.2f}x",
                timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                action_required=True
            ))

        self.alerts.extend(alerts)
        return alerts

    def check_stop_loss_take_profit(
        self,
        code: str,
        current_price: float,
        stop_loss_pct: float = 0.05,   # 止损5% (原7%)
        take_profit_pct: float = 0.08  # 止盈8% (原15%)
    ) -> Tuple[bool, str, float]:
        """
        检查止损/止盈
        返回: (触发标志, 类型, 触发价格)
        """
        if code not in self.positions:
            return False, "", 0.0

        pos = self.positions[code]
        entry_price = pos['avg_cost']

        # 止损
        stop_loss_price = entry_price * (1 - stop_loss_pct)
        if current_price <= stop_loss_price:
            return True, "stop_loss", round(stop_loss_price, 2)

        # 止盈
        take_profit_price = entry_price * (1 + take_profit_pct)
        if current_price >= take_profit_price:
            return True, "take_profit", round(take_profit_price, 2)

        return False, "", 0.0

    def get_stop_loss_price(self, code: str, stop_loss_pct: float = 0.05) -> float:
        """获取止损价格"""
        if code not in self.positions:
            return 0.0
        pos = self.positions[code]
        return round(pos['avg_cost'] * (1 - stop_loss_pct), 2)

    def get_take_profit_price(self, code: str, take_profit_pct: float = 0.08) -> float:
        """获取止盈价格"""
        if code not in self.positions:
            return 0.0
        pos = self.positions[code]
        return round(pos['avg_cost'] * (1 + take_profit_pct), 2)

    # ========== 持仓成本管理 ==========

    def adjust_position_cost(self, code: str, new_avg_cost: float):
        """调整持仓成本（用于派息等场景）"""
        if code in self.positions:
            self.positions[code]['avg_cost'] = new_avg_cost

    def split_position(self, code: str, split_ratio: float):
        """股票拆分（送股）"""
        if code in self.positions:
            pos = self.positions[code]
            pos['shares'] = int(pos['shares'] * split_ratio)
            pos['avg_cost'] = pos['avg_cost'] / split_ratio

    # ========== 资金流水 ==========

    def deposit(self, amount: float, remark: str = "") -> bool:
        """入金"""
        if amount <= 0:
            return False
        self.cash += amount
        self.initial_cash += amount  # 增加初始资金
        self.capital_flows.append(CapitalFlow(
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            flow_type='deposit',
            amount=amount,
            balance_after=self.cash,
            remark=remark or "入金"
        ))
        self._save_state()
        return True

    def withdraw(self, amount: float, remark: str = "") -> bool:
        """出金"""
        if amount <= 0 or amount > self.cash - self.reserved_cash:
            return False
        self.cash -= amount
        self.initial_cash -= amount
        self.capital_flows.append(CapitalFlow(
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            flow_type='withdraw',
            amount=-amount,
            balance_after=self.cash,
            remark=remark or "出金"
        ))
        self._save_state()
        return True

    def get_capital_flow(
        self,
        flow_type: str = None,
        start_date: str = None,
        end_date: str = None,
        limit: int = 100
    ) -> List[CapitalFlow]:
        """获取资金流水"""
        flows = self.capital_flows

        if flow_type:
            flows = [f for f in flows if f.flow_type == flow_type]

        if start_date:
            flows = [f for f in flows if f.timestamp >= start_date]

        if end_date:
            flows = [f for f in flows if f.timestamp <= end_date]

        return flows[-limit:]

    # ========== 日终处理 ==========

    def end_of_day_reset(self):
        """日终重置（收盘后调用）"""
        for pos in self.positions.values():
            pos['today_buy_shares'] = 0
            pos['today_buy_amount'] = 0
            pos['today_sell_shares'] = 0
            pos['today_sell_amount'] = 0

        self.commission_today = 0.0
        self.today_pnl = 0.0

    # ========== 状态保存/加载 ==========

    def _save_state(self):
        """保存状态"""
        if not self.save_path:
            return

        try:
            state = {
                'timestamp': datetime.now().isoformat(),
                'initial_cash': self.initial_cash,
                'cash': self.cash,
                'frozen_cash': self.frozen_cash,
                'peak_assets': self.peak_assets,
                'positions': self.positions,
                'capital_flows': [
                    {
                        'timestamp': f.timestamp,
                        'flow_type': f.flow_type,
                        'amount': f.amount,
                        'balance_after': f.balance_after,
                        'remark': f.remark
                    }
                    for f in self.capital_flows[-500:]  # 保留最近500条
                ],
                'account_status': self.account_status.value,
                'commission_today': self.commission_today,
                'today_pnl': self.today_pnl
            }

            os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
            with open(self.save_path, 'w', encoding='utf-8') as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except Exception as e:
            import logging
            logging.warning(f"Failed to save state: {e}")

    def load_state(self, path: str):
        """加载状态"""
        if not os.path.exists(path):
            return

        try:
            with open(path, 'r', encoding='utf-8') as f:
                state = json.load(f)

            self.initial_cash = state.get('initial_cash', self.initial_cash)
            self.cash = state.get('cash', self.cash)
            self.frozen_cash = state.get('frozen_cash', 0.0)
            self.peak_assets = state.get('peak_assets', self.initial_cash)
            self.positions = state.get('positions', {})
            self.commission_today = state.get('commission_today', 0.0)
            self.today_pnl = state.get('today_pnl', 0.0)
            self.account_status = AccountStatus(state.get('account_status', 'normal'))

            # 恢复资金流水
            self.capital_flows = []
            for f in state.get('capital_flows', []):
                self.capital_flows.append(CapitalFlow(
                    timestamp=f['timestamp'],
                    flow_type=f['flow_type'],
                    amount=f['amount'],
                    balance_after=f['balance_after'],
                    remark=f['remark']
                ))
        except Exception as e:
            import logging
            logging.warning(f"Failed to load state: {e}")

    # ========== 账户摘要 ==========

    def get_summary(self, prices: Dict[str, float]) -> Dict:
        """获取账户摘要"""
        balance = self.get_account_balance(prices)
        positions = self.get_positions(prices)
        position_pct = self.get_total_position_pct(prices)

        # 风险状态
        drawdown = (self.peak_assets - balance.total_assets) / self.peak_assets if self.peak_assets > 0 else 0

        return {
            'account_status': self.account_status.value,
            'balance': {
                'cash': balance.cash,
                'frozen_cash': balance.frozen_cash,
                'market_value': balance.market_value,
                'total_assets': balance.total_assets,
                'initial_cash': balance.initial_cash,
                'total_pnl': balance.total_pnl,
                'total_pnl_pct': balance.total_pnl_pct,
                'today_pnl': balance.today_pnl,
                'available_cash': balance.available_cash,
                'commission_today': balance.commission_today
            },
            'position': {
                'total_pct': round(position_pct, 4),
                'count': len(positions),
                'positions': [p.__dict__ for p in positions]
            },
            'risk': {
                'drawdown': round(drawdown, 4),
                'max_drawdown': self.max_drawdown_pct,
                'max_position_pct': self.max_position_pct,
                'current_position_pct': round(position_pct, 4),
                'reserve_cash': self.reserved_cash
            },
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }


class BrokerInterface:
    """
    券商接口基类（用于扩展真实交易）
    支持: XTP / CTP / 东方财富 等
    """

    def __init__(self, broker_id: str, account: str, password: str):
        self.broker_id = broker_id
        self.account = account
        self.password = password
        self.connected = False

    def connect(self) -> bool:
        """连接券商"""
        raise NotImplementedError

    def disconnect(self):
        """断开连接"""
        raise NotImplementedError

    def get_account_info(self) -> Dict:
        """获取账户信息"""
        raise NotImplementedError

    def get_positions(self) -> List[Dict]:
        """获取持仓"""
        raise NotImplementedError

    def place_order(self, code: str, side: str, price: float, shares: int) -> Dict:
        """下单"""
        raise NotImplementedError

    def cancel_order(self, order_id: str) -> bool:
        """撤单"""
        raise NotImplementedError

    def get_orders(self) -> List[Dict]:
        """获取订单"""
        raise NotImplementedError


def demo():
    """演示"""
    print("=" * 60)
    print("Live Capital Management Demo")
    print("=" * 60)

    # 创建管理器
    manager = LiveCapitalManager(initial_cash=100000)

    # 账户余额
    balance = manager.get_account_balance({'600519': 1800})
    print(f"\n[账户资金]")
    print(f"  总资产: ¥{balance.total_assets:,.2f}")
    print(f"  可用资金: ¥{balance.cash:,.2f}")
    print(f"  持仓市值: ¥{balance.market_value:,.2f}")

    # 买入
    print(f"\n[执行买入]")
    ok, msg = manager.execute_buy('600519', '贵州茅台', 1800, 100)
    print(f"  {msg}")

    ok, msg = manager.execute_buy('000858', '五粮液', 150, 1000)
    print(f"  {msg}")

    # 持仓
    positions = manager.get_positions({'600519': 1820, '000858': 155})
    print(f"\n[持仓状况]")
    for p in positions:
        print(f"  {p.code} {p.name}: {p.shares}股, 均价¥{p.avg_cost}, 当前¥{p.current_price}, 盈亏¥{p.unrealized_pnl}({p.unrealized_pnl_pct:.1%})")

    # 卖出
    print(f"\n[执行卖出]")
    ok, msg, pnl = manager.execute_sell('000858', 160, 500)
    print(f"  {msg}, 盈亏¥{pnl:.2f}")

    # 风险检查
    print(f"\n[风险检查]")
    alerts = manager.check_risk({'600519': 1750, '000858': 160})
    for a in alerts:
        print(f"  [{a.level}] {a.message}")

    # 摘要
    summary = manager.get_summary({'600519': 1780, '000858': 158})
    print(f"\n[账户摘要]")
    print(f"  状态: {summary['account_status']}")
    print(f"  总资产: ¥{summary['balance']['total_assets']:,.2f}")
    print(f"  累计盈亏: ¥{summary['balance']['total_pnl']:,.2f} ({summary['balance']['total_pnl_pct']:.1%})")
    print(f"  仓位: {summary['position']['total_pct']:.1%}")
    print(f"  回撤: {summary['risk']['drawdown']:.1%}")


if __name__ == '__main__':
    demo()
