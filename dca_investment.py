"""
雪球定投模块 (Snowball Dollar-Cost Averaging)
支持：
1. 定时定额定投 - 定期投入固定金额
2. 智能定投 - 根据PE/PB估值调整定投金额
3. 目标市值定投 - 定期调整到目标市值
4. 成本监控 - 跟踪持仓成本和盈亏
5. 再平衡提醒 - 仓位偏离时提醒调整
6. 定投记录和统计
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from enum import Enum
import json
import os
from collections import defaultdict
import pandas as pd
import numpy as np


class DCAStatus(Enum):
    """定投状态"""
    ACTIVE = "active"           # 运行中
    PAUSED = "paused"          # 已暂停
    COMPLETED = "completed"     # 已完成（达到目标）
    CANCELLED = "cancelled"    # 已取消


class DCAType(Enum):
    """定投类型"""
    FIXED_AMOUNT = "fixed_amount"           # 定时定额
    FIXED_SHARES = "fixed_shares"           # 定时定量
    VALUATION_ADJUSTED = "valuation_adjusted"  # 估值智能调整
    TARGET_VALUE = "target_value"           # 目标市值


@dataclass
class DCAPlan:
    """定投计划"""
    plan_id: str
    name: str
    code: str                      # 股票/基金代码
    name_full: str                 # 名称
    dca_type: str                 # 定投类型
    status: str                  # 状态

    # 基础配置
    invest_amount: float           # 每次投入金额
    invest_shares: int = 0        # 每次投入股数（定时定量用）
    frequency: str = "weekly"     # 频率: daily/weekly/biweekly/monthly
    weekday: int = 5              # 星期几定投（0=周一）
    day_of_month: int = 1        # 每月第几天

    # 智能定投配置
    enable_valuation: bool = False  # 启用估值调整
    low_pe_threshold: float = 0.0   # 低PE阈值（增加投入）
    high_pe_threshold: float = 0.0  # 高PE阈值（减少投入）
    max_invest_ratio: float = 2.0   # 最大投入比例
    min_invest_ratio: float = 0.5   # 最小投入比例

    # 目标市值配置
    target_value: float = 0.0      # 目标市值
    target_shares: int = 0         # 目标股数

    # 风控配置
    max_position_pct: float = 0.20  # 最大仓位比例
    enable_stop_loss: bool = False   # 启用止损
    stop_loss_pct: float = -0.10    # 止损线

    # 状态
    total_invested: float = 0.0    # 累计投入
    total_shares: int = 0           # 累计持有股数
    avg_cost: float = 0.0           # 平均成本
    last_invest_date: str = ""      # 上次定投日期
    next_invest_date: str = ""      # 下次定投日期
    created_at: str = ""
    updated_at: str = ""

    # 统计
    invest_count: int = 0          # 定投次数
    profit_count: int = 0          # 盈利次数
    loss_count: int = 0            # 亏损次数


@dataclass
class DCAInvestRecord:
    """定投记录"""
    record_id: str
    plan_id: str
    date: str
    code: str
    name: str
    invest_amount: float
    shares: int
    price: float
    avg_cost_before: float
    avg_cost_after: float
    total_shares_before: int
    total_shares_after: int
    market_value: float
    pnl: float
    pnl_pct: float
    pe: float = 0.0
    pb: float = 0.0
    notes: str = ""


@dataclass
class DCAPerformance:
    """定投绩效"""
    plan_id: str
    code: str
    name: str
    total_invested: float
    current_value: float
    total_pnl: float
    pnl_pct: float
    avg_cost: float
    current_price: float
    total_shares: int
    invest_count: int
    win_rate: float
    max_drawdown: float
    annualized_return: float
    monthly_avg_invest: float


class ValuationCalculator:
    """估值计算器 - 用于智能定投"""

    # A股估值参考区间（基于历史百分位）
    PE_HIST_LOW = 10.0    # 低估阈值
    PE_HIST_HIGH = 30.0   # 高估阈值
    PB_HIST_LOW = 1.0
    PB_HIST_HIGH = 3.0

    @classmethod
    def get_pe_percentile(cls, pe: float, hist_low: float = None, hist_high: float = None) -> float:
        """
        计算PE历史百分位

        Returns:
            0-100 的百分位，低于30%为低估，高于70%为高估
        """
        low = hist_low or cls.PE_HIST_LOW
        high = hist_high or cls.PE_HIST_HIGH

        if pe <= 0:
            return 50.0  # 无数据时返回中性

        if pe <= low:
            return 0.0   # 极端低估
        elif pe >= high:
            return 100.0  # 极端高估
        else:
            # 线性映射
            return (pe - low) / (high - low) * 100

    @classmethod
    def get_invest_ratio(cls, pe: float, pb: float = None) -> float:
        """
        根据估值计算投入比例

        低PE多投，高PE少投

        Returns:
            投入比例（0.5-2.0）
        """
        pe_pct = cls.get_pe_percentile(pe)

        # 估值越低，投入越多
        # PE百分位0% -> 投入比例2.0
        # PE百分位50% -> 投入比例1.0
        # PE百分位100% -> 投入比例0.5

        ratio = 2.0 - (pe_pct / 100) * 1.5
        return max(0.5, min(2.0, ratio))


class DCAManager:
    """
    雪球定投管理器

    功能：
    - 创建/修改/删除定投计划
    - 执行定投（手动/自动）
    - 估值智能调整
    - 持仓监控和提醒
    - 绩效统计
    """

    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                'dca',
                'dca_plans.json'
            )

        self.config_path = config_path
        self.plans: Dict[str, DCAPlan] = {}
        self.invest_records: Dict[str, List[DCAInvestRecord]] = defaultdict(list)
        self._plan_counter = 0
        self._record_counter = 0

        # 回调函数
        self.on_invest: Callable = None          # 定投执行回调
        self.on_rebalance_alert: Callable = None # 再平衡提醒回调
        self.on_stop_loss_alert: Callable = None # 止损提醒回调

        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        self._load_plans()

    def _generate_plan_id(self) -> str:
        """生成计划ID"""
        self._plan_counter += 1
        return f"DCA{datetime.now().strftime('%Y%m%d')}{self._plan_counter:03d}"

    def _generate_record_id(self) -> str:
        """生成记录ID"""
        self._record_counter += 1
        return f"REC{datetime.now().strftime('%Y%m%d%H%M%S')}{self._record_counter:03d}"

    # ========== 计划管理 ==========

    def create_plan(
        self,
        name: str,
        code: str,
        name_full: str,
        dca_type: str = DCAType.FIXED_AMOUNT.value,
        invest_amount: float = 1000.0,
        frequency: str = "weekly",
        **kwargs
    ) -> str:
        """
        创建定投计划

        Args:
            name: 计划名称
            code: 股票/基金代码
            name_full: 全称
            dca_type: 定投类型
            invest_amount: 每次投入金额
            frequency: 频率

        Returns:
            plan_id
        """
        plan_id = self._generate_plan_id()

        plan = DCAPlan(
            plan_id=plan_id,
            name=name,
            code=code,
            name_full=name_full,
            dca_type=dca_type,
            status=DCAStatus.ACTIVE.value,
            invest_amount=invest_amount,
            frequency=frequency,
            weekday=kwargs.get('weekday', 5),
            day_of_month=kwargs.get('day_of_month', 1),
            enable_valuation=kwargs.get('enable_valuation', False),
            low_pe_threshold=kwargs.get('low_pe_threshold', 10.0),
            high_pe_threshold=kwargs.get('high_pe_threshold', 30.0),
            max_invest_ratio=kwargs.get('max_invest_ratio', 2.0),
            min_invest_ratio=kwargs.get('min_invest_ratio', 0.5),
            target_value=kwargs.get('target_value', 0.0),
            target_shares=kwargs.get('target_shares', 0),
            max_position_pct=kwargs.get('max_position_pct', 0.20),
            enable_stop_loss=kwargs.get('enable_stop_loss', False),
            stop_loss_pct=kwargs.get('stop_loss_pct', -0.10),
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat()
        )

        # 计算下次定投日期
        plan.next_invest_date = self._calc_next_invest_date(plan)

        self.plans[plan_id] = plan
        self._save_plans()

        return plan_id

    def get_plan(self, plan_id: str) -> Optional[DCAPlan]:
        """获取计划"""
        return self.plans.get(plan_id)

    def update_plan(self, plan_id: str, **updates) -> bool:
        """更新计划"""
        if plan_id not in self.plans:
            return False

        plan = self.plans[plan_id]
        for key, value in updates.items():
            if hasattr(plan, key):
                setattr(plan, key, value)

        plan.updated_at = datetime.now().isoformat()
        plan.next_invest_date = self._calc_next_invest_date(plan)

        self._save_plans()
        return True

    def pause_plan(self, plan_id: str) -> bool:
        """暂停计划"""
        return self.update_plan(plan_id, status=DCAStatus.PAUSED.value)

    def resume_plan(self, plan_id: str) -> bool:
        """恢复计划"""
        return self.update_plan(plan_id, status=DCAStatus.ACTIVE.value)

    def delete_plan(self, plan_id: str) -> bool:
        """删除计划"""
        if plan_id in self.plans:
            del self.plans[plan_id]
            self._save_plans()
            return True
        return False

    def list_plans(self, status: str = None) -> List[DCAPlan]:
        """列出计划"""
        plans = list(self.plans.values())
        if status:
            plans = [p for p in plans if p.status == status]
        return plans

    # ========== 定投执行 ==========

    def execute_invest(
        self,
        plan_id: str,
        current_price: float,
        current_pe: float = 0.0,
        current_pb: float = 0.0,
        current_total_assets: float = 0.0
    ) -> Tuple[bool, str, DCAInvestRecord]:
        """
        执行定投

        Args:
            plan_id: 计划ID
            current_price: 当前价格
            current_pe: 当前PE
            current_pb: 当前PB
            current_total_assets: 当前总资产（用于仓位控制）

        Returns:
            (成功标志, 消息, 定投记录)
        """
        plan = self.plans.get(plan_id)
        if not plan:
            return False, "计划不存在", None

        if plan.status != DCAStatus.ACTIVE.value:
            return False, f"计划状态为{plan.status}，无法执行", None

        # 计算实际投入金额
        invest_amount = self._calc_invest_amount(plan, current_pe, current_pb)

        # 计算买入股数（100股整数倍）
        shares = int(invest_amount / current_price / 100) * 100

        if shares <= 0:
            return False, f"投入金额{invest_amount:.2f}不足以买入1手", None

        # 仓位检查
        if current_total_assets > 0:
            new_position_value = (plan.total_shares + shares) * current_price
            position_pct = new_position_value / current_total_assets

            if position_pct > plan.max_position_pct:
                # 调整到最大允许仓位
                max_shares = int(current_total_assets * plan.max_position_pct / current_price / 100) * 100
                if max_shares < shares:
                    shares = max_shares
                    invest_amount = shares * current_price
                    if shares <= 0:
                        return False, f"仓位已满，无法继续定投", None

        # 止损检查
        if plan.enable_stop_loss and plan.avg_cost > 0:
            loss_pct = (current_price - plan.avg_cost) / plan.avg_cost
            if loss_pct <= plan.stop_loss_pct:
                # 触发止损提醒
                if self.on_stop_loss_alert:
                    self.on_stop_loss_alert(plan, current_price, loss_pct)
                return False, f"触发止损线({loss_pct:.1%})，暂停定投", None

        # 记录成本
        avg_cost_before = plan.avg_cost
        total_shares_before = plan.total_shares

        # 更新持仓成本
        total_cost = plan.total_shares * plan.avg_cost + shares * current_price
        plan.total_shares += shares
        plan.avg_cost = total_cost / plan.total_shares if plan.total_shares > 0 else 0
        plan.total_invested += invest_amount
        plan.invest_count += 1
        plan.last_invest_date = datetime.now().strftime('%Y-%m-%d')
        plan.next_invest_date = self._calc_next_invest_date(plan)
        plan.updated_at = datetime.now().isoformat()

        # 计算盈亏
        market_value = plan.total_shares * current_price
        pnl = market_value - plan.total_invested
        pnl_pct = pnl / plan.total_invested if plan.total_invested > 0 else 0

        if pnl > 0:
            plan.profit_count += 1
        else:
            plan.loss_count += 1

        # 创建记录
        record = DCAInvestRecord(
            record_id=self._generate_record_id(),
            plan_id=plan_id,
            date=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            code=plan.code,
            name=plan.name_full,
            invest_amount=invest_amount,
            shares=shares,
            price=current_price,
            avg_cost_before=avg_cost_before,
            avg_cost_after=plan.avg_cost,
            total_shares_before=total_shares_before,
            total_shares_after=plan.total_shares,
            market_value=market_value,
            pnl=pnl,
            pnl_pct=pnl_pct,
            pe=current_pe,
            pb=current_pb
        )

        self.invest_records[plan_id].append(record)
        self._save_plans()

        # 触发回调
        if self.on_invest:
            self.on_invest(plan, record)

        return True, f"定投成功: 买入{shares}股@{current_price:.2f}", record

    def _calc_invest_amount(
        self,
        plan: DCAPlan,
        current_pe: float,
        current_pb: float
    ) -> float:
        """计算实际投入金额"""
        if plan.dca_type == DCAType.VALUATION_ADJUSTED.value and plan.enable_valuation:
            if current_pe > 0:
                ratio = ValuationCalculator.get_invest_ratio(current_pe, current_pb)
                invest_amount = plan.invest_amount * ratio
                invest_amount = max(
                    plan.invest_amount * plan.min_invest_ratio,
                    min(plan.invest_amount * plan.max_invest_ratio, invest_amount)
                )
                return invest_amount

        return plan.invest_amount

    def _calc_next_invest_date(self, plan: DCAPlan) -> str:
        """计算下次定投日期"""
        today = date.today()

        if plan.frequency == "daily":
            next_date = today + timedelta(days=1)
        elif plan.frequency == "weekly":
            days_ahead = plan.weekday - today.weekday()
            if days_ahead <= 0:
                days_ahead += 7
            next_date = today + timedelta(days=days_ahead)
        elif plan.frequency == "biweekly":
            days_ahead = plan.weekday - today.weekday()
            if days_ahead <= 0:
                days_ahead += 14
            next_date = today + timedelta(days=days_ahead)
        elif plan.frequency == "monthly":
            # 每月指定日期
            if today.day >= plan.day_of_month:
                # 下个月
                if today.month == 12:
                    next_date = date(today.year + 1, 1, plan.day_of_month)
                else:
                    next_date = date(today.year, today.month + 1, plan.day_of_month)
            else:
                next_date = date(today.year, today.month, plan.day_of_month)
        else:
            next_date = today + timedelta(days=7)

        return next_date.strftime('%Y-%m-%d')

    # ========== 持仓监控 ==========

    def check_rebalance_needed(
        self,
        plan_id: str,
        current_price: float,
        total_assets: float
    ) -> Tuple[bool, str, float]:
        """
        检查是否需要再平衡

        Returns:
            (是否需要, 原因, 建议调整金额)
        """
        plan = self.plans.get(plan_id)
        if not plan or plan.total_shares <= 0:
            return False, "", 0.0

        current_value = plan.total_shares * current_price
        current_pct = current_value / total_assets if total_assets > 0 else 0

        # 检查是否偏离目标仓位
        target_pct = plan.max_position_pct
        threshold = 0.05  # 5%偏离阈值

        if abs(current_pct - target_pct) > threshold:
            if current_pct > target_pct:
                # 仓位过重，建议减仓
                excess_value = current_value - total_assets * target_pct
                return True, f"仓位过重({current_pct:.1%}>目标{target_pct:.1%})", excess_value
            else:
                # 仓位过轻，建议加仓
                shortage_value = total_assets * target_pct - current_value
                return True, f"仓位不足({current_pct:.1%}<目标{target_pct:.1%})", shortage_value

        return False, "", 0.0

    def get_position_summary(self, plan_id: str, current_price: float) -> Dict:
        """获取持仓摘要"""
        plan = self.plans.get(plan_id)
        if not plan:
            return {}

        market_value = plan.total_shares * current_price
        pnl = market_value - plan.total_invested
        pnl_pct = pnl / plan.total_invested if plan.total_invested > 0 else 0

        return {
            'plan_id': plan_id,
            'code': plan.code,
            'name': plan.name_full,
            'total_shares': plan.total_shares,
            'avg_cost': plan.avg_cost,
            'current_price': current_price,
            'market_value': market_value,
            'total_invested': plan.total_invested,
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'cost_vs_current': (current_price - plan.avg_cost) / plan.avg_cost if plan.avg_cost > 0 else 0,
            'invest_count': plan.invest_count,
            'win_rate': plan.profit_count / plan.invest_count if plan.invest_count > 0 else 0,
            'last_invest_date': plan.last_invest_date,
            'next_invest_date': plan.next_invest_date
        }

    # ========== 绩效统计 ==========

    def get_performance(self, plan_id: str, current_price: float) -> DCAPerformance:
        """获取定投绩效"""
        plan = self.plans.get(plan_id)
        if not plan:
            return None

        current_value = plan.total_shares * current_price
        total_pnl = current_value - plan.total_invested
        pnl_pct = total_pnl / plan.total_invested if plan.total_invested > 0 else 0

        # 计算年化收益率
        years = plan.invest_count / 12 if plan.invest_count > 0 else 0.5
        annualized = ((current_value / plan.total_invested) ** (1/years) - 1) if years > 0 and plan.total_invested > 0 else 0

        # 计算月度平均投入
        monthly_avg = plan.total_invested / max(1, plan.invest_count)

        # 估算最大回撤（简化版）
        if plan.avg_cost > 0:
            price_change_pct = (current_price - plan.avg_cost) / plan.avg_cost
            max_drawdown = min(0, price_change_pct)
        else:
            max_drawdown = 0

        win_rate = plan.profit_count / plan.invest_count if plan.invest_count > 0 else 0

        return DCAPerformance(
            plan_id=plan_id,
            code=plan.code,
            name=plan.name_full,
            total_invested=plan.total_invested,
            current_value=current_value,
            total_pnl=total_pnl,
            pnl_pct=pnl_pct,
            avg_cost=plan.avg_cost,
            current_price=current_price,
            total_shares=plan.total_shares,
            invest_count=plan.invest_count,
            win_rate=win_rate,
            max_drawdown=max_drawdown,
            annualized_return=annualized,
            monthly_avg_invest=monthly_avg
        )

    def get_all_performances(self, prices: Dict[str, float]) -> List[DCAPerformance]:
        """获取所有计划绩效"""
        results = []
        for plan_id, plan in self.plans.items():
            if plan.total_shares > 0 and plan.code in prices:
                perf = self.get_performance(plan_id, prices[plan.code])
                if perf:
                    results.append(perf)
        return results

    def get_invest_history(
        self,
        plan_id: str,
        limit: int = 100
    ) -> List[DCAInvestRecord]:
        """获取定投历史"""
        return self.invest_records.get(plan_id, [])[-limit:]

    # ========== 批量操作 ==========

    def get_due_plans(self) -> List[DCAPlan]:
        """获取今天应执行的计划"""
        today = date.today()
        due = []

        for plan in self.plans.values():
            if plan.status != DCAStatus.ACTIVE.value:
                continue

            try:
                next_date = datetime.strptime(plan.next_invest_date, '%Y-%m-%d').date()
                if next_date <= today:
                    due.append(plan)
            except Exception:
                continue

        return due

    def get_portfolio_summary(self, prices: Dict[str, float]) -> Dict:
        """获取整体定投组合摘要"""
        total_invested = 0
        total_value = 0
        plan_count = 0
        active_count = 0

        for plan in self.plans.values():
            if plan.total_shares > 0 and plan.code in prices:
                mv = plan.total_shares * prices[plan.code]
                total_invested += plan.total_invested
                total_value += mv
                plan_count += 1
            if plan.status == DCAStatus.ACTIVE.value:
                active_count += 1

        return {
            'total_invested': total_invested,
            'total_value': total_value,
            'total_pnl': total_value - total_invested,
            'pnl_pct': (total_value - total_invested) / total_invested if total_invested > 0 else 0,
            'plan_count': plan_count,
            'active_count': active_count,
            'avg_win_rate': self._calc_avg_win_rate()
        }

    def _calc_avg_win_rate(self) -> float:
        """计算平均胜率"""
        win_rates = []
        for plan in self.plans.values():
            if plan.invest_count > 0:
                win_rates.append(plan.profit_count / plan.invest_count)

        return sum(win_rates) / len(win_rates) if win_rates else 0

    # ========== 持久化 ==========

    def _save_plans(self):
        """保存计划"""
        try:
            data = {
                'timestamp': datetime.now().isoformat(),
                'plans': [
                    {
                        **p.__dict__,
                        'dca_type': p.dca_type,
                        'status': p.status
                    }
                    for p in self.plans.values()
                ],
                'records': {
                    pid: [
                        {
                            **r.__dict__,
                        }
                        for r in records
                    ]
                    for pid, records in self.invest_records.items()
                }
            }

            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[ERROR] Failed to save DCA plans: {e}")

    def _load_plans(self):
        """加载计划"""
        if not os.path.exists(self.config_path):
            return

        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            for pdata in data.get('plans', []):
                plan = DCAPlan(**pdata)
                self.plans[plan.plan_id] = plan

            self._plan_counter = len(self.plans)

        except Exception as e:
            print(f"[ERROR] Failed to load DCA plans: {e}")

    def export_records(self, plan_id: str, path: str = None) -> str:
        """导出定投记录"""
        records = self.get_invest_history(plan_id)
        if not records:
            return ""

        if path is None:
            path = f"dca_records_{plan_id}_{datetime.now().strftime('%Y%m%d')}.json"

        data = [r.__dict__ for r in records]
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        return path


class DCAScheduler:
    """
    定投调度器

    用于自动执行定投计划
    """

    def __init__(self, dca_manager: DCAManager = None):
        self.dca_manager = dca_manager or DCAManager()
        self.price_provider: Callable = None  # 获取价格的函数
        self.valuation_provider: Callable = None  # 获取估值的函数

    def set_price_provider(self, func: Callable):
        """设置价格提供者 (code) -> float"""
        self.price_provider = func

    def set_valuation_provider(self, func: Callable):
        """设置估值提供者 (code) -> (pe, pb)"""
        self.valuation_provider = func

    def run_daily_check(
        self,
        total_assets: float = 0,
        notify_callback: Callable = None
    ) -> Dict:
        """
        每日检查并执行到期的定投计划

        Args:
            total_assets: 当前总资产（用于仓位控制）
            notify_callback: 通知回调

        Returns:
            {plan_id: (success, message, record)}
        """
        results = {}
        due_plans = self.dca_manager.get_due_plans()

        for plan in due_plans:
            # 获取价格
            if self.price_provider:
                price = self.price_provider(plan.code)
            else:
                price = 0.0

            # 获取估值
            pe, pb = 0.0, 0.0
            if self.valuation_provider:
                pe, pb = self.valuation_provider(plan.code)

            # 执行定投
            success, msg, record = self.dca_manager.execute_invest(
                plan.plan_id, price, pe, pb, total_assets
            )

            results[plan.plan_id] = (success, msg, record)

            # 发送通知
            if notify_callback and success:
                notify_callback(plan, record)

        return results


def demo():
    """演示函数"""
    print("=" * 60)
    print("Snowball DCA (雪球定投) Demo")
    print("=" * 60)

    # 创建定投管理器
    manager = DCAManager()

    # 创建定投计划
    print("\n[Create Plans]")

    # 计划1: 定时定额定投
    plan1 = manager.create_plan(
        name="茅台定投",
        code="600519",
        name_full="贵州茅台",
        dca_type=DCAType.FIXED_AMOUNT.value,
        invest_amount=2000,
        frequency="weekly",
        weekday=5  # 周五
    )
    print(f"  Created plan 1: {plan1}")

    # 计划2: 估值智能定投
    plan2 = manager.create_plan(
        name="指数基金定投",
        code="510300",
        name_full="沪深300ETF",
        dca_type=DCAType.VALUATION_ADJUSTED.value,
        invest_amount=1000,
        frequency="monthly",
        day_of_month=1,
        enable_valuation=True
    )
    print(f"  Created plan 2: {plan2}")

    # 模拟定投执行
    print("\n[Execute Investments]")

    # 茅台定投
    success, msg, record = manager.execute_invest(
        plan1, current_price=1800.0, current_pe=35.0,
        current_total_assets=100000
    )
    print(f"  Plan 1: {success} - {msg}")

    # 再次定投茅台（测试成本更新）
    success, msg, record = manager.execute_invest(
        plan1, current_price=1850.0,
        current_total_assets=100000
    )
    print(f"  Plan 1 (2nd): {success} - {msg}")

    # 指数基金定投
    success, msg, record = manager.execute_invest(
        plan2, current_price=4.5, current_pe=12.0,
        current_total_assets=100000
    )
    print(f"  Plan 2: {success} - {msg}")

    # 获取持仓摘要
    print("\n[Position Summary]")
    summary = manager.get_position_summary(plan1, current_price=1820.0)
    for k, v in summary.items():
        print(f"  {k}: {v}")

    # 获取绩效
    print("\n[Performance]")
    perf = manager.get_performance(plan1, current_price=1820.0)
    if perf:
        print(f"  Total invested: ¥{perf.total_invested:,.2f}")
        print(f"  Current value: ¥{perf.current_value:,.2f}")
        print(f"  P&L: ¥{perf.total_pnl:,.2f} ({perf.pnl_pct:.2%})")
        print(f"  Avg cost: ¥{perf.avg_cost:.2f}")
        print(f"  Annualized return: {perf.annualized_return:.2%}")
        print(f"  Win rate: {perf.win_rate:.1%}")

    # 组合摘要
    print("\n[Portfolio Summary]")
    prices = {'600519': 1820.0, '510300': 4.6}
    portfolio = manager.get_portfolio_summary(prices)
    for k, v in portfolio.items():
        if isinstance(v, float):
            print(f"  {k}: {v:,.2f}" if 'pnl' not in k.lower() else f"  {k}: {v:.2%}")
        else:
            print(f"  {k}: {v}")

    # 估值比例演示
    print("\n[Valuation Calculator]")
    for pe in [8, 12, 20, 35, 50]:
        ratio = ValuationCalculator.get_invest_ratio(pe)
        pct = ValuationCalculator.get_pe_percentile(pe)
        print(f"  PE={pe}: 百分位={pct:.0f}%, 投入比例={ratio:.2f}")


if __name__ == '__main__':
    demo()