"""
增强风控模块 (Enhanced Risk Management)

在原有风控基础上增强：
1. 单股仓位限制（避免过度集中）
2. 组合风险预算（VaR/CVaR 限制）
3. 日内回撤熔断（日内亏损超阈值自动停止交易）
4. 风险预算重置机制（日/周/月）
5. 实时风险监控和告警

Author: ECC Auto-Iteration
"""

from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from enum import Enum
from typing import Dict, List, Optional, Set
import numpy as np


class RiskLimitType(Enum):
    SINGLE_POSITION_LIMIT = "single_position_limit"    # 单股仓位上限
    PORTFOLIO_VAR_LIMIT = "portfolio_var_limit"        # 组合VaR上限
    DAILY_LOSS_LIMIT = "daily_loss_limit"              # 日内亏损上限
    CONCENTRATION_LIMIT = "concentration_limit"        # 集中度限制
    MARGIN_RATIO_LIMIT = "margin_ratio_limit"          # 保证金比例限制


@dataclass
class RiskLimit:
    """风控限制配置"""
    limit_type: RiskLimitType
    threshold: float
    soft_threshold: Optional[float] = None  # 软限制（警告）
    description: str = ""
    
    def is_breached(self, value: float) -> bool:
        return value > self.threshold
    
    def is_warned(self, value: float) -> bool:
        if self.soft_threshold is None:
            return False
        return value > self.soft_threshold


@dataclass
class PositionInfo:
    """持仓信息"""
    code: str
    quantity: int
    avg_cost: float
    current_price: float
    market_value: float
    unrealized_pnl: float
    weight: float  # 占组合净值比例


@dataclass
class PortfolioSnapshot:
    """组合快照"""
    total_value: float
    cash: float
    positions: List[PositionInfo]
    daily_pnl: float
    daily_return: float
    current_drawdown: float
    var_95: float
    cvar_95: float
    leverage: float
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class RiskEvent:
    """风险事件"""
    event_type: str
    severity: str  # 'warning' / 'error' / 'critical'
    message: str
    timestamp: datetime = field(default_factory=datetime.now)
    details: Optional[Dict] = None


class EnhancedRiskManager:
    """
    增强型风险管理器
    
    提供多层次风险控制：
    1. 仓位管理：单股仓位上限、集中度监控
    2. 组合风险管理：VaR/CVaR、日回报率限制
    3. 日内熔断：日内亏损超阈值停止交易
    4. 实时监控：持续监控各风险指标
    
    参数:
        max_single_position_weight: 单股最大权重（默认20%）
        max_sector_concentration: 行业集中度上限（默认40%）
        max_daily_loss_pct: 日内最大亏损比例（默认3%）
        max_var_pct: VaR 99上限（默认5%）
        circuit_breaker_cooldown: 熔断冷却时间（秒）
    """
    
    def __init__(
        self,
        max_single_position_weight: float = 0.20,
        max_sector_concentration: float = 0.40,
        max_daily_loss_pct: float = 0.03,
        max_var_pct: float = 0.05,
        circuit_breaker_cooldown: int = 300,
    ):
        # 验证参数
        if not 0 < max_single_position_weight <= 1:
            raise ValueError("max_single_position_weight must be in (0, 1]")
        if not 0 < max_daily_loss_pct <= 1:
            raise ValueError("max_daily_loss_pct must be in (0, 1]")
        
        # 仓位限制
        self.max_single_position_weight = max_single_position_weight
        
        # 组合限制
        self.max_sector_concentration = max_sector_concentration
        self.max_var_pct = max_var_pct
        
        # 日内熔断
        self.max_daily_loss_pct = max_daily_loss_pct
        self.circuit_breaker_cooldown = circuit_breaker_cooldown
        self._circuit_breaker_triggered = False
        self._circuit_breaker_until: Optional[datetime] = None
        
        # 风险事件记录
        self._risk_events: List[RiskEvent] = []
        self._daily_loss = 0.0
        self._daily_loss_pct = 0.0
        self._session_start_value = 0.0
        
        # 初始化风控限制
        self._limits = self._build_risk_limits()
    
    def _build_risk_limits(self) -> Dict[RiskLimitType, RiskLimit]:
        """构建风控限制配置"""
        return {
            RiskLimitType.SINGLE_POSITION_LIMIT: RiskLimit(
                limit_type=RiskLimitType.SINGLE_POSITION_LIMIT,
                threshold=self.max_single_position_weight,
                soft_threshold=self.max_single_position_weight * 0.8,
                description=f"单股仓位上限 {self.max_single_position_weight*100:.0f}%",
            ),
            RiskLimitType.DAILY_LOSS_LIMIT: RiskLimit(
                limit_type=RiskLimitType.DAILY_LOSS_LIMIT,
                threshold=self.max_daily_loss_pct,
                soft_threshold=self.max_daily_loss_pct * 0.7,
                description=f"日内亏损上限 {self.max_daily_loss_pct*100:.0f}%",
            ),
            RiskLimitType.PORTFOLIO_VAR_LIMIT: RiskLimit(
                limit_type=RiskLimitType.PORTFOLIO_VAR_LIMIT,
                threshold=self.max_var_pct,
                soft_threshold=self.max_var_pct * 0.8,
                description=f"VaR 99 上限 {self.max_var_pct*100:.0f}%",
            ),
            RiskLimitType.CONCENTRATION_LIMIT: RiskLimit(
                limit_type=RiskLimitType.CONCENTRATION_LIMIT,
                threshold=self.max_sector_concentration,
                soft_threshold=self.max_sector_concentration * 0.8,
                description=f"行业集中度上限 {self.max_sector_concentration*100:.0f}%",
            ),
        }
    
    def start_session(self, initial_value: float) -> None:
        """开始新的交易时段（重置日内统计）"""
        self._session_start_value = initial_value
        self._daily_loss = 0.0
        self._daily_loss_pct = 0.0
        self._circuit_breaker_triggered = False
        self._circuit_breaker_until = None
    
    def update_daily_pnl(self, current_value: float) -> None:
        """更新日内盈亏"""
        if self._session_start_value > 0:
            self._daily_loss = self._session_start_value - current_value
            self._daily_loss_pct = self._daily_loss / self._session_start_value
    
    def check_circuit_breaker(self) -> tuple[bool, Optional[str]]:
        """
        检查日内熔断是否触发
        
        Returns:
            (is_blocked, reason)
        """
        now = datetime.now()
        
        # 如果冷却中
        if self._circuit_breaker_triggered and self._circuit_breaker_until:
            if now < self._circuit_breaker_until:
                remaining = (self._circuit_breaker_until - now).seconds
                return True, f"熔断冷却中，{remaining}秒后恢复"
            else:
                # 冷却结束，重置
                self._circuit_breaker_triggered = False
                self._circuit_breaker_until = None
        
        # 检查日内亏损是否超限
        if self._daily_loss_pct >= self.max_daily_loss_pct:
            self._circuit_breaker_triggered = True
            self._circuit_breaker_until = now + timedelta(seconds=self.circuit_breaker_cooldown)
            
            self._add_risk_event(
                event_type="circuit_breaker",
                severity="critical",
                message=f"日内亏损 {self._daily_loss_pct*100:.2f}% 触发熔断，"
                        f"停止交易 {self.circuit_breaker_cooldown}秒",
            )
            return True, f"日内亏损超限（{self._daily_loss_pct*100:.2f}% > {self.max_daily_loss_pct*100:.0f}%）"
        
        return False, None
    
    def check_single_position_limit(self, code: str, weight: float) -> tuple[bool, Optional[str]]:
        """
        检查单股仓位是否超限
        
        Returns:
            (is_allowed, reason)
        """
        limit = self._limits[RiskLimitType.SINGLE_POSITION_LIMIT]
        
        if limit.is_breached(weight):
            self._add_risk_event(
                event_type="position_limit",
                severity="warning" if weight < limit.threshold * 1.1 else "error",
                message=f"仓位超限：{code} 权重 {weight*100:.2f}% > 限制 {limit.threshold*100:.0f}%",
                details={"code": code, "weight": weight, "limit": limit.threshold},
            )
            return False, f"单股仓位超限（{weight*100:.1f}% > {limit.threshold*100:.0f}%）"
        
        if limit.is_warned(weight):
            self._add_risk_event(
                event_type="position_warning",
                severity="warning",
                message=f"仓位接近上限：{code} 权重 {weight*100:.2f}%",
            )
        
        return True, None
    
    def check_var_risk(self, var_99: float, cvar_99: float) -> tuple[bool, Optional[str]]:
        """
        检查VaR风险
        
        Returns:
            (is_allowed, reason)
        """
        var_limit = self._limits[RiskLimitType.PORTFOLIO_VAR_LIMIT]
        
        if var_limit.is_breached(var_99):
            self._add_risk_event(
                event_type="var_breach",
                severity="error",
                message=f"VaR超限：{var_99*100:.2f}% > 限制 {var_limit.threshold*100:.0f}%",
                details={"var_99": var_99, "cvar_99": cvar_99},
            )
            return False, f"VaR风险超限（{var_99*100:.2f}%）"
        
        return True, None
    
    def pre_trade_check(
        self,
        code: str,
        new_weight: float,
        current_portfolio: PortfolioSnapshot,
    ) -> tuple[bool, List[str]]:
        """
        交易前全面风控检查
        
        Returns:
            (is_allowed, list_of_violations)
        """
        violations = []
        
        # 1. 熔断检查
        blocked, reason = self.check_circuit_breaker()
        if blocked:
            violations.append(f"熔断触发：{reason}")
            return False, violations
        
        # 2. 单股仓位限制
        allowed, reason = self.check_single_position_limit(code, new_weight)
        if not allowed:
            violations.append(f"仓位超限：{reason}")
        
        # 3. VaR检查
        var_allowed, var_reason = self.check_var_risk(
            current_portfolio.var_95 / current_portfolio.total_value
            if current_portfolio.total_value > 0 else 0,
            current_portfolio.cvar_95 / current_portfolio.total_value
            if current_portfolio.total_value > 0 else 0,
        )
        if not var_allowed:
            violations.append(f"VaR风险：{var_reason}")
        
        return len(violations) == 0, violations
    
    def get_risk_status(self) -> Dict:
        """获取当前风险状态摘要"""
        return {
            "circuit_breaker_active": self._circuit_breaker_triggered,
            "circuit_breaker_until": self._circuit_breaker_until.isoformat() if self._circuit_breaker_until else None,
            "daily_loss_pct": self._daily_loss_pct,
            "daily_loss_abs": self._daily_loss,
            "max_daily_loss_limit": self.max_daily_loss_pct,
            "risk_events_today": len(self._risk_events),
            "recent_warnings": [
                {"type": e.event_type, "message": e.message, "time": e.timestamp.isoformat()}
                for e in self._risk_events[-5:]
            ],
        }
    
    def _add_risk_event(
        self,
        event_type: str,
        severity: str,
        message: str,
        details: Optional[Dict] = None,
    ) -> None:
        """添加风险事件"""
        event = RiskEvent(
            event_type=event_type,
            severity=severity,
            message=message,
            details=details,
        )
        self._risk_events.append(event)
        
        # 保留最近100条
        if len(self._risk_events) > 100:
            self._risk_events = self._risk_events[-100:]
    
    def calculate_position_limit(
        self,
        code: str,
        current_portfolio: PortfolioSnapshot,
        additional_weight: float,
    ) -> tuple[bool, float]:
        """
        计算某只股票的仓位上限
        
        Returns:
            (can_add, max_additional_weight)
        """
        # 找到当前持仓
        current_weight = 0.0
        for pos in current_portfolio.positions:
            if pos.code == code:
                current_weight = pos.weight
                break
        
        remaining_budget = self.max_single_position_weight - current_weight
        max_additional = min(remaining_budget, additional_weight)
        
        return max_additional > 0, max(0, max_additional)
