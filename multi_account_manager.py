"""
多账户管理模块 (Multi-Account Management)
支持：
1. 多个资金账户统一管理
2. 账户分组（按策略/产品/客户）
3. 账户间资金调拨
4. 账户绩效对比
5. 账户风险聚合
6. 账户配置持久化
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
import os
from collections import defaultdict

from live_trading import LiveCapitalManager, AccountStatus


class AccountType(Enum):
    """账户类型"""
    SIMULATION = "simulation"  # 模拟账户
    LIVE = "live"              # 实盘账户
    AGGREGATED = "aggregated"  # 聚合账户


class AccountGroup(Enum):
    """账户分组"""
    STRATEGY_A = "strategy_a"  # 策略A组
    STRATEGY_B = "strategy_b"  # 策略B组
    HEDGE = "hedge"            # 对冲组
    CORE = "core"              # 核心仓位组
    SATELLITE = "satellite"    # 卫星仓位组
    CUSTOM = "custom"          # 自定义分组


@dataclass
class AccountInfo:
    """账户信息"""
    account_id: str
    account_name: str
    account_type: str
    group: str
    initial_cash: float
    current_cash: float
    total_assets: float
    total_pnl: float
    total_pnl_pct: float
    position_pct: float
    status: str
    created_at: str
    updated_at: str
    config: Dict = field(default_factory=dict)


@dataclass
class TransferRecord:
    """资金调拨记录"""
    transfer_id: str
    from_account: str
    to_account: str
    amount: float
    timestamp: str
    reason: str
    status: str  # pending/completed/cancelled


class MultiAccountManager:
    """
    多账户管理器

    功能:
    - 账户CRUD操作
    - 账户分组管理
    - 资金调拨
    - 风险聚合
    - 绩效汇总
    - 配置持久化
    """

    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                'accounts',
                'account_config.json'
            )

        self.config_path = config_path
        self.accounts: Dict[str, LiveCapitalManager] = {}
        self.account_info: Dict[str, AccountInfo] = {}
        self.groups: Dict[str, List[str]] = defaultdict(list)  # group -> [account_ids]
        self.transfer_history: List[TransferRecord] = []
        self._transfer_counter = 0

        # 加载配置
        self._load_config()

    def _generate_account_id(self, prefix: str = "ACC") -> str:
        """生成账户ID"""
        now = datetime.now()
        counter = len(self.accounts) + 1
        return f"{prefix}{now.strftime('%Y%m%d')}{counter:03d}"

    def _generate_transfer_id(self) -> str:
        """生成调拨ID"""
        self._transfer_counter += 1
        return f"TRF{datetime.now().strftime('%Y%m%d%H%M%S')}{self._transfer_counter:03d}"

    # ========== 账户管理 ==========

    def create_account(
        self,
        name: str,
        account_type: str = AccountType.SIMULATION.value,
        group: str = AccountGroup.CUSTOM.value,
        initial_cash: float = 100000,
        config: Dict = None
    ) -> str:
        """
        创建新账户

        Returns:
            account_id
        """
        account_id = self._generate_account_id()

        # 创建资金管理器
        cm_config = config or {}
        cm = LiveCapitalManager(
            initial_cash=initial_cash,
            reserved_cash=cm_config.get('reserved_cash', 5000),
            max_position_pct=cm_config.get('max_position_pct', 0.80),
            max_single_position_pct=cm_config.get('max_single_position_pct', 0.20),
            max_drawdown_pct=cm_config.get('max_drawdown_pct', 0.15)
        )

        # 保存
        self.accounts[account_id] = cm
        self.account_info[account_id] = AccountInfo(
            account_id=account_id,
            account_name=name,
            account_type=account_type,
            group=group,
            initial_cash=initial_cash,
            current_cash=cm.cash,
            total_assets=cm.cash,
            total_pnl=0,
            total_pnl_pct=0,
            position_pct=0,
            status=AccountStatus.NORMAL.value,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat(),
            config=cm_config
        )

        # 添加到分组
        self.groups[group].append(account_id)

        # 保存配置
        self._save_config()

        return account_id

    def get_account(self, account_id: str) -> Optional[LiveCapitalManager]:
        """获取账户"""
        return self.accounts.get(account_id)

    def get_account_info(self, account_id: str) -> Optional[AccountInfo]:
        """获取账户信息"""
        return self.account_info.get(account_id)

    def delete_account(self, account_id: str) -> bool:
        """删除账户"""
        if account_id not in self.accounts:
            return False

        # 从分组移除
        group = self.account_info[account_id].group
        if account_id in self.groups[group]:
            self.groups[group].remove(account_id)

        # 删除
        del self.accounts[account_id]
        del self.account_info[account_id]

        # 保存配置
        self._save_config()

        return True

    def update_account_info(self, account_id: str, prices: Dict[str, float]):
        """更新账户信息"""
        if account_id not in self.accounts:
            return

        cm = self.accounts[account_id]
        info = self.account_info[account_id]
        balance = cm.get_account_balance(prices)
        positions = cm.get_positions(prices)

        info.current_cash = balance.cash
        info.total_assets = balance.total_assets
        info.total_pnl = balance.total_pnl
        info.total_pnl_pct = balance.total_pnl_pct
        info.position_pct = cm.get_total_position_pct(prices)
        info.status = cm.account_status.value
        info.updated_at = datetime.now().isoformat()

    def update_all_accounts(self, prices: Dict[str, float]):
        """更新所有账户信息"""
        for account_id in self.accounts:
            self.update_account_info(account_id, prices)

    # ========== 分组管理 ==========

    def get_accounts_by_group(self, group: str) -> List[str]:
        """获取分组内的账户"""
        return self.groups.get(group, [])

    def get_accounts_by_type(self, account_type: str) -> List[str]:
        """获取指定类型的所有账户"""
        return [
            aid for aid, info in self.account_info.items()
            if info.account_type == account_type
        ]

    def move_account_to_group(self, account_id: str, new_group: str) -> bool:
        """移动账户到新分组"""
        if account_id not in self.accounts:
            return False

        info = self.account_info[account_id]
        old_group = info.group

        # 从旧分组移除
        if account_id in self.groups[old_group]:
            self.groups[old_group].remove(account_id)

        # 添加到新分组
        self.groups[new_group].append(account_id)
        info.group = new_group

        self._save_config()
        return True

    # ========== 资金调拨 ==========

    def transfer(
        self,
        from_account: str,
        to_account: str,
        amount: float,
        reason: str = ""
    ) -> Tuple[bool, str]:
        """
        账户间资金调拨

        Returns:
            (成功标志, 消息)
        """
        if from_account not in self.accounts:
            return False, "源账户不存在"

        if to_account not in self.accounts:
            return False, "目标账户不存在"

        if amount <= 0:
            return False, "调拨金额必须为正"

        from_cm = self.accounts[from_account]
        to_cm = self.accounts[to_account]

        # 检查源账户资金
        available = from_cm.cash - from_cm.reserved_cash
        if amount > available:
            return False, f"源账户可用资金不足: ¥{available:.2f}"

        # 执行调拨
        from_cm.cash -= amount
        to_cm.cash += amount

        # 记录
        record = TransferRecord(
            transfer_id=self._generate_transfer_id(),
            from_account=from_account,
            to_account=to_account,
            amount=amount,
            timestamp=datetime.now().isoformat(),
            reason=reason,
            status='completed'
        )
        self.transfer_history.append(record)

        # 保存
        self._save_config()

        return True, f"调拨成功: ¥{amount:.2f} ({from_account} -> {to_account})"

    def get_transfer_history(
        self,
        from_account: str = None,
        to_account: str = None,
        limit: int = 100
    ) -> List[TransferRecord]:
        """获取调拨历史"""
        records = self.transfer_history

        if from_account:
            records = [r for r in records if r.from_account == from_account]
        if to_account:
            records = [r for r in records if r.to_account == to_account]

        return records[-limit:]

    # ========== 风险聚合 ==========

    def get_aggregated_risk(self, prices: Dict[str, float]) -> Dict:
        """
        获取聚合风险指标

        跨所有账户计算总风险
        """
        total_assets = 0
        total_market_value = 0
        total_cash = 0
        peak_assets = 0
        max_drawdown = 0
        total_position_value = defaultdict(float)

        for cm in self.accounts.values():
            balance = cm.get_account_balance(prices)
            total_assets += balance.total_assets
            total_market_value += balance.market_value
            total_cash += balance.cash
            peak_assets = max(peak_assets, cm.peak_assets)

            # 聚合持仓
            for code, pos in cm.positions.items():
                mv = pos['shares'] * prices.get(code, pos['avg_cost'])
                total_position_value[code] += mv

        # 计算总回撤
        if peak_assets > 0:
            max_drawdown = (peak_assets - total_assets) / peak_assets

        # 计算总仓位
        total_position_pct = total_market_value / total_assets if total_assets > 0 else 0

        # 单只仓位集中度
        position_concentration = {}
        for code, mv in total_position_value.items():
            pct = mv / total_market_value if total_market_value > 0 else 0
            position_concentration[code] = pct

        # 最大单只仓位
        max_concentration = max(position_concentration.values()) if position_concentration else 0

        return {
            'total_assets': total_assets,
            'total_market_value': total_market_value,
            'total_cash': total_cash,
            'total_position_pct': total_position_pct,
            'peak_assets': peak_assets,
            'max_drawdown': max_drawdown,
            'max_concentration': max_concentration,
            'position_concentration': position_concentration,
            'account_count': len(self.accounts)
        }

    def get_risk_by_group(self, group: str, prices: Dict[str, float]) -> Dict:
        """获取分组风险"""
        account_ids = self.get_accounts_by_group(group)
        if not account_ids:
            return {}

        total_assets = 0
        total_market_value = 0
        max_drawdown = 0

        for aid in account_ids:
            cm = self.accounts[aid]
            balance = cm.get_account_balance(prices)
            total_assets += balance.total_assets
            total_market_value += balance.market_value
            max_drawdown = max(max_drawdown, (cm.peak_assets - balance.total_assets) / cm.peak_assets if cm.peak_assets > 0 else 0)

        return {
            'group': group,
            'total_assets': total_assets,
            'total_market_value': total_market_value,
            'position_pct': total_market_value / total_assets if total_assets > 0 else 0,
            'max_drawdown': max_drawdown,
            'account_count': len(account_ids)
        }

    # ========== 绩效汇总 ==========

    def get_performance_summary(self, prices: Dict[str, float]) -> Dict:
        """获取整体绩效汇总"""
        self.update_all_accounts(prices)

        total_initial = sum(info.initial_cash for info in self.account_info.values())
        total_assets = sum(info.total_assets for info in self.account_info.values())
        total_pnl = sum(info.total_pnl for info in self.account_info.values())

        # 按账户类型汇总
        by_type = defaultdict(lambda: {'count': 0, 'total_assets': 0, 'total_pnl': 0})
        for info in self.account_info.values():
            by_type[info.account_type]['count'] += 1
            by_type[info.account_type]['total_assets'] += info.total_assets
            by_type[info.account_type]['total_pnl'] += info.total_pnl

        # 按分组汇总
        by_group = defaultdict(lambda: {'count': 0, 'total_assets': 0, 'total_pnl': 0})
        for info in self.account_info.values():
            by_group[info.group]['count'] += 1
            by_group[info.group]['total_assets'] += info.total_assets
            by_group[info.group]['total_pnl'] += info.total_pnl

        return {
            'total_initial': total_initial,
            'total_assets': total_assets,
            'total_pnl': total_pnl,
            'total_pnl_pct': total_pnl / total_initial if total_initial > 0 else 0,
            'account_count': len(self.accounts),
            'by_type': dict(by_type),
            'by_group': dict(by_group),
            'timestamp': datetime.now().isoformat()
        }

    def get_account_rankings(self, prices: Dict[str, float], metric: str = 'pnl_pct') -> List[Dict]:
        """获取账户排名"""
        self.update_all_accounts(prices)

        rankings = []
        for account_id, info in self.account_info.items():
            if metric == 'pnl_pct':
                value = info.total_pnl_pct
            elif metric == 'pnl':
                value = info.total_pnl
            elif metric == 'assets':
                value = info.total_assets
            else:
                value = 0

            rankings.append({
                'account_id': account_id,
                'account_name': info.account_name,
                'group': info.group,
                'metric': metric,
                'value': value
            })

        rankings.sort(key=lambda x: x['value'], reverse=True)
        return rankings

    # ========== 配置持久化 ==========

    def _save_config(self):
        """保存配置"""
        try:
            os.makedirs(os.path.dirname(self.config_path), exist_ok=True)

            data = {
                'timestamp': datetime.now().isoformat(),
                'accounts': [],
                'groups': dict(self.groups),
                'transfer_history': [
                    {
                        'transfer_id': r.transfer_id,
                        'from_account': r.from_account,
                        'to_account': r.to_account,
                        'amount': r.amount,
                        'timestamp': r.timestamp,
                        'reason': r.reason,
                        'status': r.status
                    }
                    for r in self.transfer_history[-500:]
                ]
            }

            for account_id, info in self.account_info.items():
                cm = self.accounts[account_id]

                # 保存账户状态
                account_data = {
                    'account_id': account_id,
                    'account_name': info.account_name,
                    'account_type': info.account_type,
                    'group': info.group,
                    'initial_cash': info.initial_cash,
                    'current_cash': cm.cash,
                    'frozen_cash': cm.frozen_cash,
                    'peak_assets': cm.peak_assets,
                    'positions': cm.positions,
                    'status': cm.account_status.value,
                    'config': info.config
                }
                data['accounts'].append(account_data)

            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

        except Exception as e:
            print(f"[ERROR] Failed to save config: {e}")

    def _load_config(self):
        """加载配置"""
        if not os.path.exists(self.config_path):
            return

        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 恢复账户
            for acc_data in data.get('accounts', []):
                account_id = acc_data['account_id']
                config = acc_data.get('config', {})

                cm = LiveCapitalManager(
                    initial_cash=acc_data['initial_cash'],
                    reserved_cash=config.get('reserved_cash', 5000),
                    max_position_pct=config.get('max_position_pct', 0.80),
                    max_single_position_pct=config.get('max_single_position_pct', 0.20),
                    max_drawdown_pct=config.get('max_drawdown_pct', 0.15)
                )

                cm.cash = acc_data.get('current_cash', acc_data['initial_cash'])
                cm.frozen_cash = acc_data.get('frozen_cash', 0)
                cm.peak_assets = acc_data.get('peak_assets', acc_data['initial_cash'])
                cm.positions = acc_data.get('positions', {})
                cm.account_status = AccountStatus(acc_data.get('status', 'normal'))

                self.accounts[account_id] = cm
                self.account_info[account_id] = AccountInfo(
                    account_id=account_id,
                    account_name=acc_data['account_name'],
                    account_type=acc_data['account_type'],
                    group=acc_data['group'],
                    initial_cash=acc_data['initial_cash'],
                    current_cash=cm.cash,
                    total_assets=cm.cash,
                    total_pnl=0,
                    total_pnl_pct=0,
                    position_pct=0,
                    status=cm.account_status.value,
                    created_at=datetime.now().isoformat(),
                    updated_at=datetime.now().isoformat(),
                    config=config
                )

            # 恢复分组
            self.groups = defaultdict(list, data.get('groups', {}))

            # 恢复调拨历史
            for rec in data.get('transfer_history', []):
                self.transfer_history.append(TransferRecord(
                    transfer_id=rec['transfer_id'],
                    from_account=rec['from_account'],
                    to_account=rec['to_account'],
                    amount=rec['amount'],
                    timestamp=rec['timestamp'],
                    reason=rec['reason'],
                    status=rec['status']
                ))

        except Exception as e:
            print(f"[ERROR] Failed to load config: {e}")

    # ========== 辅助函数 ==========

    def list_accounts(self, group: str = None, account_type: str = None) -> List[AccountInfo]:
        """列出账户"""
        accounts = list(self.account_info.values())

        if group:
            accounts = [a for a in accounts if a.group == group]
        if account_type:
            accounts = [a for a in accounts if a.account_type == account_type]

        return accounts

    def get_total_value(self, prices: Dict[str, float]) -> float:
        """获取总权益"""
        self.update_all_accounts(prices)
        return sum(info.total_assets for info in self.account_info.values())

    def get_account_status_summary(self) -> Dict:
        """获取账户状态汇总"""
        summary = defaultdict(lambda: {'count': 0, 'total_assets': 0})

        for info in self.account_info.values():
            summary[info.status]['count'] += 1
            summary[info.status]['total_assets'] += info.total_assets

        return dict(summary)


def demo():
    """演示函数"""
    print("=" * 60)
    print("Multi-Account Management Demo")
    print("=" * 60)

    # 创建多账户管理器
    manager = MultiAccountManager()

    # 创建多个账户
    print(f"\n[Create Accounts]")
    acc1 = manager.create_account(
        name="策略A模拟账户",
        account_type=AccountType.SIMULATION.value,
        group=AccountGroup.STRATEGY_A.value,
        initial_cash=100000
    )
    print(f"  Created: {acc1}")

    acc2 = manager.create_account(
        name="策略B模拟账户",
        account_type=AccountType.SIMULATION.value,
        group=AccountGroup.STRATEGY_B.value,
        initial_cash=50000
    )
    print(f"  Created: {acc2}")

    acc3 = manager.create_account(
        name="核心仓位实盘",
        account_type=AccountType.LIVE.value,
        group=AccountGroup.CORE.value,
        initial_cash=200000
    )
    print(f"  Created: {acc3}")

    # 账户操作
    print(f"\n[Account Operations]")
    cm1 = manager.get_account(acc1)
    cm1.execute_buy('600519', '贵州茅台', 1800, 100)

    cm2 = manager.get_account(acc2)
    cm2.execute_buy('000858', '五粮液', 150, 1000)

    # 资金调拨
    print(f"\n[Transfer]")
    ok, msg = manager.transfer(acc2, acc1, 10000, "策略调整")
    print(f"  Result: {ok}, {msg}")

    # 更新并获取信息
    prices = {'600519': 1850, '000858': 155}
    manager.update_all_accounts(prices)

    # 绩效汇总
    print(f"\n[Performance Summary]")
    summary = manager.get_performance_summary(prices)
    print(f"  Total assets: ¥{summary['total_assets']:,.2f}")
    print(f"  Total PnL: ¥{summary['total_pnl']:,.2f} ({summary['total_pnl_pct']:.1%})")
    print(f"  Account count: {summary['account_count']}")

    # 账户排名
    print(f"\n[Account Rankings]")
    rankings = manager.get_account_rankings(prices, 'pnl_pct')
    for i, r in enumerate(rankings, 1):
        print(f"  {i}. {r['account_name']}: {r['value']:.2%}")

    # 聚合风险
    print(f"\n[Aggregated Risk]")
    risk = manager.get_aggregated_risk(prices)
    print(f"  Total assets: ¥{risk['total_assets']:,.2f}")
    print(f"  Total position: {risk['total_position_pct']:.1%}")
    print(f"  Max drawdown: {risk['max_drawdown']:.1%}")
    print(f"  Max concentration: {risk['max_concentration']:.1%}")


if __name__ == '__main__':
    demo()