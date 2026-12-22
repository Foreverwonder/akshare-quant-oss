"""
雪球结构与收益凭证策略模块 (Snowball & Benefit Certificate)

雪球结构期权策略:
- 敲入障碍期权 (Knock-in Barrier Option)
- 敲出障碍期权 (Knock-out Barrier Option)
- 包含雪球结构的收益计算

收益凭证策略:
- 固定收益凭证 (Fixed Return Certificate)
- 浮动收益凭证 (Floating Return Certificate)
- 保本/部分保本结构

Phase 3: 雪球/收益凭证优化
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import pandas as pd
import numpy as np

# 尝试导入akshare
_akshare_available = False
try:
    import akshare as ak
    _akshare_available = True
except ImportError:
    pass


# ========== 雪球结构常量 ==========

class SnowballType(Enum):
    """雪球结构类型"""
    KNOCK_IN = "knock_in"      # 敲入式雪球 (最常见)
    KNOCK_OUT = "knock_out"    # 敲出式雪球
    DOUBLE_BARRIER = "double_barrier"  # 双障碍雪球


class BarrierStatus(Enum):
    """障碍状态"""
    ACTIVE = "active"          # 未触及任何障碍
    KNOCKED_IN = "knocked_in"  # 已敲入
    KNOCKED_OUT = "knocked_out"  # 已敲出
    EXPIRED = "expired"        # 到期


# ========== 数据结构 ==========

@dataclass
class SnowballContract:
    """雪球合约"""
    underlying_code: str           # 标的代码 (如 '510050' 上证50ETF)
    underlying_name: str           # 标的名称
    strike_price: float           # 执行价格/初始价格
    knock_in_price: float          # 敲入价格 (障碍价格)
    knock_out_price: float        # 敲出价格 (障碍价格)
    knock_in_barrier: float       # 敲入障碍比例 (如 0.75 表示下跌25%敲入)
    knock_out_barrier: float      # 敲出障碍比例 (如 1.05 表示上涨5%敲出)
    coupon_rate: float            # 年化票息率 (如 0.15 表示15%)
    participation_rate: float      # 参与率 (如 1.0 表示100%参与上涨)
    expire_date: str              # 到期日
    tenor_days: int               # 期限天数
    current_price: float = 0.0    # 当前标的价格
    current_status: BarrierStatus = BarrierStatus.ACTIVE
    days_held: int = 0           # 持有天数
    highest_price: float = 0.0    # 持有期间最高价
    lowest_price: float = float('inf')  # 持有期间最低价


@dataclass
class BenefitCertificateContract:
    """收益凭证合约"""
    code: str                     # 凭证代码
    name: str                     # 凭证名称
    principal: float              # 本金
    guaranteed_return: float      # 保本收益率 (0表示不保本)
    expected_return: float        # 预期收益率
    reference_index: str          # 参考指数/标的
    index_level: float           # 期初指数水平
    current_index_level: float   # 当前指数水平
    participation_rate: float    # 参与率
    expire_date: str             # 到期日
    tenor_days: int              # 期限天数
    actual_return: float = 0.0   # 实际收益率
    days_held: int = 0          # 持有天数
    is_active: bool = True       # 是否有效


@dataclass
class SnowballPnL:
    """雪球损益计算结果"""
    initial_investment: float     # 初始投资
    current_value: float          # 当前价值
    total_pnl: float             # 总损益
    total_pnl_pct: float         # 总损益百分比
    coupon_earned: float         # 已赚取票息
    pending_coupon: float        # 待赚取票息
    knock_in_event: bool          # 是否发生敲入
    knock_out_event: bool         # 是否发生敲出
    current_status: BarrierStatus # 当前状态
    annualized_yield: float       # 年化收益率


@dataclass
class BenefitCertificatePnL:
    """收益凭证损益计算结果"""
    principal: float              # 本金
    current_value: float          # 当前价值
    guaranteed_return: float      # 保本收益
    floating_return: float        # 浮动收益
    total_return: float           # 总收益
    total_return_pct: float       # 总收益百分比
    annualized_yield: float       # 年化收益率
    is_principal_protected: bool  # 是否保本


# ========== 雪球期权定价 (近似) ==========

class BlackScholes:
    """Black-Scholes期权定价"""

    @staticmethod
    def d1_d2(S, K, T, r, sigma):
        """计算d1和d2"""
        if T <= 0 or sigma <= 0:
            return 0, 0
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        return d1, d2

    @staticmethod
    def call_price(S, K, T, r, sigma):
        """看涨期权价格"""
        from scipy.stats import norm
        if T <= 0:
            return max(S - K, 0)
        d1, d2 = BlackScholes.d1_d2(S, K, T, r, sigma)
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

    @staticmethod
    def put_price(S, K, T, r, sigma):
        """看跌期权价格"""
        from scipy.stats import norm
        if T <= 0:
            return max(K - S, 0)
        d1, d2 = BlackScholes.d1_d2(S, K, T, r, sigma)
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    @staticmethod
    def barrier_call_price(S, K, H, T, r, sigma, knock_type='up'):
        """
        障碍期权近似价格 (解析解)
        S: 标的价格, K: 执行价, H: 障碍价格
        T: 剩余期限, r: 无风险利率, sigma: 波动率
        knock_type: 'up' 向上障碍, 'down' 向下障碍
        """
        from scipy.stats import norm

        if T <= 0:
            return 0

        # 标准化
        H = H / S  # 相对障碍
        K_norm = K / S  # 相对执行价

        if knock_type == 'down':
            # 向下敲出看涨期权 (Down-and-Out Call)
            if S <= H:
                return 0  # 已敲出

            # 近似公式
            lambda_ = (r + 0.5 * sigma**2) / sigma**2
            epsilon = 2 * lambda_ - 1

            # Rice公式近似
            h1 = (np.log(H / K_norm) + (2 * r / sigma**2 + 0.5) * sigma**2 * T) / (sigma * np.sqrt(T))
            h2 = h1 - sigma * np.sqrt(T)

            # 障碍未触及时的价值
            call = BlackScholes.call_price(S, K, T, r, sigma)

            # 敲出概率
            p_knockout = np.exp(-2 * r * np.log(H / S) / sigma**2) if sigma > 0 else 0

            # 近似障碍期权价值
            return call * (1 - p_knockout)
        else:
            # 向上敲出看涨期权 (Up-and-Out Call)
            if S >= H:
                return 0  # 已敲出

            lambda_ = (r + 0.5 * sigma**2) / sigma**2
            p_knockout = np.exp(-2 * r * np.log(H / S) / sigma**2) if sigma > 0 else 0

            call = BlackScholes.call_price(S, K, T, r, sigma)
            return call * (1 - p_knockout)


# ========== 雪球结构分析器 ==========

class SnowballAnalyzer:
    """
    雪球结构分析器

    功能:
    1. 雪球结构损益计算
    2. 敲入/敲出条件判断
    3. 情景分析
    4. 希腊字母计算
    """

    def __init__(self):
        self.bs = BlackScholes()

    def create_snowball_contract(
        self,
        underlying_code: str,
        underlying_name: str,
        current_price: float,
        knock_in_barrier: float = 0.75,     # 默认下跌25%敲入
        knock_out_barrier: float = 1.05,     # 默认上涨5%敲出
        coupon_rate: float = 0.15,           # 默认15%年化票息
        participation_rate: float = 1.0,     # 默认100%参与
        tenor_days: int = 365               # 默认1年期
    ) -> SnowballContract:
        """创建雪球合约"""

        knock_in_price = current_price * knock_in_barrier
        knock_out_price = current_price * knock_out_barrier

        return SnowballContract(
            underlying_code=underlying_code,
            underlying_name=underlying_name,
            strike_price=current_price,
            knock_in_price=knock_in_price,
            knock_out_price=knock_out_price,
            knock_in_barrier=knock_in_barrier,
            knock_out_barrier=knock_out_barrier,
            coupon_rate=coupon_rate,
            participation_rate=participation_rate,
            expire_date=(datetime.now() + timedelta(days=tenor_days)).strftime('%Y-%m-%d'),
            tenor_days=tenor_days,
            current_price=current_price,
            highest_price=current_price,
            lowest_price=current_price
        )

    def update_contract_status(
        self,
        contract: SnowballContract,
        new_price: float,
        current_date: str = None
    ) -> SnowballContract:
        """
        更新雪球合约状态

        判断:
        1. 是否敲出 (价格触及上障碍)
        2. 是否敲入 (价格触及下障碍)
        3. 计算每日票息
        """
        contract.current_price = new_price
        contract.days_held += 1

        # 更新高低价格
        if new_price > contract.highest_price:
            contract.highest_price = new_price
        if new_price < contract.lowest_price:
            contract.lowest_price = new_price

        # 检查敲出
        if new_price >= contract.knock_out_price:
            if contract.current_status == BarrierStatus.ACTIVE:
                contract.current_status = BarrierStatus.KNOCKED_OUT
                return contract

        # 检查敲入
        if new_price <= contract.knock_in_price:
            if contract.current_status == BarrierStatus.ACTIVE:
                contract.current_status = BarrierStatus.KNOCKED_IN
                return contract

        return contract

    def calculate_pnl(
        self,
        contract: SnowballContract,
        current_price: float = None,
        include_pending_coupon: bool = True
    ) -> SnowballPnL:
        """
        计算雪球结构损益

        雪球收益结构:
        - 敲出: 获得票息 (按持有天数计算)
        - 未敲入未敲出到期: 获得全部票息
        - 敲入后未敲出到期: 承担标的下跌损失，但获得票息
        - 敲入后标的价格回升敲出: 获得持有期票息，承担损失
        """

        if current_price is None:
            current_price = contract.current_price

        S0 = contract.strike_price  # 初始价格
        S = current_price            # 当前价格

        # 每日票息
        daily_coupon = contract.coupon_rate / 365

        # 已赚取票息 (按持有天数)
        coupon_earned = daily_coupon * contract.days_held * contract.participation_rate

        # 待赚取票息 (如果继续持有到期末)
        remaining_days = contract.tenor_days - contract.days_held
        pending_coupon = daily_coupon * remaining_days * contract.participation_rate

        # 根据状态计算损益
        if contract.current_status == BarrierStatus.KNOCKED_OUT:
            # 敲出: 获得已赚取票息
            total_pnl_pct = coupon_earned
            current_value = 1 + total_pnl_pct  # 以1为单位的价值

        elif contract.current_status == BarrierStatus.KNOCKED_IN:
            # 敲入: 承担标的价格损失 + 已赚取票息
            price_loss_pct = (S - S0) / S0
            total_pnl_pct = price_loss_pct + coupon_earned
            current_value = 1 + total_pnl_pct

        elif contract.current_status == BarrierStatus.EXPIRED:
            # 到期: 获得全部票息
            total_pnl_pct = contract.coupon_rate * contract.tenor_days / 365 * contract.participation_rate
            current_value = 1 + total_pnl_pct

        else:  # ACTIVE
            # 未触及障碍: 计算潜在损益
            if include_pending_coupon:
                # 乐观情况: 获得全部票息
                total_pnl_pct = coupon_earned + pending_coupon
            else:
                total_pnl_pct = coupon_earned

            current_value = 1 + total_pnl_pct

        # 年化收益率
        if contract.days_held > 0:
            ann_yield = total_pnl_pct * 365 / contract.days_held
        else:
            ann_yield = 0

        return SnowballPnL(
            initial_investment=1.0,
            current_value=current_value,
            total_pnl=total_pnl_pct,
            total_pnl_pct=total_pnl_pct * 100,
            coupon_earned=coupon_earned,
            pending_coupon=pending_coupon if include_pending_coupon and contract.current_status == BarrierStatus.ACTIVE else 0,
            knock_in_event=contract.current_status == BarrierStatus.KNOCKED_IN,
            knock_out_event=contract.current_status == BarrierStatus.KNOCKED_OUT,
            current_status=contract.current_status,
            annualized_yield=ann_yield * 100
        )

    def scenario_analysis(
        self,
        contract: SnowballContract,
        price_range: Tuple[float, float] = None,
        steps: int = 20
    ) -> List[Dict]:
        """
        情景分析 - 在不同标的价格下的损益

        返回:
        - 不同价格情景
        - 对应损益
        - 状态变化
        """
        if price_range is None:
            # 默认范围: 初始价格的60% - 120%
            low = contract.strike_price * 0.6
            high = contract.strike_price * 1.2
        else:
            low, high = price_range

        prices = np.linspace(low, high, steps)
        scenarios = []

        for price in prices:
            # 模拟更新状态
            test_contract = SnowballContract(
                underlying_code=contract.underlying_code,
                underlying_name=contract.underlying_name,
                strike_price=contract.strike_price,
                knock_in_price=contract.knock_in_price,
                knock_out_price=contract.knock_out_price,
                knock_in_barrier=contract.knock_in_barrier,
                knock_out_barrier=contract.knock_out_barrier,
                coupon_rate=contract.coupon_rate,
                participation_rate=contract.participation_rate,
                expire_date=contract.expire_date,
                tenor_days=contract.tenor_days,
                current_price=price,
                days_held=contract.tenor_days  # 假设到期
            )

            # 判断状态
            if price >= contract.knock_out_price:
                test_contract.current_status = BarrierStatus.KNOCKED_OUT
            elif price <= contract.knock_in_price:
                test_contract.current_status = BarrierStatus.KNOCKED_IN
            else:
                test_contract.current_status = BarrierStatus.EXPIRED

            pnl = self.calculate_pnl(test_contract, price, include_pending_coupon=False)

            scenarios.append({
                'price': round(price, 2),
                'price_change_pct': round((price / contract.strike_price - 1) * 100, 2),
                'pnl_pct': round(pnl.total_pnl_pct, 2),
                'status': pnl.current_status.value,
                'coupon_earned': round(pnl.coupon_earned * 100, 2)
            })

        return scenarios

    def calculate_break_even(self, contract: SnowballContract) -> Dict:
        """
        计算雪球的盈亏平衡点
        """
        # 盈亏平衡: 收益 = 损失
        # 对于雪球，盈亏平衡通常发生在标的大幅下跌后

        # 票息收益
        total_coupon = contract.coupon_rate * contract.tenor_days / 365

        # 盈亏平衡时，价格需要下跌多少
        break_even_price = contract.strike_price * (1 - total_coupon)

        return {
            'break_even_price': round(break_even_price, 2),
            'break_even_change_pct': round((break_even_price / contract.strike_price - 1) * 100, 2),
            'total_coupon': round(total_coupon * 100, 2),
            'max_loss_potential': -100  # 理论上最大损失是标的全部损失
        }

    def calculate_greeks(self, contract: SnowballContract) -> Dict:
        """
        计算雪球结构的希腊字母 (近似)
        """
        S = contract.current_price
        K = contract.strike_price
        T = (contract.tenor_days - contract.days_held) / 365
        r = 0.03  # 无风险利率
        sigma = 0.20  # 假设20%波动率

        # 雪球的Delta等价于标的的Delta
        # 雪球是做多标的 + 卖出看涨期权(支付票息) + 买入看跌期权(保护)

        # 简化的Greeks计算
        if T > 0:
            put_price = self.bs.put_price(S, K, T, r, sigma)
            call_price = self.bs.call_price(S, K, T, r, sigma)
        else:
            put_price = max(K - S, 0)
            call_price = max(S - K, 0)

        return {
            'delta': round(S / K, 4),  # 近似Delta
            'gamma': 0,  # 障碍期权gamma复杂
            'theta': round(-contract.coupon_rate / 365 * contract.participation_rate, 4),
            'vega': round((put_price - call_price) / 100, 4),
            'rho': 0
        }


# ========== 收益凭证分析器 ==========

class BenefitCertificateAnalyzer:
    """
    收益凭证分析器

    收益凭证类型:
    1. 固定收益凭证: 到期获得固定收益
    2. 浮动收益凭证: 收益与标的表现挂钩
    3. 保本结构: 本金保护 + 浮动收益
    """

    def calculate_fixed_return(
        self,
        principal: float,
        rate: float,
        days_held: int
    ) -> BenefitCertificatePnL:
        """
        计算固定收益凭证损益
        """
        total_return = rate * principal * days_held / 365
        total_return_pct = rate * days_held / 365 * 100

        return BenefitCertificatePnL(
            principal=principal,
            current_value=principal + total_return,
            guaranteed_return=total_return,
            floating_return=0,
            total_return=total_return,
            total_return_pct=total_return_pct,
            annualized_yield=rate * 365 / days_held * 100 if days_held > 0 else 0,
            is_principal_protected=True
        )

    def calculate_floating_return(
        self,
        principal: float,
        reference_index: str,
        initial_index: float,
        current_index: float,
        participation_rate: float,
        days_held: int,
        tenor_days: int
    ) -> BenefitCertificatePnL:
        """
        计算浮动收益凭证损益

        收益公式: min(participation_rate * (current/initial - 1), cap)
        """
        index_change_pct = (current_index / initial_index - 1) if initial_index > 0 else 0
        floating_return = participation_rate * index_change_pct

        is_principal_protected = floating_return >= 0

        total_return = principal * floating_return
        total_return_pct = floating_return * 100

        return BenefitCertificatePnL(
            principal=principal,
            current_value=principal * (1 + floating_return),
            guaranteed_return=0,
            floating_return=floating_return,
            total_return=total_return,
            total_return_pct=total_return_pct,
            annualized_yield=floating_return * 365 / days_held * 100 if days_held > 0 else 0,
            is_principal_protected=is_principal_protected
        )

    def calculate_participation_return(
        self,
        principal: float,
        reference_index: str,
        initial_index: float,
        current_index: float,
        participation_rate: float,
        guaranteed_return: float,
        days_held: int,
        tenor_days: int
    ) -> BenefitCertificatePnL:
        """
        计算参与型收益凭证损益

        结构: 保底收益 + 参与标的上涨
        """
        index_change_pct = (current_index / initial_index - 1) if initial_index > 0 else 0

        # 保底收益
        guaranteed = principal * guaranteed_return * days_held / 365

        # 浮动收益
        floating = principal * participation_rate * max(index_change_pct, 0)  # 上涨才参与

        is_principal_protected = guaranteed_return > 0 or index_change_pct >= 0

        total_return = guaranteed + floating
        total_return_pct = (total_return / principal) * 100

        return BenefitCertificatePnL(
            principal=principal,
            current_value=principal + total_return,
            guaranteed_return=guaranteed,
            floating_return=floating,
            total_return=total_return,
            total_return_pct=total_return_pct,
            annualized_yield=(total_return / principal) * 365 / days_held * 100 if days_held > 0 else 0,
            is_principal_protected=is_principal_protected
        )

    def scenario_analysis(
        self,
        principal: float,
        initial_index: float,
        participation_rate: float,
        guaranteed_return: float,
        tenor_days: int,
        price_range: Tuple[float, float] = None,
        steps: int = 20
    ) -> List[Dict]:
        """
        情景分析
        """
        if price_range is None:
            low = initial_index * 0.7
            high = initial_index * 1.3
        else:
            low, high = price_range

        prices = np.linspace(low, high, steps)
        scenarios = []

        for price in prices:
            index_change_pct = (price / initial_index - 1) * 100

            # 计算收益
            guaranteed = principal * guaranteed_return * tenor_days / 365
            floating = principal * participation_rate * max(index_change_pct / 100, 0)
            total_return = guaranteed + floating
            total_return_pct = (total_return / principal) * 100

            scenarios.append({
                'index_level': round(price, 2),
                'index_change_pct': round(index_change_pct, 2),
                'guaranteed_return': round(guaranteed, 2),
                'floating_return': round(floating, 2),
                'total_return_pct': round(total_return_pct, 2),
                'total_value': round(principal + total_return, 2)
            })

        return scenarios


# ========== 合约数据获取 ==========

class ContractDataFetcher:
    """
    合约数据获取
    用于获取雪球/收益凭证相关数据
    """

    # 常见的雪球标的ETF
    COMMON_SNOWBALL_UNDERLYINGS = {
        '510050': ('上证50ETF', '510050'),
        '510300': ('沪深300ETF', '510300'),
        '510500': ('中证500ETF', '510500'),
        '159915': ('创业板ETF', '159915'),
        '588000': ('科创50ETF', '588000'),
        '512000': ('证券ETF', '512000'),
        '512880': ('券商ETF', '512880'),
        '512100': ('纳指ETF', '512100'),
    }

    @staticmethod
    def get_etf_price(code: str) -> Optional[float]:
        """获取ETF当前价格"""
        if not _akshare_available:
            return None

        try:
            if code == '510050':
                df = ak.etf_hist_sina(symbol='sz510050')
            elif code == '510300':
                df = ak.etf_hist_sina(symbol='sh510300')
            else:
                df = ak.etf_hist_sina(symbol=code)

            if df is not None and not df.empty:
                return float(df.iloc[-1]['close'])
        except Exception:
            pass

        return None

    @staticmethod
    def get_etf_historical(
        code: str,
        days: int = 60
    ) -> Optional[pd.DataFrame]:
        """获取ETF历史数据"""
        if not _akshare_available:
            return None

        try:
            if code == '510050':
                df = ak.stock_zh_index_daily(symbol='sh000001')
            else:
                df = ak.etf_hist_sina(symbol=code)

            if df is not None and not df.empty:
                return df.tail(days)
        except Exception:
            pass

        return None

    @staticmethod
    def get_index_components(index_code: str = '000300') -> List[str]:
        """
        获取指数成分股

        000300: 沪深300
        000016: 上证50
        000905: 中证500
        """
        if not _akshare_available:
            return []

        try:
            if index_code == '000300':
                df = ak.index_zh_a_hist(indicator='沪深300')
            else:
                df = ak.index_zh_a_hist(indicator='中证500')

            if df is not None and not df.empty:
                return df['代码'].tolist()[:50]
        except Exception:
            pass

        return []

    @staticmethod
    def calculate_volatility(code: str, days: int = 60) -> Optional[float]:
        """计算ETF波动率"""
        df = ContractDataFetcher.get_etf_historical(code, days)
        if df is None or len(df) < 20:
            return 0.20  # 默认20%

        try:
            returns = df['close'].pct_change().dropna()
            volatility = returns.std() * np.sqrt(252)
            return float(volatility)
        except Exception:
            return 0.20

    @staticmethod
    def get_snowball_quote(underlying: str = '510050') -> Dict:
        """
        获取雪球结构的实时参考价格

        返回:
        - current_price: 当前标的价格
        - volatility: 历史波动率
        - suggested_knock_in: 建议敲入障碍
        - suggested_knock_out: 建议敲出障碍
        - suggested_coupon: 建议票息率
        """
        current_price = ContractDataFetcher.get_etf_price(underlying)
        volatility = ContractDataFetcher.calculate_volatility(underlying, 60)

        if current_price is None:
            current_price = 3.0  # 默认价格
        if volatility is None:
            volatility = 0.20

        # 基于波动率和建议票息
        # 票息 ≈ 波动率 * 参与率 * 调节因子
        base_coupon = volatility * 0.8  # 基础票息约等于波动率

        return {
            'underlying_code': underlying,
            'underlying_name': ContractDataFetcher.COMMON_SNOWBALL_UNDERLYINGS.get(underlying, (underlying, ''))[0],
            'current_price': round(current_price, 3),
            'volatility': round(volatility * 100, 1),
            'suggested_knock_in': 0.75,  # 默认下跌25%
            'suggested_knock_out': round(1 + volatility * 0.5, 2),  # 波动率的0.5倍
            'suggested_coupon': round(base_coupon * 100, 1),
            'suggested_participation': 1.0  # 100%参与
        }


# ========== 演示函数 ==========

def demo():
    """演示"""
    print("=" * 60)
    print("Snowball & Benefit Certificate Demo")
    print("=" * 60)

    # 雪球分析
    print("\n[雪球结构分析]")
    analyzer = SnowballAnalyzer()

    # 创建雪球合约
    contract = analyzer.create_snowball_contract(
        underlying_code='510050',
        underlying_name='上证50ETF',
        current_price=3.0,
        knock_in_barrier=0.75,     # 下跌25%敲入
        knock_out_barrier=1.05,    # 上涨5%敲出
        coupon_rate=0.15,         # 15%年化票息
        participation_rate=1.0,   # 100%参与
        tenor_days=365
    )

    print(f"  标的: {contract.underlying_name}")
    print(f"  执行价格: {contract.strike_price}")
    print(f"  敲入价格: {contract.knock_in_price} ({contract.knock_in_barrier*100}%)")
    print(f"  敲出价格: {contract.knock_out_price} ({contract.knock_out_barrier*100}%)")
    print(f"  年化票息: {contract.coupon_rate*100}%")

    # 模拟价格变化
    test_prices = [2.8, 3.1, 3.15, 2.2, 2.8]
    for price in test_prices:
        contract = analyzer.update_contract_status(contract, price)
        pnl = analyzer.calculate_pnl(contract)
        print(f"\n  价格={price}, 状态={pnl.current_status.value}")
        print(f"    损益: {pnl.total_pnl_pct:.2f}%, 年化: {pnl.annualized_yield:.2f}%")
        print(f"    已赚票息: {pnl.coupon_earned*100:.2f}%")

    # 情景分析
    print("\n[情景分析]")
    scenarios = analyzer.scenario_analysis(contract)
    print(f"  {'价格':<8} {'涨跌%':<10} {'损益%':<10} {'状态':<12} {'票息%':<10}")
    for s in scenarios[::4]:  # 每4个取一个
        print(f"  {s['price']:<8.2f} {s['price_change_pct']:<10.2f} {s['pnl_pct']:<10.2f} {s['status']:<12} {s['coupon_earned']:<10.2f}")

    # 盈亏平衡点
    print("\n[盈亏平衡点]")
    breakeven = analyzer.calculate_break_even(contract)
    print(f"  盈亏平衡价格: {breakeven['break_even_price']}")
    print(f"  需下跌: {breakeven['break_even_change_pct']}%")
    print(f"  总票息: {breakeven['total_coupon']}%")

    # 收益凭证分析
    print("\n[收益凭证分析]")
    bc_analyzer = BenefitCertificateAnalyzer()

    # 固定收益凭证
    fixed = bc_analyzer.calculate_fixed_return(
        principal=100000,
        rate=0.05,
        days_held=180
    )
    print(f"  固定收益凭证 (5%年化, 180天)")
    print(f"    本金: {fixed.principal}")
    print(f"    收益: {fixed.total_return:.2f} ({fixed.total_return_pct:.2f}%)")
    print(f"    年化: {fixed.annualized_yield:.2f}%")

    # 浮动收益凭证
    floating = bc_analyzer.calculate_floating_return(
        principal=100000,
        reference_index='沪深300',
        initial_index=4000,
        current_index=4200,
        participation_rate=1.0,
        days_held=180,
        tenor_days=365
    )
    print(f"\n  浮动收益凭证 (沪深300, 参与率100%)")
    print(f"    期初: 4000, 当前: 4200, 涨幅: 5%")
    print(f"    收益: {floating.total_return:.2f} ({floating.total_return_pct:.2f}%)")
    print(f"    保本: {'是' if floating.is_principal_protected else '否'}")

    # 合约数据获取
    print("\n[合约数据获取]")
    quote = ContractDataFetcher.get_snowball_quote('510050')
    print(f"  标的: {quote['underlying_name']}")
    print(f"  当前价格: {quote['current_price']}")
    print(f"  波动率: {quote['volatility']}%")
    print(f"  建议敲入: {quote['suggested_knock_in']*100}%")
    print(f"  建议敲出: {quote['suggested_knock_out']*100}%")
    print(f"  建议票息: {quote['suggested_coupon']}%")


if __name__ == '__main__':
    demo()
