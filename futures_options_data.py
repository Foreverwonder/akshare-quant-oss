"""
期货与期权数据支持模块 (Futures & Options Data)
基于 AkShare 提供：
1. 国内期货数据（商品期货、金融期货）
2. 期权数据（上证ETF期权、期货期权）
3. 实时行情
4. 历史K线
5. 持仓/成交持仓分析
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# 尝试导入akshare
_akshare_available = False
try:
    import akshare as ak
    _akshare_available = True
except ImportError:
    pass


# ========== 期货数据 ==========

FUTURES_VARIETY_MAP = {
    # 商品期货
    'CU': '沪铜', 'AL': '沪铝', 'ZN': '沪锌', 'PB': '沪铅',
    'NI': '沪镍', 'SN': '沪锡', 'AU': '沪金', 'AG': '沪银',
    'RB': '螺纹钢', 'HC': '热卷', 'SS': '不锈钢',
    'FU': '燃油', 'SC': '原油',
    'RU': '橡胶', 'NR': '20号胶', 'BR': '丁二烯橡胶',
    'CU': '铜', 'AL': '铝', 'ZN': '锌', 'PB': '铅',
    'NI': '镍', 'SN': '锡', 'AU': '金', 'AG': '银',
    'M': '豆粕', 'Y': '豆油', 'A': '豆一', 'B': '豆二',
    'RM': '菜粕', 'OI': '菜油', 'P': '棕榈油',
    'CF': '棉花', 'SR': '白糖', 'CJ': '红枣', 'AP': '苹果',
    'CS': '玉米淀粉', 'C': '玉米', 'LR': '晚籼稻', 'JR': '粳稻',
    'WH': '强麦', 'PM': '普麦',
    'V': 'PVC', 'L': '塑料', 'PP': '聚丙烯', 'EG': '乙二醇',
    'TA': 'PTA', 'MA': '甲醇', 'EG': '乙二醇', 'EB': '苯乙烯',
    'RU': '天然橡胶',
    'JM': '焦煤', 'J': '焦炭', 'I': '铁矿石', 'SM': '锰硅', 'SF': '硅铁',
    # 金融期货
    'IF': '沪深300股指', 'IC': '中证500股指', 'IH': '上证50股指',
    'IM': '中证1000股指', 'T': '10年期国债', 'TF': '5年期国债', 'TS': '2年期国债'
}


@dataclass
class FuturesQuote:
    """期货行情"""
    code: str
    name: str
    exchange: str
    current_price: float
    change: float
    change_pct: float
    volume: int
    open_interest: int
    bid_price: float
    ask_price: float
    high: float
    low: float
    open: float
    settle: float      # 结算价
    pre_settle: float  # 前结算价


@dataclass
class OptionsQuote:
    """期权行情"""
    code: str
    name: str
    underlying: str     # 标的代码
    option_type: str   # call/put
    strike_price: float
    expire_date: str
    current_price: float
    change: float
    change_pct: float
    volume: int
    open_interest: int
    implied_volatility: float
    delta: float
    gamma: float
    theta: float
    vega: float


class FuturesData:
    """
    期货数据获取
    """

    @staticmethod
    def get_futures_list() -> List[Dict]:
        """获取期货品种列表"""
        if not _akshare_available:
            return []

        try:
            df = ak.futures_zh_daily_sina()
            if df is not None and not df.empty:
                return df.to_dict('records')
        except Exception:
            pass
        return []

    @staticmethod
    def get_futures_quote(symbol: str) -> Optional[FuturesQuote]:
        """获取期货实时行情"""
        if not _akshare_available:
            return None

        try:
            df = ak.futures_zh_spot(symbol=symbol)
            if df is not None and not df.empty:
                row = df.iloc[0]
                return FuturesQuote(
                    code=symbol,
                    name=FUTURES_VARIETY_MAP.get(symbol.upper(), symbol),
                    exchange='INE/SHFE/DCE/CZCE',  # 根据品种判断
                    current_price=float(row.get('current_price', 0)),
                    change=float(row.get('change', 0)),
                    change_pct=float(row.get('change_pct', 0)),
                    volume=int(row.get('volume', 0)),
                    open_interest=int(row.get('open_interest', 0)),
                    bid_price=float(row.get('bid_price1', 0)),
                    ask_price=float(row.get('ask_price1', 0)),
                    high=float(row.get('high', 0)),
                    low=float(row.get('low', 0)),
                    open=float(row.get('open', 0)),
                    settle=float(row.get('settle', 0)),
                    pre_settle=float(row.get('pre_settle', 0))
                )
        except Exception:
            pass
        return None

    @staticmethod
    def get_futures_historical(
        symbol: str,
        start_date: str = None,
        end_date: str = None,
        period: str = 'daily'
    ) -> Optional[pd.DataFrame]:
        """获取期货历史K线"""
        if not _akshare_available:
            return None

        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y%m%d')
        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')

        try:
            # 尝试不同交易所
            for exchange in ['daliy', 'night']:
                try:
                    df = ak.futures_zh_daily_sina(symbol=symbol)
                    if df is not None and not df.empty:
                        df['date'] = pd.to_datetime(df['date'])
                        if start_date:
                            df = df[df['date'] >= pd.to_datetime(start_date[:4] + '-' + start_date[4:6] + '-' + start_date[6:])]
                        if end_date:
                            df = df[df['date'] <= pd.to_datetime(end_date[:4] + '-' + end_date[4:6] + '-' + end_date[6:])]
                        return df
                except Exception:
                    continue
        except Exception:
            pass

        return None

    @staticmethod
    def get_futures_positions(symbol: str = None) -> List[Dict]:
        """获取期货持仓排名"""
        if not _akshare_available:
            return []

        try:
            df = ak.futures_position_sina(symbol=symbol)
            if df is not None and not df.empty:
                return df.to_dict('records')
        except Exception:
            pass
        return []


class OptionsData:
    """
    期权数据获取
    """

    @staticmethod
    def get_etf_options_list() -> List[str]:
        """获取ETF期权列表"""
        return [
            '510050',  # 上证50ETF期权
            '510300',  # 沪深300ETF期权
            '159919',  # 沪深300ETF期权(深)
            '510500',  # 中证500ETF期权
            '588000',  # 科创50ETF期权
        ]

    @staticmethod
    def get_option_quote(
        underlying: str = '510050',
        expire_date: str = None,
        strike_price: float = None,
        option_type: str = 'call'
    ) -> Optional[OptionsQuote]:
        """获取期权行情"""
        if not _akshare_available:
            return None

        try:
            # 获取期权数据
            if underlying == '510050':
                df = ak.opt_em_50etf_option()
            else:
                df = ak.opt_em_300etf_option()

            if df is not None and not df.empty:
                # 筛选
                if expire_date:
                    df = df[df['expire_date'] == expire_date]
                if strike_price:
                    df = df[df['strike_price'] == strike_price]
                if option_type:
                    df = df[df['option_type'] == option_type]

                if not df.empty:
                    row = df.iloc[0]
                    return OptionsQuote(
                        code=row.get('code', ''),
                        name=row.get('name', ''),
                        underlying=underlying,
                        option_type=option_type,
                        strike_price=float(row.get('strike_price', 0)),
                        expire_date=row.get('expire_date', ''),
                        current_price=float(row.get('current_price', 0)),
                        change=float(row.get('change', 0)),
                        change_pct=float(row.get('change_pct', 0)),
                        volume=int(row.get('volume', 0)),
                        open_interest=int(row.get('open_interest', 0)),
                        implied_volatility=float(row.get('iv', 0)),
                        delta=float(row.get('delta', 0)),
                        gamma=float(row.get('gamma', 0)),
                        theta=float(row.get('theta', 0)),
                        vega=float(row.get('vega', 0))
                    )
        except Exception:
            pass
        return None

    @staticmethod
    def get_option_chain(underlying: str = '510050') -> List[Dict]:
        """获取期权链（所有合约）"""
        if not _akshare_available:
            return []

        try:
            if underlying == '510050':
                df = ak.opt_em_50etf_option()
            else:
                df = ak.opt_em_300etf_option()

            if df is not None and not df.empty:
                return df.to_dict('records')
        except Exception:
            pass
        return []

    @staticmethod
    def calculate_greeks(
        S: float,      # 标的资产价格
        K: float,      # 行权价
        T: float,      # 到期时间(年)
        r: float,      # 无风险利率
        sigma: float,  # 波动率
        option_type: str  # call/put
    ) -> Dict[str, float]:
        """
        计算期权希腊字母
        使用Black-Scholes模型
        """
        from scipy.stats import norm

        if T <= 0:
            return {'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0, 'price': 0}

        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        if option_type == 'call':
            delta = norm.cdf(d1)
            price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        else:
            delta = norm.cdf(d1) - 1
            price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        vega = S * np.sqrt(T) * norm.pdf(d1)
        theta = -(S * sigma * norm.pdf(d1)) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * (
            norm.cdf(d2) if option_type == 'call' else norm.cdf(-d2)
        )

        return {
            'delta': round(delta, 4),
            'gamma': round(gamma, 4),
            'theta': round(theta, 4),
            'vega': round(vega, 4),
            'price': round(price, 2),
            'd1': round(d1, 4),
            'd2': round(d2, 4)
        }


class FuturesOptionsAnalyzer:
    """
    期货与期权分析器
    功能：
    1. 期货策略（跨期套利、跨品种套利、趋势跟踪）
    2. 期权策略（备兑、保护性看跌、价差策略）
    3. 希腊字母计算
    4. 波动率分析
    """

    def __init__(self):
        self.futures_data = FuturesData()
        self.options_data = OptionsData()

    def analyze_futures_technical(self, symbol: str, days: int = 60) -> Dict:
        """期货技术分析"""
        df = self.futures_data.get_futures_historical(symbol, period='daily')
        if df is None or df.empty:
            return {'error': 'No data'}

        # 计算技术指标
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df.get('volume', pd.Series([0] * len(close)))

        # 均线
        ma5 = close.rolling(5).mean()
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()

        # 布林带
        bb_middle = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        bb_upper = bb_middle + 2 * bb_std
        bb_lower = bb_middle - 2 * bb_std

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        # 当前价格位置
        current_price = close.iloc[-1]
        bb_position = (current_price - bb_lower.iloc[-1]) / (bb_upper.iloc[-1] - bb_lower.iloc[-1]) if bb_upper.iloc[-1] != bb_lower.iloc[-1] else 0.5

        # 趋势判断
        trend = 'NEUTRAL'
        if ma5.iloc[-1] > ma20.iloc[-1] > ma60.iloc[-1]:
            trend = 'UPTREND'
        elif ma5.iloc[-1] < ma20.iloc[-1] < ma60.iloc[-1]:
            trend = 'DOWNTREND'

        return {
            'symbol': symbol,
            'name': FUTURES_VARIETY_MAP.get(symbol.upper(), symbol),
            'current_price': round(current_price, 2),
            'trend': trend,
            'rsi': round(rsi.iloc[-1], 1) if not pd.isna(rsi.iloc[-1]) else 50,
            'bollinger_position': round(bb_position * 100, 1),
            'ma5': round(ma5.iloc[-1], 2) if not pd.isna(ma5.iloc[-1]) else 0,
            'ma20': round(ma20.iloc[-1], 2) if not pd.isna(ma20.iloc[-1]) else 0,
            'ma60': round(ma60.iloc[-1], 2) if not pd.isna(ma60.iloc[-1]) else 0,
            'volume': int(volume.iloc[-1]) if 'volume' in df.columns else 0,
            'recent_5d_change': round((close.iloc[-1] / close.iloc[-6] - 1) * 100, 2) if len(close) > 5 else 0,
            'recent_20d_change': round((close.iloc[-1] / close.iloc[-21] - 1) * 100, 2) if len(close) > 20 else 0
        }

    def analyze_options_greeks(
        self,
        underlying_price: float,
        strike_price: float,
        expire_days: int,
        volatility: float,
        risk_free_rate: float = 0.03,
        option_type: str = 'call'
    ) -> Dict:
        """分析期权希腊字母"""
        T = expire_days / 365.0

        greeks = self.options_data.calculate_greeks(
            S=underlying_price,
            K=strike_price,
            T=T,
            r=risk_free_rate,
            sigma=volatility,
            option_type=option_type
        )

        # 价值状态
        if option_type == 'call':
            intrinsic = max(underlying_price - strike_price, 0)
        else:
            intrinsic = max(strike_price - underlying_price, 0)

        return {
            'underlying_price': underlying_price,
            'strike_price': strike_price,
            'expire_days': expire_days,
            'volatility': volatility,
            'option_type': option_type,
            'theoretical_price': greeks['price'],
            'intrinsic_value': round(intrinsic, 2),
            'time_value': round(greeks['price'] - intrinsic, 2),
            'delta': greeks['delta'],
            'gamma': greeks['gamma'],
            'theta': greeks['theta'],
            'vega': greeks['vega'],
            'status': 'ITM' if intrinsic > 0 else ('ATM' if abs(intrinsic) < 0.01 * underlying_price else 'OTM')
        }

    def backtest_futures_strategy(
        self,
        symbol: str,
        strategy: str = 'trend_following',
        initial_capital: float = 100000,
        commission_rate: float = 0.0002
    ) -> Dict:
        """期货策略回测"""
        df = self.futures_data.get_futures_historical(symbol, period='daily')
        if df is None or df.empty:
            return {'error': 'No data'}

        close = df['close']
        high = df['high']
        low = df['low']

        # 趋势跟踪策略
        ma20 = close.rolling(20).mean()
        position = 0  # 0=空仓, 1=多头, -1=空头
        trades = []
        equity = [initial_capital]
        capital = initial_capital

        for i in range(20, len(close)):
            price = close.iloc[i]
            prev_ma = ma20.iloc[i-1]
            curr_ma = ma20.iloc[i]

            # 金叉做多，死叉做空
            if prev_ma <= curr_ma and position == 0:
                position = 1
                entry_price = price
                trades.append({'action': 'BUY', 'price': price, 'date': df.index[i]})
            elif prev_ma >= curr_ma and position == 1:
                position = 0
                pnl = (price - entry_price) / entry_price * capital
                capital += pnl - capital * commission_rate
                trades.append({'action': 'SELL', 'price': price, 'pnl': pnl, 'date': df.index[i]})

            equity.append(capital)

        # 计算统计
        equity_series = pd.Series(equity)
        returns = equity_series.pct_change().dropna()
        total_return = (equity[-1] / initial_capital - 1) * 100
        max_dd = ((equity_series.cummax() - equity_series) / equity_series.cummax()).max() * 100
        sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0

        return {
            'symbol': symbol,
            'strategy': strategy,
            'total_return': round(total_return, 2),
            'max_drawdown': round(max_dd, 2),
            'sharpe_ratio': round(sharpe, 2),
            'trade_count': len(trades),
            'final_capital': round(capital, 2)
        }


def demo():
    """演示"""
    print("=" * 60)
    print("Futures & Options Data Demo")
    print("=" * 60)

    analyzer = FuturesOptionsAnalyzer()

    # 期货技术分析
    print("\n[期货技术分析] CU沪铜")
    result = analyzer.analyze_futures_technical('CU', days=60)
    if 'error' not in result:
        print(f"  当前价格: {result['current_price']}")
        print(f"  趋势: {result['trend']}")
        print(f"  RSI: {result['rsi']}")
        print(f"  布林带位置: {result['bollinger_position']}%")
        print(f"  5日涨跌: {result['recent_5d_change']}%")
    else:
        print(f"  {result['error']}")

    # 期权希腊字母
    print("\n[期权希腊字母计算]")
    greeks = analyzer.analyze_options_greeks(
        underlying_price=3.0,
        strike_price=3.0,
        expire_days=30,
        volatility=0.25,
        option_type='call'
    )
    print(f"  理论价格: {greeks['theoretical_price']}")
    print(f"  Delta: {greeks['delta']}")
    print(f"  Gamma: {greeks['gamma']}")
    print(f"  Theta: {greeks['theta']}")
    print(f"  Vega: {greeks['vega']}")
    print(f"  价值状态: {greeks['status']}")


if __name__ == '__main__':
    demo()
