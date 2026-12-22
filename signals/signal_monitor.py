"""
信号监测模块
实时监控买入/卖出信号
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Optional, Tuple
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from data.akshare_data import fetch_realtime_quotes, fetch_historical_data, fetch_stock_names
from strategy_framework import TrendFollowingStrategy, MultiFactorStrategy


class SignalMonitor:
    """信号监测器"""

    # 并行抓取线程数
    MAX_PARALLEL_FETCH = 10

    def __init__(self):
        self.active_signals: List[Dict] = []
        self.signal_history: List[Dict] = []

    def _fetch_historical_parallel(
        self, codes: List[str], days: int = 100
    ) -> Dict[str, pd.DataFrame]:
        """
        并行获取多只股票的历史数据（I/O密集型优化）

        Args:
            codes: 股票代码列表
            days: 历史天数

        Returns:
            Dict mapping code -> DataFrame (None if fetch failed)
        """
        results: Dict[str, pd.DataFrame] = {}
        if not codes:
            return results

        def fetch_one(code: str) -> Tuple[str, pd.DataFrame]:
            df = fetch_historical_data(code, days=days)
            return (code, df)

        with ThreadPoolExecutor(max_workers=self.MAX_PARALLEL_FETCH) as executor:
            futures = {executor.submit(fetch_one, code): code for code in codes}
            for future in as_completed(futures):
                try:
                    code, df = future.result()
                    results[code] = df
                except Exception:
                    code = futures[future]
                    results[code] = None
        return results
        
    def check_buy_signals(self, codes: List[str]) -> List[Dict]:
        """
        检查买入信号
        """
        buy_signals = []
        strategies = [
            TrendFollowingStrategy(5, 20),
            MultiFactorStrategy()
        ]

        # Batch fetch all quotes at once (major performance optimization)
        all_quotes = fetch_realtime_quotes(codes)

        # 并行获取历史数据 (I/O优化：25s -> ~5s for 3 stocks)
        hist_data = self._fetch_historical_parallel(codes, days=100)

        for code in codes:
            df = hist_data.get(code)
            if df is None or len(df) < 30:
                continue

            # Use batched quotes - O(1) lookup instead of O(n) API call
            current_price = all_quotes.get(code, {}).get('price', df['close'].iloc[-1])

            for strategy in strategies:
                signal = strategy.generate_signals(code, df)
                sig = signal[0] if signal else 'HOLD'
                if sig == 'BUY':
                    # 计算信号强度
                    close = df['close']
                    ma5 = close.rolling(5).mean().iloc[-1]
                    ma20 = close.rolling(20).mean().iloc[-1]
                    strength = (ma5 / ma20 - 1) * 100

                    buy_signals.append({
                        'code': code,
                        'strategy': strategy.name,
                        'signal': 'BUY',
                        'price': current_price,
                        'strength': round(strength, 2),
                        'time': datetime.now().strftime('%H:%M:%S')
                    })
                    break

        # 排序并获取名称
        buy_signals.sort(key=lambda x: x['strength'], reverse=True)
        codes_only = [s['code'] for s in buy_signals]
        names = fetch_stock_names(codes_only)
        for s in buy_signals:
            s['name'] = names.get(s['code'], s['code'])

        self.active_signals = buy_signals[:10]
        return self.active_signals
    
    def check_sell_signals(self, positions: Dict[str, int]) -> List[Dict]:
        """
        检查卖出信号（持仓股票）
        """
        sell_signals = []

        # Batch fetch all position quotes at once
        codes = list(positions.keys())
        all_quotes = fetch_realtime_quotes(codes) if codes else {}

        # 并行获取历史数据 (I/O优化)
        hist_data = self._fetch_historical_parallel(codes, days=100)

        for code, shares in positions.items():
            df = hist_data.get(code)
            if df is None or len(df) < 30:
                continue

            # Use batched quotes - O(1) lookup instead of O(n) API call
            current_price = all_quotes.get(code, {}).get('price', df['close'].iloc[-1])

            strategy = TrendFollowingStrategy(5, 20)
            signal = strategy.generate_signals(code, df)
            sig = signal[0] if signal else 'HOLD'

            if sig == 'SELL':
                # 计算亏损/盈利
                buy_price = df['close'].iloc[-20]  # 简化
                pnl = (current_price - buy_price) / buy_price * 100

                sell_signals.append({
                    'code': code,
                    'signal': 'SELL',
                    'price': current_price,
                    'shares': shares,
                    'pnl': round(pnl, 2),
                    'time': datetime.now().strftime('%H:%M:%S')
                })

        codes_only = [s['code'] for s in sell_signals]
        names = fetch_stock_names(codes_only)
        for s in sell_signals:
            s['name'] = names.get(s['code'], s['code'])

        return sell_signals
    
    def get_all_signals(self, codes: List[str], positions: Dict[str, int] = None) -> Dict:
        """
        获取所有信号
        """
        buy_signals = self.check_buy_signals(codes)
        sell_signals = self.check_sell_signals(positions or {}) if positions else []
        
        return {
            'buy_signals': buy_signals,
            'sell_signals': sell_signals,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
    
    def watchlist_signals(self, watchlist: List[str]) -> Dict:
        """
        监控自选股信号
        """
        return self.get_all_signals(watchlist)
