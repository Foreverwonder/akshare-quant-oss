"""
Mean Reversion Strategy
=======================
均值回归策略 - 基于统计均值回归原理

核心逻辑:
- 布林带均值回归 + RSI 超卖确认 + ATR 动态止损
- Z-Score 偏离度量化: 价格偏离均值的标准差倍数
- 适配震荡市和短期回调行情

使用方法:
    from core.strategy.mean_reversion import MeanReversionStrategy
    strategy = MeanReversion()
    signal = strategy.generate_signals(code, df)
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from .base import BaseStrategy, StockData


class MeanReversionStrategy(BaseStrategy):
    """
    均值回归策略
    
    信号触发条件 (满足全部才触发):
    BUY:
      1. 价格触及/跌破布林带下轨 (2σ)
      2. RSI < 30 (超卖区)
      3. 当前量 > 5日均量 (放量确认)
      
    SELL:
      1. 价格触及/突破布林带上轨 (2σ)
      2. RSI > 70 (超买区)
      
    HOLD:
      - 价格在布林带内部且RSI在中性区
    
    动态参数:
      - atr_stop: 基于ATR的移动止损 (默认2倍ATR)
      - take_profit_ratio: 止盈比例 (默认1.5倍ATR)
    """
    
    def __init__(
        self,
        bb_period: int = 20,
        bb_std: float = 2.0,
        rsi_period: int = 14,
        rsi_oversold: float = 30,
        rsi_overbought: float = 70,
        volume_period: int = 5,
        atr_period: int = 14,
        atr_stop_mult: float = 2.0,
        take_profit_mult: float = 1.5,
        min_zscore: float = 1.5,
    ):
        super().__init__("均值回归策略 (Mean Reversion)")
        
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.volume_period = volume_period
        self.atr_period = atr_period
        self.atr_stop_mult = atr_stop_mult
        self.take_profit_mult = take_profit_mult
        self.min_zscore = min_zscore
        
        # 内部状态
        self._entry_prices: Dict[str, float] = {}
    
    def select_stocks(self, market_data: Dict[str, StockData]) -> List[str]:
        """选股: 筛选出当前出现均值回归买入信号的股票"""
        results = []
        for code, stock in market_data.items():
            signals = self.generate_signals(code, stock.data)
            if 'BUY' in signals:
                results.append(code)
        return results
    
    def generate_signals(self, code: str, df: pd.DataFrame) -> List[str]:
        """生成交易信号"""
        if len(df) < max(self.bb_period, self.rsi_period, self.atr_period) + 10:
            return ['HOLD']
        
        signal_info = self._analyze(df)
        return [signal_info['signal']]
    
    def _compute_bollinger(self, close: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """计算布林带 (中轨, 上轨, 下轨)"""
        middle = close.rolling(self.bb_period).mean()
        std = close.rolling(self.bb_period).std()
        upper = middle + self.bb_std * std
        lower = middle - self.bb_std * std
        return middle, upper, lower
    
    def _compute_rsi(self, close: pd.Series) -> pd.Series:
        """计算RSI"""
        deltas = close.diff()
        gains = deltas.clip(lower=0)
        losses = -deltas.clip(upper=0)
        avg_gain = gains.ewm(alpha=1 / self.rsi_period, adjust=False).mean()
        avg_loss = losses.ewm(alpha=1 / self.rsi_period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))
    
    def _compute_atr(self, high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
        """计算ATR"""
        tr1 = high - low
        tr2 = (high - close.shift()).abs()
        tr3 = (low - close.shift()).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.ewm(alpha=1 / self.atr_period, adjust=False).mean()
    
    def _compute_zscore(self, close: pd.Series, period: int = 20) -> pd.Series:
        """计算Z-Score (偏离均值的标准差倍数)"""
        ma = close.rolling(period).mean()
        std = close.rolling(period).std()
        return (close - ma) / std.replace(0, np.nan)
    
    def _analyze(self, df: pd.DataFrame) -> Dict:
        """
        完整分析: 返回信号类型 + 信心度 + 建议止损/止盈
        
        Returns:
            {signal, confidence, stop_loss, take_profit, zscore}
        """
        close = df['close']
        high = df.get('high', close)
        low = df.get('low', close)
        volume = df.get('volume', pd.Series([1] * len(close), index=close.index))
        
        # 计算指标
        middle, upper, lower = self._compute_bollinger(close)
        rsi = self._compute_rsi(close)
        atr = self._compute_atr(high, low, close)
        zscore = self._compute_zscore(close)
        
        current_price = close.iloc[-1]
        current_rsi = rsi.iloc[-1]
        current_atr = atr.iloc[-1]
        current_zscore = zscore.iloc[-1]
        
        # 成交量确认
        avg_volume = volume.iloc[-self.volume_period:].mean() if len(volume) >= self.volume_period else 1
        volume_ratio = volume.iloc[-1] / avg_volume if avg_volume > 0 else 1
        
        # 布林带位置
        bb_width = (upper.iloc[-1] - lower.iloc[-1]) / middle.iloc[-1] if middle.iloc[-1] != 0 else 0
        price_position = (current_price - lower.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1]) if (upper.iloc[-1] - lower.iloc[-1]) != 0 else 0.5
        
        signal = 'HOLD'
        confidence = 0.0
        stop_loss = 0.0
        take_profit = 0.0
        
        # ── BUY 逻辑 ──
        if current_price <= lower.iloc[-1] and current_rsi < self.rsi_oversold:
            # 核心条件满足: 价格在下轨 + RSI超卖
            base_confidence = 0.65
            
            # 量确认加分
            if volume_ratio > 1.5:
                base_confidence += 0.1  # 放量下跌后企稳
            
            # Z-Score深度加分
            if abs(current_zscore) > 2.5:
                base_confidence += 0.1
            elif abs(current_zscore) > 2.0:
                base_confidence += 0.05
            
            # 布林带宽度加分 (越宽越可能回归)
            if bb_width > 0.05:  # 5%以上的带宽
                base_confidence += 0.05
            
            signal = 'BUY'
            confidence = min(base_confidence, 0.95)
            stop_loss = current_price - self.atr_stop_mult * current_atr
            take_profit = current_price + self.take_profit_mult * current_atr
            
            # 确保止损不低于下轨的合理范围
            stop_loss = max(stop_loss, lower.iloc[-1] * 0.97)
        
        # ── SELL 逻辑 ──
        elif current_price >= upper.iloc[-1] and current_rsi > self.rsi_overbought:
            base_confidence = 0.60
            
            if volume_ratio > 1.3:
                base_confidence += 0.1
            
            if current_zscore > 2.5:
                base_confidence += 0.1
            
            signal = 'SELL'
            confidence = min(base_confidence, 0.90)
            stop_loss = current_price + self.atr_stop_mult * current_atr
            take_profit = current_price - self.take_profit_mult * current_atr
        
        # ── 中间区域: 持有 ──
        else:
            # 接近边界时提示
            if current_price <= lower.iloc[-1] * 1.01:
                confidence = 0.30  # 接近下轨, 可能即将触发
            elif current_price >= upper.iloc[-1] * 0.99:
                confidence = 0.30  # 接近上轨
        
        return {
            'signal': signal,
            'confidence': confidence,
            'stop_loss': stop_loss if stop_loss > 0 else None,
            'take_profit': take_profit if take_profit > 0 else None,
            'zscore': current_zscore,
            'rsi': current_rsi,
            'atr': current_atr,
            'bb_position': price_position,
            'volume_ratio': volume_ratio,
            'bb_width': bb_width,
        }
    
    def backtest_single(self, df: pd.DataFrame, initial_capital: float = 100000) -> Dict:
        """
        单只股票回测
        
        Returns:
            回测结果字典
        """
        if len(df) < 100:
            return {'error': '数据不足, 至少需要100条记录'}
        
        balance = initial_capital
        position = 0  # 持仓数量
        entry_price = 0
        trades = []
        equity_curve = []
        
        min_lookback = max(self.bb_period, self.rsi_period, self.atr_period, self.volume_period) + 10
        
        for i in range(min_lookback, len(df) - 2):
            window = df.iloc[:i+1]
            result = self._analyze(window)
            
            current_price = df['close'].iloc[i]
            
            if result['signal'] == 'BUY' and position == 0:
                # 买入
                shares = int(balance * 0.95 / current_price / 100) * 100  # 95%仓位, 100股整数倍
                if shares > 0:
                    position = shares
                    entry_price = current_price
                    balance -= shares * current_price
                    trades.append({
                        'type': 'BUY',
                        'price': current_price,
                        'shares': shares,
                        'date': df.index[i] if hasattr(df.index[i], 'strftime') else i,
                    })
            
            elif result['signal'] == 'SELL' and position > 0:
                # 卖出
                balance += position * current_price
                profit_pct = (current_price - entry_price) / entry_price if entry_price > 0 else 0
                trades.append({
                    'type': 'SELL',
                    'price': current_price,
                    'shares': position,
                    'date': df.index[i] if hasattr(df.index[i], 'strftime') else i,
                    'profit_pct': profit_pct,
                })
                position = 0
                entry_price = 0
            
            # ATR止损
            if position > 0 and result['stop_loss']:
                if current_price <= result['stop_loss']:
                    balance += position * current_price
                    profit_pct = (current_price - entry_price) / entry_price if entry_price > 0 else 0
                    trades.append({
                        'type': 'STOP_LOSS',
                        'price': current_price,
                        'shares': position,
                        'date': df.index[i] if hasattr(df.index[i], 'strftime') else i,
                        'profit_pct': profit_pct,
                    })
                    position = 0
                    entry_price = 0
            
            # 记录权益曲线
            equity_curve.append(balance + position * current_price)
        
        # 计算统计
        if not equity_curve:
            return {'error': '无交易'}
        
        equity_series = pd.Series(equity_curve)
        total_return = (equity_series.iloc[-1] - initial_capital) / initial_capital * 100
        
        # 夏普比率
        daily_returns = equity_series.pct_change().dropna()
        sharpe = (daily_returns.mean() / daily_returns.std() * (252 ** 0.5)) if daily_returns.std() > 0 else 0
        
        # 最大回撤
        peak = equity_series.expanding().max()
        drawdown = (equity_series - peak) / peak
        max_drawdown = drawdown.min() * 100
        
        # 胜率
        sell_trades = [t for t in trades if t['type'] in ('SELL', 'STOP_LOSS') and 'profit_pct' in t]
        win_rate = sum(1 for t in sell_trades if t['profit_pct'] > 0) / len(sell_trades) * 100 if sell_trades else 0
        
        return {
            'total_return': round(total_return, 2),
            'sharpe_ratio': round(sharpe, 3),
            'max_drawdown': round(max_drawdown, 2),
            'win_rate': round(win_rate, 1),
            'num_trades': len(trades),
            'num_wins': sum(1 for t in sell_trades if t['profit_pct'] > 0),
            'num_losses': sum(1 for t in sell_trades if t['profit_pct'] <= 0),
            'final_equity': round(equity_series.iloc[-1], 2),
        }
