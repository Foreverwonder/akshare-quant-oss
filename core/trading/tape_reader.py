"""
纸带测试机制 (Paper Trading Tape Reader)
用于模拟交易决策的记录、回放和验证，不实际下单。

功能:
1. 记录所有交易决策及其依据 (signals, context)
2. 回放历史决策进行复盘
3. 模拟交易结果与实际价格走势对比
4. 交易日志的持久化与管理
"""

import ast
import json
import os
import shutil
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from enum import Enum

logger = logging.getLogger(__name__)


class DecisionType(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    CANCEL = "CANCEL"


@dataclass
class TapeEntry:
    """纸带记录条目"""
    timestamp: str
    date: str
    code: str
    decision: str  # BUY, SELL, HOLD, CANCEL
    price: float
    prev_close: float
    signals: List[str]
    rationale: str
    context: Dict = field(default_factory=dict)
    # 后续验证数据
    filled: bool = False
    fill_price: float = 0.0
    fill_time: str = ""
    pnl: float = 0.0
    pnl_pct: float = 0.0
    exit_price: float = 0.0
    exit_time: str = ""
    held_days: int = 0
    # 滑点分析
    expected_price: float = 0.0
    slippage: float = 0.0
    slippage_pct: float = 0.0
    # 流动性检查
    was_liquid: bool = True
    near_limit: bool = False
    limit_issue: str = ""
    notes: str = ""


@dataclass
class TapeSummary:
    """纸带摘要"""
    total_decisions: int = 0
    buy_count: int = 0
    sell_count: int = 0
    hold_count: int = 0
    filled_count: int = 0
    total_pnl: float = 0.0
    avg_pnl_pct: float = 0.0
    win_rate: float = 0.0
    avg_held_days: float = 0.0
    total_slippage: float = 0.0
    avg_slippage_pct: float = 0.0
    rejected_count: int = 0  # 被过滤的决策数
    rejected_reasons: Dict[str, int] = field(default_factory=dict)


class TapeRecorder:
    """
    纸带记录器
    
    记录所有交易决策及其上下文，支持后续回放和分析。
    """
    
    def __init__(self, tape_path: str = "logs/paper_tape.json"):
        self.tape_path = Path(tape_path)
        self.entries: List[TapeEntry] = []
        self.rejected: List[Dict] = []  # 被过滤的决策
        self._load()
    
    def _load(self):
        """加载已有纸带记录，支持损坏文件自动修复"""
        if not self.tape_path.exists():
            return

        try:
            with open(self.tape_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.entries = [TapeEntry(**e) for e in data.get('entries', [])]
            self.rejected = data.get('rejected', [])
            return
        except (json.JSONDecodeError, KeyError):
            pass  # Continue to repair methods below

        # Fallback 1: Try ast.literal_eval for Python dict format (single quotes)
        try:
            with open(self.tape_path, 'r', encoding='utf-8') as f:
                content = f.read()
            data = ast.literal_eval(content)
            if isinstance(data, dict):
                # Successfully parsed — repair: write valid JSON
                self.entries = [TapeEntry(**e) for e in data.get('entries', [])]
                self.rejected = data.get('rejected', [])
                logger.info("Recovered tape from Python dict format, repairing to valid JSON")
                self._save()
                return
        except (ValueError, SyntaxError, TypeError):
            pass

        # Fallback 2: Create a fresh valid empty file to prevent future warnings
        self.entries = []
        self.rejected = []
        logger.warning("Tape file %s is corrupted and cannot be repaired; creating fresh file", self.tape_path)
        self._save()
    
    def _save(self):
        """保存纸带记录"""
        self.tape_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            'entries': [asdict(e) for e in self.entries],
            'rejected': self.rejected,
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_entries': len(self.entries),
        }
        # 原子写入: 先写临时文件再重命名
        tmp_path = self.tape_path.with_suffix('.tmp')
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        shutil.copy2(tmp_path, self.tape_path)
        tmp_path.unlink(missing_ok=True)
    
    def record_decision(
        self,
        code: str,
        decision: str,
        price: float,
        prev_close: float,
        signals: List[str],
        rationale: str,
        timestamp: str = None,
        date: str = None,
        context: Dict = None,
        expected_price: float = None,
    ) -> TapeEntry:
        """
        记录一个交易决策
        
        Args:
            code: 股票代码
            decision: BUY/SELL/HOLD/CANCEL
            price: 决策时价格
            prev_close: 前收盘价
            signals: 触发信号列表
            rationale: 决策理由
            timestamp: 时间戳 (ISO format)
            date: 日期 (YYYY-MM-DD)
            context: 额外上下文 (大盘, 板块, 仓位等)
            expected_price: 期望成交价 (用于滑点分析)
        """
        now = timestamp or datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        trade_date = date or datetime.now().strftime('%Y-%m-%d')
        
        entry = TapeEntry(
            timestamp=now,
            date=trade_date,
            code=code,
            decision=decision,
            price=price,
            prev_close=prev_close,
            signals=list(signals),
            rationale=rationale,
            context=context or {},
            expected_price=expected_price or price,
        )
        self.entries.append(entry)
        self._save()
        return entry
    
    def record_rejected(
        self,
        code: str,
        reason: str,
        price: float = 0.0,
        date: str = None,
        context: Dict = None
    ):
        """记录被过滤的决策 (如涨跌停/流动性不足)"""
        trade_date = date or datetime.now().strftime('%Y-%m-%d')
        self.rejected.append({
            'date': trade_date,
            'code': code,
            'price': price,
            'reason': reason,
            'context': context or {},
        })
        self._save()
    
    def update_fill(
        self,
        entry: TapeEntry,
        fill_price: float,
        fill_time: str = None,
        pnl: float = 0.0,
        exit_price: float = 0.0,
        exit_time: str = "",
        buy_fill_price: float = 0.0,  # For SELL: original buy fill price for pnl_pct
    ):
        """
        更新成交信息 (用于 SELL 时记录盈亏)
        
        Args:
            buy_fill_price: 对于 SELL 条目，传入对应 BUY 的成交价，用于正确计算 pnl_pct
        """
        entry.filled = True
        entry.fill_price = fill_price
        entry.fill_time = fill_time or datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        entry.pnl = pnl
        if entry.expected_price > 0:
            entry.slippage = fill_price - entry.expected_price
            entry.slippage_pct = entry.slippage / entry.expected_price if entry.expected_price != 0 else 0
        
        if exit_price > 0:
            entry.exit_price = exit_price
            entry.exit_time = exit_time
            # 计算持仓天数和收益率
            if exit_time and entry.fill_time:
                try:
                    entry_dt = datetime.strptime(entry.fill_time.split()[0], '%Y-%m-%d')
                    exit_dt = datetime.strptime(exit_time.split()[0], '%Y-%m-%d')
                    entry.held_days = (exit_dt - entry_dt).days
                except (ValueError, IndexError):
                    entry.held_days = 0
            
            # 对于 SELL 条目，使用 buy_fill_price 计算收益率
            ref_price = buy_fill_price if buy_fill_price > 0 else entry.fill_price
            if ref_price > 0:
                entry.pnl_pct = (exit_price - ref_price) / ref_price
        
        self._save()
    
    def replay(self, start_date: str = None, end_date: str = None, code: str = None) -> List[TapeEntry]:
        """
        回放历史纸带记录，支持过滤
        
        Args:
            start_date: 开始日期 (YYYY-MM-DD)
            end_date: 结束日期
            code: 股票代码 (None=全部)
        
        Returns:
            过滤后的 TapeEntry 列表
        """
        results = self.entries
        
        if code:
            results = [e for e in results if e.code == code]
        if start_date:
            results = [e for e in results if e.date >= start_date]
        if end_date:
            results = [e for e in results if e.date <= end_date]
        
        return results
    
    def get_summary(self, start_date: str = None, end_date: str = None) -> TapeSummary:
        """
        获取纸带摘要统计
        """
        entries = self.replay(start_date, end_date)
        summary = TapeSummary()
        summary.total_decisions = len(entries)
        
        filled_entries = [e for e in entries if e.filled]
        summary.filled_count = len(filled_entries)
        
        for e in entries:
            if e.decision == "BUY":
                summary.buy_count += 1
            elif e.decision == "SELL":
                summary.sell_count += 1
            elif e.decision == "HOLD":
                summary.hold_count += 1
        
        # 盈亏统计 (只统计完整的买入-卖出对)
        pnl_entries = [e for e in entries if e.pnl_pct != 0]
        if pnl_entries:
            summary.total_pnl = sum(e.pnl for e in pnl_entries)
            wins = [e for e in pnl_entries if e.pnl > 0]
            summary.win_rate = len(wins) / len(pnl_entries) if pnl_entries else 0
            summary.avg_pnl_pct = sum(e.pnl_pct for e in pnl_entries) / len(pnl_entries)
            avg_held = [e.held_days for e in pnl_entries if e.held_days > 0]
            if avg_held:
                summary.avg_held_days = sum(avg_held) / len(avg_held)
        
        # 滑点统计
        slip_entries = [e for e in entries if e.slippage != 0]
        if slip_entries:
            summary.total_slippage = sum(e.slippage for e in slip_entries)
            summary.avg_slippage_pct = sum(e.slippage_pct for e in slip_entries) / len(slip_entries)
        
        # 被过滤统计
        summary.rejected_count = len(self.rejected)
        for r in self.rejected:
            reason = r.get('reason', 'unknown')
            # 提取主要过滤原因 (去掉股票代码)
            key = reason.split(' ')[0] if ' ' in reason else reason
            summary.rejected_reasons[key] = summary.rejected_reasons.get(key, 0) + 1
        
        return summary
    
    def print_tape(self, start_date: str = None, end_date: str = None, code: str = None):
        """打印纸带记录到控制台"""
        entries = self.replay(start_date, end_date, code)
        
        print(f"\n{'='*80}")
        print(f"纸带测试记录 (Paper Trading Tape)")
        print(f"{'='*80}")
        print(f"记录数: {len(entries)}")
        
        if not entries:
            print("暂无记录")
            return
        
        print(f"{'日期':<12} {'代码':<8} {'决策':<6} {'价格':>8} {'盈亏%':>8} {'信号':<20} {'理由'}")
        print("-" * 120)
        
        for e in entries:
            pnl_str = f"{e.pnl_pct:.2%}" if e.pnl_pct != 0 else "-"
            signals_str = ",".join(e.signals[:2]) if e.signals else "-"
            print(f"{e.date:<12} {e.code:<8} {e.decision:<6} {e.price:>8.2f} {pnl_str:>8} {signals_str:<20} {e.rationale}")
        
        # 打印摘要
        summary = self.get_summary(start_date, end_date)
        print(f"\n{'='*80}")
        print("摘要:")
        print(f"  总决策数: {summary.total_decisions}")
        print(f"  买入/卖出/持有: {summary.buy_count}/{summary.sell_count}/{summary.hold_count}")
        print(f"  已成交数: {summary.filled_count}")
        if pnl_entries := [e for e in entries if e.pnl_pct != 0]:
            print(f"  胜率: {summary.win_rate:.2%}")
            print(f"  平均收益率: {summary.avg_pnl_pct:.2%}")
            print(f"  平均持仓天数: {summary.avg_held_days:.1f}")
        if summary.rejected_count > 0:
            print(f"  被过滤决策: {summary.rejected_count}")
            for reason, count in summary.rejected_reasons.items():
                print(f"    - {reason}: {count}")


class PaperTestEngine:
    """
    纸带测试引擎
    
    对历史数据运行策略但不实际下单，记录所有决策并分析:
    - 策略信号质量
    - 涨跌停/流动性过滤效果
    - 滑点估算
    - 模拟收益 vs 实际走势
    """
    
    def __init__(
        self,
        strategy,
        stock_data: Dict,
        tape_path: str = "logs/paper_tape.json",
        initial_cash: float = 100000.0,
    ):
        """
        Args:
            strategy: 策略对象 (需要 generate_signals(code, df) 方法)
            stock_data: {code: DataFrame} 历史数据
            tape_path: 纸带记录文件路径
            initial_cash: 初始资金
        """
        self.strategy = strategy
        self.stock_data = stock_data
        self.recorder = TapeRecorder(tape_path)
        self.initial_cash = initial_cash
        
        # 从 price_limit_checker 导入过滤器
        from core.trading.price_limit_checker import PriceLimitAndLiquidityFilter
        self.filter = PriceLimitAndLiquidityFilter(reject_illiquid=True)
    
    def run(self, start_date: str = None, end_date: str = None) -> TapeSummary:
        """
        运行纸带测试
        
        Returns:
            TapeSummary: 测试摘要
        """
        import pandas as pd
        
        # 获取统一日期范围
        all_dates = set()
        for df in self.stock_data.values():
            all_dates.update(df.index.tolist())
        sorted_dates = sorted(all_dates)
        
        # 过滤日期
        if start_date:
            sorted_dates = [d for d in sorted_dates if d >= pd.Timestamp(start_date)]
        if end_date:
            sorted_dates = [d for d in sorted_dates if d <= pd.Timestamp(end_date)]
        
        cash = self.initial_cash
        positions = {}
        decisions_today = 0
        
        for date in sorted_dates:
            date_key = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)[:10]
            
            for code, df in self.stock_data.items():
                if date not in df.index:
                    continue
                
                # 获取截至前一天的历史数据
                hist_mask = df.index < date
                df_hist = df[hist_mask]
                if len(df_hist) < 20:
                    continue
                
                price = df.loc[date, 'close']
                prev_close = df_hist['close'].iloc[-1]
                
                # 生成策略信号
                signals = self.strategy.generate_signals(code, df_hist)
                signal = signals[0] if signals else 'HOLD'
                
                # 记录决策
                if signal != 'HOLD':
                    rationale = f"策略信号: {','.join(signals)}"
                    
                    if signal == 'BUY':
                        # 涨跌停/流动性检查
                        can_buy, reason = self.filter.can_buy(code, price, prev_close, df_hist)
                        if not can_buy:
                            self.recorder.record_rejected(code, reason, price, date_key)
                            continue
                        
                        # 记录买入决策
                        entry = self.recorder.record_decision(
                            code=code,
                            decision="BUY",
                            price=price,
                            prev_close=prev_close,
                            signals=signals,
                            rationale=rationale,
                            date=date_key,
                            context={'cash': cash, 'position': code in positions}
                        )
                        decisions_today += 1
                        
                        # 模拟成交 (检查是否有足够资金)
                        lot = int(cash / price / 100) * 100
                        if lot > 0:
                            cost = lot * price * 1.0013  # 含手续费
                            if cost <= cash and code not in positions:
                                cash -= cost
                                positions[code] = {'shares': lot, 'avg_price': price}
                                # 更新成交记录
                                self.recorder.update_fill(entry, price, date_key)
                    
                    elif signal == 'SELL' and code in positions:
                        # 跌停检查
                        can_sell, reason = self.filter.can_sell(code, price, prev_close)
                        if not can_sell:
                            self.recorder.record_rejected(code, reason, price, date_key)
                            continue
                        
                        pos = positions[code]
                        pnl = (price - pos['avg_price']) * pos['shares'] * 0.9987  # 含手续费
                        pnl_pct = (price - pos['avg_price']) / pos['avg_price']
                        cash += pos['shares'] * price * 0.9987
                        
                        entry = self.recorder.record_decision(
                            code=code,
                            decision="SELL",
                            price=price,
                            prev_close=prev_close,
                            signals=signals,
                            rationale=rationale,
                            date=date_key,
                            context={'cash': cash}
                        )
                        
                        self.recorder.update_fill(
                            entry, price, date_key, pnl, price, date_key
                        )
                        decisions_today += 1
                        
                        del positions[code]
                
                else:
                    # HOLD 决策 - 每天记录一次
                    if code in positions:
                        pos = positions[code]
                        unrealized_pnl = (price - pos['avg_price']) / pos['avg_price']
                        self.recorder.record_decision(
                            code=code,
                            decision="HOLD",
                            price=price,
                            prev_close=prev_close,
                            signals=[],
                            rationale=f"无信号, 浮动盈亏: {unrealized_pnl:.2%}",
                            date=date_key,
                            context={'unrealized_pnl': unrealized_pnl}
                        )
        
        # 强制平掉所有未平仓头寸
        if positions:
            for code, pos in positions.items():
                if code in self.stock_data:
                    df = self.stock_data[code]
                    if len(df) > 0:
                        last_price = df['close'].iloc[-1]
                        last_date = df.index[-1]
                        pnl = (last_price - pos['avg_price']) * pos['shares']
                        self.recorder.record_decision(
                            code=code,
                            decision="SELL",
                            price=last_price,
                            prev_close=last_price,
                            signals=["FORCE_CLOSE"],
                            rationale="测试结束强制平仓",
                            date=last_date.strftime('%Y-%m-%d') if hasattr(last_date, 'strftime') else str(last_date)[:10]
                        )
                        cash += pos['shares'] * last_price * 0.9987
        
        return self.recorder.get_summary()
