"""
Integration tests for price limit filter + tape reader + backtest engine
Tests cross-module interactions
"""
import pytest
import tempfile
import pandas as pd
import numpy as np
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.trading.price_limit_checker import (
    classify_stock, MarketBoard, PriceLimitAndLiquidityFilter,
    check_price_limit, LimitState
)
from core.trading.tape_reader import TapeRecorder
from strategy_framework import TrendFollowingStrategy


def _make_stock_data(base_price: float, days: int = 60, volatility: float = 0.03) -> pd.DataFrame:
    """Generate synthetic stock data for testing."""
    np.random.seed(42)
    dates = pd.bdate_range(end=datetime.now().strftime('%Y%m%d'), periods=days)
    prices = [base_price]
    for _ in range(days - 1):
        change = np.random.normal(0, volatility)
        prices.append(prices[-1] * (1 + change))
    
    df = pd.DataFrame({
        'open': [p * (1 + np.random.normal(0, 0.01)) for p in prices],
        'high': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
        'low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices],
        'close': prices,
        'volume': np.random.randint(100000, 5000000, days),
        'amount': np.random.randint(1e7, 5e8, days),
    }, index=dates)
    return df


class TestStockClassification:
    """Test stock code classification across all A-share boards"""

    def test_main_board_60(self):
        assert classify_stock("600036", "招商银行") == MarketBoard.MAIN_BOARD

    def test_main_board_000(self):
        assert classify_stock("000001", "平安银行") == MarketBoard.MAIN_BOARD

    def test_chinext(self):
        assert classify_stock("300750", "宁德时代") == MarketBoard.CHINEXT

    def test_star_market(self):
        assert classify_stock("688981", "中芯国际") == MarketBoard.STAR

    def test_bse(self):
        assert classify_stock("830799", "北交所") == MarketBoard.BSE

    def test_st_stock(self):
        assert classify_stock("000420", "ST吉林") == MarketBoard.ST

    def test_all_boards_classification(self):
        """Validate all board types with their correct ratios"""
        expected = {
            ("600519", "贵州茅台"): MarketBoard.MAIN_BOARD,
            ("000002", "万科A"): MarketBoard.MAIN_BOARD,
            ("300001", "特锐德"): MarketBoard.CHINEXT,
            ("688001", "华兴源创"): MarketBoard.STAR,
            ("830001", "北交所"): MarketBoard.BSE,
            ("000420", "ST某某"): MarketBoard.ST,
        }
        for (code, name), expected_board in expected.items():
            assert classify_stock(code, name) == expected_board


class TestPriceLimitFilterIntegration:
    """Test filter behavior with realistic A-stock scenarios"""

    def test_cannot_buy_limit_up_main(self):
        f = PriceLimitAndLiquidityFilter()
        can, reason = f.can_buy("600519", 11.0, 10.0)
        assert not can, reason
        assert "涨停" in reason

    def test_cannot_buy_limit_up_chinext(self):
        f = PriceLimitAndLiquidityFilter()
        can, reason = f.can_buy("300750", 60.0, 50.0)
        assert not can
        assert "涨停" in reason

    def test_cannot_sell_limit_down_star(self):
        f = PriceLimitAndLiquidityFilter()
        can, reason = f.can_sell("688981", 80.0, 100.0)
        assert not can
        assert "跌停" in reason

    def test_st_5pct_limit(self):
        f = PriceLimitAndLiquidityFilter()
        can_buy, reason = f.can_buy("000420", 5.25, 5.0, name="ST某某")
        assert not can_buy
        assert "涨停" in reason

    def test_near_limit_buy_rejected(self):
        f = PriceLimitAndLiquidityFilter(near_limit_threshold=0.02)
        can, reason = f.can_buy("600519", 10.8, 10.0)
        assert not can
        assert "追高" in reason

    def test_normal_stock_passes(self):
        f = PriceLimitAndLiquidityFilter(reject_illiquid=False)
        can, reason = f.can_buy("600519", 110.0, 108.0)
        assert can, reason

    def test_batch_filter_removes_limit_up(self):
        f = PriceLimitAndLiquidityFilter(reject_limit_orders=True, reject_illiquid=False)
        price_data = {
            "600519": pd.DataFrame({"close": [11.0]}),
            "000001": pd.DataFrame({"close": [16.5]}),
            "300750": pd.DataFrame({"close": [200.0]}),
        }
        prev_closes = {"600519": 10.0, "000001": 16.5, "300750": 195.0}
        result = f.filter_stocks(
            ["600519", "000001", "300750"], price_data, prev_closes
        )
        assert "600519" not in result
        assert "000001" in result
        assert "300750" in result


class TestTapeRecorderIntegration:
    """Test tape recorder with backtest-style workflow"""

    def test_full_backtest_simulation(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            tape_path = f.name
        
        recorder = TapeRecorder(tape_path)
        
        # Simulate 10 trades
        entries = []
        for i in range(10):
            entry = recorder.record_decision(
                code="600519",
                decision="BUY",
                price=1800.0 + i * 10,
                prev_close=1790.0 + i * 10,
                signals=["MA_CROSS"],
                rationale=f"模拟买入 #{i}",
                date=f"2026-04-{i+1:02d}",
                expected_price=1800.0 + i * 10
            )
            entries.append(entry)
            recorder.update_fill(entry, entry.price + 0.5)
        
        summary = recorder.get_summary()
        assert summary.total_decisions == 10
        assert summary.filled_count == 10

    def test_replay_and_filtering(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            tape_path = f.name
        
        recorder = TapeRecorder(tape_path)
        
        # Mix of stocks on different dates
        for code in ["600519", "000001", "300750"]:
            for i in range(3):
                recorder.record_decision(
                    code=code, decision="BUY", price=100.0,
                    prev_close=99.0, signals=["S"], rationale="r",
                    date=f"2026-04-{i+1:02d}"
                )
        
        # Filter by code
        result = recorder.replay(code="600519")
        assert len(result) == 3
        
        # Filter by date range
        result = recorder.replay(start_date="2026-04-02")
        assert len(result) == 6  # 3 stocks × 2 days (Apr 2-3)


class TestStrategyFilterCompatibility:
    """Test strategies work with the filter"""

    def test_trend_following_strategy_creation(self):
        """Verify strategy constructor with correct params"""
        strategy = TrendFollowingStrategy(short_ma=5, long_ma=20)
        assert strategy.short_ma == 5
        assert strategy.long_ma == 20
        assert "MA" in strategy.name

    def test_strategy_signals_with_filter(self):
        """Test that strategy signals can pass through filter"""
        f = PriceLimitAndLiquidityFilter(reject_illiquid=False)
        df = _make_stock_data(100.0, days=60)
        
        # Normal price movement should pass filter
        prev_close = df['close'].iloc[-2]
        current_price = df['close'].iloc[-1]
        can_buy, reason = f.can_buy("600519", current_price, prev_close, df)
        assert can_buy or "追高" in reason  # May or may not be near limit
