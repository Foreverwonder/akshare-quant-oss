"""
Test price limit and liquidity checker for Chinese A-share market
"""
import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.trading.price_limit_checker import (
    MarketBoard, LimitState, classify_stock, calculate_limit_prices,
    check_price_limit, check_liquidity, PriceLimitAndLiquidityFilter
)


class TestClassifyStock:
    """股票代码分类测试"""

    def test_main_board_60(self):
        assert classify_stock("600519") == MarketBoard.MAIN_BOARD

    def test_main_board_000(self):
        assert classify_stock("000001") == MarketBoard.MAIN_BOARD

    def test_chinext_300(self):
        assert classify_stock("300750") == MarketBoard.CHINEXT

    def test_star_688(self):
        assert classify_stock("688981") == MarketBoard.STAR

    def test_st_stock(self):
        assert classify_stock("000420", "ST吉恩") == MarketBoard.ST

    def test_star_without_st_name(self):
        # 科创板688不是ST
        assert classify_stock("688001") == MarketBoard.STAR

    def test_bse_8(self):
        assert classify_stock("830799") == MarketBoard.BSE

    def test_default(self):
        assert classify_stock("999999") == MarketBoard.MAIN_BOARD


class TestCalculateLimitPrices:
    """涨跌停价计算测试"""

    def test_main_board_10pct(self):
        up, down = calculate_limit_prices(10.0, MarketBoard.MAIN_BOARD)
        assert up == 11.0
        assert down == 9.0

    def test_chinext_20pct(self):
        up, down = calculate_limit_prices(10.0, MarketBoard.CHINEXT)
        assert up == 12.0
        assert down == 8.0

    def test_star_20pct(self):
        up, down = calculate_limit_prices(50.0, MarketBoard.STAR)
        assert up == 60.0
        assert down == 40.0

    def test_st_5pct(self):
        up, down = calculate_limit_prices(10.0, MarketBoard.ST)
        assert up == 10.5
        assert down == 9.5

    def test_rounding(self):
        # 测试四舍五入
        up, down = calculate_limit_prices(10.03, MarketBoard.MAIN_BOARD)
        assert up == round(10.03 * 1.1, 2)
        assert down == round(10.03 * 0.9, 2)


class TestCheckPriceLimit:
    """涨跌停检查测试"""

    def test_normal_price(self):
        result = check_price_limit("600519", 110.0, 108.0)
        assert result.limit_state == LimitState.NORMAL
        assert result.can_buy
        assert result.can_sell

    def test_limit_up_main_board(self):
        prev_close = 10.0
        limit_up = 11.0  # 10.0 * 1.1
        result = check_price_limit("600519", limit_up, prev_close)
        assert result.limit_state == LimitState.LIMIT_UP
        assert not result.can_buy
        assert result.can_sell

    def test_limit_down_main_board(self):
        prev_close = 10.0
        limit_down = 9.0  # 10.0 * 0.9
        result = check_price_limit("600519", limit_down, prev_close)
        assert result.limit_state == LimitState.LIMIT_DOWN
        assert result.can_buy
        assert not result.can_sell

    def test_limit_up_chinext(self):
        prev_close = 20.0
        limit_up = 24.0  # 20.0 * 1.2
        result = check_price_limit("300750", limit_up, prev_close)
        assert result.limit_state == LimitState.LIMIT_UP
        assert not result.can_buy

    def test_limit_down_star(self):
        prev_close = 100.0
        limit_down = 80.0  # 100.0 * 0.8
        result = check_price_limit("688001", limit_down, prev_close)
        assert result.limit_state == LimitState.LIMIT_DOWN
        assert result.can_buy
        assert not result.can_sell

    def test_near_limit_up(self):
        prev_close = 10.0
        limit_up = 11.0
        # Price within 2% of limit up
        result = check_price_limit("600519", 10.9, prev_close, near_limit_threshold=0.02)
        assert result.limit_state == LimitState.NEAR_LIMIT_UP
        assert result.can_buy  # can still buy but with warning

    def test_near_limit_down(self):
        prev_close = 10.0
        limit_down = 9.0
        result = check_price_limit("600519", 9.1, prev_close, near_limit_threshold=0.02)
        assert result.limit_state == LimitState.NEAR_LIMIT_DOWN
        assert result.can_sell

    def test_zero_prev_close(self):
        result = check_price_limit("600519", 10.0, 0.0)
        assert result.can_buy
        assert result.can_sell
        assert "跳过" in result.reason

    def test_st_5pct_limit(self):
        prev_close = 5.0
        limit_up = 5.25  # 5.0 * 1.05
        result = check_price_limit("000420", limit_up, prev_close, name="ST某某")
        assert result.limit_state == LimitState.LIMIT_UP
        assert not result.can_buy


class TestCheckLiquidity:
    """流动性检查测试"""

    def _make_df(self, amounts, volumes, turnover_ratios):
        return pd.DataFrame({
            "amount": amounts,
            "volume": volumes,
            "turnover_ratio": turnover_ratios
        })

    def test_liquid_stock(self):
        df = self._make_df(
            [1e9, 1.2e9, 0.8e9, 1.1e9, 0.9e9],  # 5日均额约10亿 = 100000万
            [500000, 600000, 400000, 550000, 450000],
            [3.0, 3.5, 2.5, 3.2, 2.8]
        )
        result = check_liquidity("600519", df, min_turnover_5d=5000)
        assert result.is_liquid
        assert result.liquidity_score > 0.5

    def test_illiquid_low_turnover(self):
        df = self._make_df(
            [1e7, 0.8e7, 1.2e7, 0.9e7, 1.1e7],  # 5日均额约1000万 = 1000万 (低于5000万)
            [500, 400, 600, 300, 450],             # 5日均量约450手 (低于1000手)
            [0.3, 0.2, 0.5, 0.4, 0.3]              # 5日均换手率约0.34% (低于1%)
        )
        result = check_liquidity("830001", df)
        assert not result.is_liquid

    def test_insufficient_data(self):
        df = pd.DataFrame({"amount": [1e8, 1.2e8]})
        result = check_liquidity("600519", df)
        assert not result.is_liquid
        assert "不足" in result.reason

    def test_none_data(self):
        result = check_liquidity("600519", None)
        assert not result.is_liquid

    def test_liquidity_score_range(self):
        df = self._make_df(
            [1e9] * 5,
            [500000] * 5,
            [5.0] * 5
        )
        result = check_liquidity("600519", df)
        assert 0.0 <= result.liquidity_score <= 1.0


class TestPriceLimitAndLiquidityFilter:
    """综合过滤器测试"""

    def _make_df(self, amounts, volumes):
        return pd.DataFrame({
            "amount": amounts,
            "volume": volumes,
            "close": [10.0] * len(amounts)
        })

    def test_can_buy_normal(self):
        f = PriceLimitAndLiquidityFilter()
        can, reason = f.can_buy("600519", 110.0, 108.0)
        assert can

    def test_cannot_buy_limit_up(self):
        f = PriceLimitAndLiquidityFilter()
        can, reason = f.can_buy("600519", 11.0, 10.0)
        assert not can
        assert "涨停" in reason

    def test_cannot_sell_limit_down(self):
        f = PriceLimitAndLiquidityFilter()
        can, reason = f.can_sell("600519", 9.0, 10.0)
        assert not can
        assert "跌停" in reason

    def test_can_sell_limit_up(self):
        # 涨停时可以卖出
        f = PriceLimitAndLiquidityFilter()
        can, reason = f.can_sell("600519", 11.0, 10.0)
        assert can

    def test_can_buy_limit_down(self):
        # 跌停时可以买入 (虽然不合理但技术上可行)
        f = PriceLimitAndLiquidityFilter()
        can, reason = f.can_buy("600519", 9.0, 10.0)
        # 跌停时应该可以买入（有人卖出）
        assert can

    def test_filter_batch(self):
        f = PriceLimitAndLiquidityFilter(reject_limit_orders=True, reject_illiquid=False)
        codes = ["600519", "000001", "300750"]
        price_data = {
            "600519": pd.DataFrame({"close": [110.0]}),
            "000001": pd.DataFrame({"close": [17.0]}),
            "300750": pd.DataFrame({"close": [200.0]}),
        }
        prev_closes = {
            "600519": 108.0,
            "000001": 16.5,
            "300750": 195.0,
        }
        result = f.filter_stocks(codes, price_data, prev_closes)
        assert len(result) == 3  # All normal, all pass

    def test_filter_removes_limit_up(self):
        f = PriceLimitAndLiquidityFilter(reject_limit_orders=True, reject_illiquid=False)
        codes = ["600519", "000001"]
        price_data = {
            "600519": pd.DataFrame({"close": [11.0]}),  # 涨停
            "000001": pd.DataFrame({"close": [16.5]}),
        }
        prev_closes = {"600519": 10.0, "000001": 16.5}
        result = f.filter_stocks(codes, price_data, prev_closes)
        assert "600519" not in result
        assert "000001" in result

    def test_filter_with_illiquid_rejection(self):
        f = PriceLimitAndLiquidityFilter(reject_limit_orders=True, reject_illiquid=True)
        codes = ["600519"]
        price_data = {
            "600519": pd.DataFrame({
                "amount": [1e7] * 5,  # 5日均额约1000万 (低于5000万)
                "volume": [500] * 5,   # 5日均量500手 (低于1000手)
                "turnover_ratio": [0.5] * 5,
                "close": [108.0] * 5,
            }),
        }
        prev_closes = {"600519": 107.0}
        result = f.filter_stocks(codes, price_data, prev_closes)
        assert len(result) == 0  # Illiquid stock should be filtered out

    def test_filter_with_illiquid_allowed(self):
        f = PriceLimitAndLiquidityFilter(reject_limit_orders=True, reject_illiquid=False)
        codes = ["600519"]
        price_data = {
            "600519": pd.DataFrame({
                "amount": [1e7] * 5,
                "volume": [500] * 5,
                "turnover_ratio": [0.5] * 5,
                "close": [108.0] * 5,
            }),
        }
        prev_closes = {"600519": 107.0}
        result = f.filter_stocks(codes, price_data, prev_closes)
        assert len(result) == 1  # Illiquid but reject_illiquid=False

    def test_near_limit_up_rejected_for_buy(self):
        f = PriceLimitAndLiquidityFilter(near_limit_threshold=0.02)
        prev_close = 10.0
        limit_up = 11.0
        near_price = 10.85  # Very close to limit up
        can, reason = f.can_buy("600519", near_price, prev_close)
        assert not can
        assert "追高" in reason


class TestLimitStateEnum:
    """LimitState枚举测试"""
    def test_states(self):
        assert LimitState.NORMAL.value == "normal"
        assert LimitState.LIMIT_UP.value == "limit_up"
        assert LimitState.LIMIT_DOWN.value == "limit_down"
        assert LimitState.NEAR_LIMIT_UP.value == "near_limit_up"
        assert LimitState.NEAR_LIMIT_DOWN.value == "near_limit_down"


class TestMarketBoardEnum:
    """MarketBoard枚举测试"""
    def test_main_board_ratio(self):
        assert MarketBoard.MAIN_BOARD.value[1] == 0.10

    def test_chinext_ratio(self):
        assert MarketBoard.CHINEXT.value[1] == 0.20

    def test_star_ratio(self):
        assert MarketBoard.STAR.value[1] == 0.20

    def test_st_ratio(self):
        assert MarketBoard.ST.value[1] == 0.05

    def test_bse_ratio(self):
        assert MarketBoard.BSE.value[1] == 0.30
