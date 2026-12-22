"""
交易成本模块测试用例
====================
覆盖15+个测试场景，验证A股交易成本计算的正确性
"""

import pytest
from decimal import Decimal

from core.trading.transaction_cost import (
    TransactionCost,
    TransactionCostEstimator,
    calculate_total_cost,
    calculate_net_pnl,
    calculate_commission,
    calculate_stamp_tax,
    calculate_transfer_fee,
    calculate_settlement_fee,
    detect_exchange,
    is_st_stock,
    validate_inputs,
    COMMISSION_RATE_MIN,
    COMMISSION_RATE_MAX,
    MIN_COMMISSION,
    STAMP_TAX_RATE,
    TRANSFER_FEE_RATE,
    SETTLEMENT_FEE_RATE,
    Exchange,
    Side,
)


# ============================================================================
# 辅助函数测试
# ============================================================================

class TestDetectExchange:
    def test_shanghai_stock_6(self):
        assert detect_exchange("600000") == Exchange.SSE
        assert detect_exchange("600519") == Exchange.SSE
        assert detect_exchange("688001") == Exchange.SSE  # 科创板也属上交所

    def test_shenzhen_stock_0(self):
        assert detect_exchange("000001") == Exchange.SZSE
        assert detect_exchange("001696") == Exchange.SZSE

    def test_shenzhen_stock_3(self):
        assert detect_exchange("300001") == Exchange.SZSE
        assert detect_exchange("300750") == Exchange.SZSE

    def test_unknown_code(self):
        assert detect_exchange("999999") == Exchange.UNKNOWN
        assert detect_exchange("") == Exchange.UNKNOWN

    def test_code_with_whitespace(self):
        assert detect_exchange("  600000  ") == Exchange.SSE


class TestIsStStock:
    def test_st_stocks(self):
        assert is_st_stock("ST宜化") is True
        assert is_st_stock("*ST东海") is True
        assert is_st_stock("S*ST中纺") is True
        assert is_st_stock("SST生化") is True

    def test_normal_stocks(self):
        assert is_st_stock("600000") is False
        assert is_st_stock("000001") is False
        assert is_st_stock("300750") is False

    def test_case_insensitive(self):
        assert is_st_stock("st宜化") is True
        assert is_st_stock("*st东海") is True


class TestCalculateCommission:
    def test_normal_commission(self):
        """1000股@20元，成交额20000元，佣金率0.03%，佣金=6元"""
        turnover = 20 * 1000
        commission = calculate_commission(turnover, COMMISSION_RATE_MIN)
        assert commission == 6.0

    def test_minimum_commission(self):
        """小额交易：100股@10元，成交额1000元，佣金=5元（最低）"""
        turnover = 10 * 100
        commission = calculate_commission(turnover, COMMISSION_RATE_MIN)
        assert commission == MIN_COMMISSION  # 3元 < 5元，取最低5元

    def test_minimum_commission_exact(self):
        """佣金正好为5元下限：成交额16666元，佣金=4.9998≈5元"""
        # 5 / 0.0003 = 16666.67
        turnover = 16667
        commission = calculate_commission(turnover, COMMISSION_RATE_MIN)
        assert commission == 5.0

    def test_high_commission_rate(self):
        """高佣金率：1000股@20元，成交额20000元，佣金率0.1%，佣金=20元"""
        turnover = 20 * 1000
        commission = calculate_commission(turnover, COMMISSION_RATE_MAX)
        assert commission == 20.0

    def test_fractional_shares(self):
        """零股：50股@10元，成交额500元，佣金=5元（最低）"""
        turnover = 10 * 50
        commission = calculate_commission(turnover, COMMISSION_RATE_MIN)
        assert commission == MIN_COMMISSION


class TestCalculateStampTax:
    def test_sell_stamp_tax(self):
        """卖出1000股@11元，成交额11000元，印花税=11元"""
        turnover = 11 * 1000
        stamp_tax = calculate_stamp_tax(turnover)
        assert stamp_tax == round(turnover * STAMP_TAX_RATE, 2)
        assert stamp_tax == 11.0


class TestCalculateTransferFee:
    def test_transfer_fee(self):
        """过户费：成交额10000元，过户费=0.1元"""
        turnover = 10000
        fee = calculate_transfer_fee(turnover)
        assert fee == round(turnover * TRANSFER_FEE_RATE, 2)
        assert fee == 0.1


class TestCalculateSettlementFee:
    def test_settlement_fee(self):
        """结算费：成交额10000元，结算费=0.1元"""
        turnover = 10000
        fee = calculate_settlement_fee(turnover)
        assert fee == round(turnover * SETTLEMENT_FEE_RATE, 2)
        assert fee == 0.1


# ============================================================================
# 核心函数测试
# ============================================================================

class TestCalculateTotalCost:
    # ------------------------------------------------------------------
    # 沪市主板
    # ------------------------------------------------------------------
    def test_sse_buy_1000_at_10(self):
        """沪市主板买入：1000股@10元，验证各项费用"""
        result = calculate_total_cost("600000", 10.0, 1000, "buy")
        turnover = 10000.0

        assert result["code"] == "600000"
        assert result["side"] == "buy"
        assert result["shares"] == 1000
        assert result["price"] == 10.0
        assert result["turnover"] == turnover
        # 佣金：10000 * 0.0003 = 3元 < 5元，取5元
        assert result["commission"] == 5.0
        # 过户费（上交所）：10000 * 0.00001 = 0.1元
        assert result["transfer_fee"] == 0.1
        # 结算费（深交所）：0
        assert result["settlement_fee"] == 0.0
        # 印花税（买入）：0
        assert result["stamp_tax"] == 0.0
        # 总成本 = 佣金 + 过户费 = 5 + 0.1 = 5.1
        assert result["total_cost"] == 5.1
        # 净成本 = 成交额 + 总成本 = 10000 + 5.1 = 10005.1
        assert result["net_cost"] == 10005.1
        assert result["exchange"] == "SSE"
        assert result["is_st"] is False

    def test_sse_sell_1000_at_11(self):
        """沪市主板卖出：1000股@11元，验证印花税和净盈亏"""
        result = calculate_total_cost("600000", 11.0, 1000, "sell")
        turnover = 11000.0

        assert result["turnover"] == turnover
        # 佣金：11000 * 0.0003 = 3.3元 < 5元，取5元
        assert result["commission"] == 5.0
        # 过户费（上交所）：11000 * 0.00001 = 0.11元
        assert result["transfer_fee"] == 0.11
        # 结算费（卖出时也=0）
        assert result["settlement_fee"] == 0.0
        # 印花税（卖出）：11000 * 0.001 = 11.0元
        assert result["stamp_tax"] == 11.0
        # 总成本 = 佣金 + 过户费 + 印花税 = 5 + 0.11 + 11 = 16.11
        assert result["total_cost"] == 16.11
        # 净成本（卖出为负=收入）：11000 - 16.11 = 10983.89
        assert result["net_cost"] == 10983.89

    # ------------------------------------------------------------------
    # 深市
    # ------------------------------------------------------------------
    def test_szse_buy_no_transfer_fee(self):
        """深市买入：验证过户费为0但有结算费"""
        result = calculate_total_cost("000001", 10.0, 1000, "buy")
        turnover = 10000.0

        assert result["exchange"] == "SZSE"
        assert result["transfer_fee"] == 0.0  # 深市无过户费
        # 结算费（深交所）：10000 * 0.00001 = 0.1元
        assert result["settlement_fee"] == 0.1
        # 佣金：10000 * 0.0003 = 3元 < 5元，取5元
        assert result["commission"] == 5.0
        # 总成本 = 佣金 + 结算费 = 5 + 0.1 = 5.1
        assert result["total_cost"] == 5.1

    def test_szse_sell_with_settlement_fee(self):
        """深市卖出：验证印花税+结算费"""
        result = calculate_total_cost("000001", 11.0, 1000, "sell")
        turnover = 11000.0

        assert result["exchange"] == "SZSE"
        assert result["transfer_fee"] == 0.0
        # 结算费（深交所）：11000 * 0.00001 = 0.11元
        assert result["settlement_fee"] == 0.11
        # 印花税：11000 * 0.001 = 11.0元
        assert result["stamp_tax"] == 11.0
        # 总成本 = 佣金(5) + 结算费(0.11) + 印花税(11) = 16.11
        assert result["total_cost"] == 16.11

    # ------------------------------------------------------------------
    # ST股
    # ------------------------------------------------------------------
    def test_st_sell_has_stamp_tax_and_notice(self):
        """ST股卖出：验证有印花税且有提示"""
        result = calculate_total_cost("*ST东海", 2.0, 1000, "sell")
        turnover = 2000.0

        assert result["is_st"] is True
        # ST股印花税与普通股票相同
        assert result["stamp_tax"] == round(turnover * STAMP_TAX_RATE, 2)
        assert result["stamp_tax"] == 2.0
        assert "ST" in result["st_notice"]
        assert "印花税" in result["st_notice"]

    # ------------------------------------------------------------------
    # 大额卖出
    # ------------------------------------------------------------------
    def test_large_sell_no_cap(self):
        """大额卖出：A股印花税无限额"""
        # 100万股@50元，成交额5000万
        result = calculate_total_cost("600000", 50.0, 1_000_000, "sell")
        turnover = 50.0 * 1_000_000  # 5000万

        assert result["stamp_tax"] == round(turnover * STAMP_TAX_RATE, 2)
        assert result["stamp_tax"] == 50000.0  # 5000万 * 0.1%
        # 无印花税上限

    # ------------------------------------------------------------------
    # 佣金率测试
    # ------------------------------------------------------------------
    def test_normal_commission_rate(self):
        """正常佣金：1000股@20元，按0.03%计算，佣金=6元"""
        result = calculate_total_cost("600000", 20.0, 1000, "buy")
        assert result["commission"] == 6.0

    def test_high_commission_rate(self):
        """高佣金率：1000股@20元，按0.1%计算，佣金=20元"""
        result = calculate_total_cost(
            "600000", 20.0, 1000, "buy", commission_rate=0.001
        )
        assert result["commission"] == 20.0

    # ------------------------------------------------------------------
    # 零股交易
    # ------------------------------------------------------------------
    def test_odd_lot_50_shares(self):
        """零股交易：50股@10元"""
        result = calculate_total_cost("600000", 10.0, 50, "buy")
        turnover = 500.0

        assert result["shares"] == 50
        assert result["turnover"] == turnover
        # 佣金：500 * 0.0003 = 0.15元 < 5元，取5元
        assert result["commission"] == 5.0
        # 过户费：500 * 0.00001 = 0.005 ≈ 0.01（四舍五入到分）
        assert result["transfer_fee"] == 0.01
        assert result["total_cost"] == 5.01


# ============================================================================
# 净盈亏计算测试
# ============================================================================

class TestCalculateNetPnl:
    def test_profit_scenario(self):
        """净盈亏计算：买入10元卖出11元，1000股，验证净收益"""
        net_pnl = calculate_net_pnl(buy_price=10.0, sell_price=11.0, shares=1000)
        # 买入：成交额10000，佣金5（>3），过户费0.1，总成本10005.1
        # 卖出：成交额11000，佣金5，过户费0.11，印花税11，净收入10983.89
        # 净盈亏 = 10983.89 - 10005.1 = 978.79
        assert net_pnl > 0
        assert abs(net_pnl - 978.79) < 0.1

    def test_loss_scenario(self):
        """亏损场景：买入11元卖出10元，验证净亏损"""
        net_pnl = calculate_net_pnl(buy_price=11.0, sell_price=10.0, shares=1000)
        # 买入：成交额11000，佣金5，过户费0.11，总成本11005.11
        # 卖出：成交额10000，佣金5，过户费0.1，印花税10，净收入9984.9
        # 净盈亏 = 9984.9 - 11005.11 = -1020.21
        assert net_pnl < 0
        assert abs(net_pnl - (-1020.21)) < 0.1

    def test_break_even_approximately(self):
        """盈亏平衡：忽略费用时约等于0"""
        # 在极小成交额下，佣金下限5元主导，导致小额亏损
        net_pnl = calculate_net_pnl(buy_price=1.0, sell_price=1.001, shares=100)
        # 买入成交额100，佣金5，过户费0.001，总1005.001
        # 卖出成交额100.1，佣金5，过户费0.001，印花税0.1001，净收入95
        # 净盈亏约 -910，小额交易佣金下限影响巨大
        assert isinstance(net_pnl, float)


# ============================================================================
# 批量计算器测试
# ============================================================================

class TestTransactionCostEstimator:
    def test_batch_calculation(self):
        """批量计算：多只股票同时计算"""
        estimator = TransactionCostEstimator()
        trades = [
            {"code": "600000", "price": 10.0, "shares": 1000, "side": "buy"},
            {"code": "000001", "price": 11.0, "shares": 500, "side": "sell"},
            {"code": "300750", "price": 50.0, "shares": 100, "side": "buy"},
        ]
        results = estimator.estimate(trades)

        assert len(results) == 3
        assert results[0]["code"] == "600000"
        assert results[0]["exchange"] == "SSE"
        assert results[1]["code"] == "000001"
        assert results[1]["exchange"] == "SZSE"
        assert results[2]["code"] == "300750"
        assert results[2]["exchange"] == "SZSE"

    def test_estimate_pnl(self):
        """批量计算持仓盈亏"""
        estimator = TransactionCostEstimator()
        positions = [
            {"code": "600000", "buy_price": 10.0, "sell_price": 11.0, "shares": 1000},
            {"code": "000001", "buy_price": 20.0, "sell_price": 18.0, "shares": 500},
        ]
        results = estimator.estimate_pnl(positions)

        assert len(results) == 2
        assert results[0]["net_pnl"] > 0
        assert results[1]["net_pnl"] < 0


# ============================================================================
# 边界条件测试
# ============================================================================

class TestBoundaryConditions:
    def test_price_zero_raises(self):
        """边界：价格为0时抛出异常"""
        with pytest.raises(ValueError, match="价格必须为正数"):
            calculate_total_cost("600000", 0.0, 1000, "buy")

    def test_price_negative_raises(self):
        """边界：价格为负数时抛出异常"""
        with pytest.raises(ValueError, match="价格必须为正数"):
            calculate_total_cost("600000", -10.0, 1000, "buy")

    def test_shares_zero_raises(self):
        """边界：shares为0时抛出异常"""
        with pytest.raises(ValueError, match="股份数量必须为正整数"):
            calculate_total_cost("600000", 10.0, 0, "buy")

    def test_shares_negative_raises(self):
        """边界：shares为负数时抛出异常"""
        with pytest.raises(ValueError, match="股份数量必须为正整数"):
            calculate_total_cost("600000", 10.0, -100, "buy")

    def test_empty_code_raises(self):
        """边界：股票代码为空时抛出异常"""
        with pytest.raises(ValueError, match="股票代码必须为非空字符串"):
            calculate_total_cost("", 10.0, 1000, "buy")

    def test_invalid_side_raises(self):
        """边界：side无效时抛出异常"""
        with pytest.raises(ValueError, match="side 必须为 'buy' 或 'sell'"):
            calculate_total_cost("600000", 10.0, 1000, "hold")

    def test_net_pnl_price_zero_raises(self):
        """净盈亏计算：价格为0时抛出异常"""
        with pytest.raises(ValueError):
            calculate_net_pnl(0.0, 11.0, 1000)

    def test_net_pnl_shares_zero_raises(self):
        """净盈亏计算：shares为0时抛出异常"""
        with pytest.raises(ValueError):
            calculate_net_pnl(10.0, 11.0, 0)


# ============================================================================
# DataClass 测试
# ============================================================================

class TestTransactionCostDataclass:
    def test_dataclass_creation(self):
        """验证TransactionCost dataclass创建和属性"""
        tc = TransactionCost(
            code="600000",
            side="buy",
            shares=1000,
            price=10.0,
            turnover=10000.0,
            commission=5.0,
            stamp_tax=0.0,
            transfer_fee=0.1,
            settlement_fee=0.0,
            total_cost=5.1,
            net_cost=10005.1,
            exchange="SSE",
            is_st=False,
            st_notice="",
        )
        assert tc.code == "600000"
        assert tc.side == "buy"
        assert tc.commission == 5.0
        assert tc.stamp_tax == 0.0

    def test_to_dict(self):
        """验证to_dict方法"""
        tc = TransactionCost(
            code="600000",
            side="buy",
            shares=1000,
            price=10.0,
            turnover=10000.0,
            commission=5.0,
        )
        d = tc.to_dict()
        assert isinstance(d, dict)
        assert d["code"] == "600000"
        assert d["commission"] == 5.0
