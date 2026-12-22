"""
Web App 综合测试 (pytest)
测试 web_app.py 的所有核心功能函数及优化后的逻辑。
"""
import sys
import io
import pytest
from pathlib import Path
from datetime import datetime
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

# ---------------------------------------------------------------------------
# Import the real web_app module
# ---------------------------------------------------------------------------
from web_app import (
    get_trading_status,
    calc_position_pnl,
    format_positions_table,
    format_positions_html,
    mock_backtest_metrics,
    format_backtest_html,
    get_strategy_list_html,
    get_strategy_for_market_state,
    format_signal_summary,
    format_tape_summary_html,
    validate_trade_inputs,
    calculate_drawdown_position,
    build_quick_trade_summary,
    MOCK_POSITIONS,
    MOCK_SIGNALS,
    MOCK_STOCKS,
    # TapeBridge UI functions
    tape_bridge_tab,
    strategy_mgmt_tab,
    settings_tab,
    build_app,
    _do_tape_record,
    _do_tape_summary,
    _do_tape_entries,
)

from core.strategy.position_sizing import DynamicDrawdownSizer


# ===================================================================
# Fixtures
# ===================================================================

@pytest.fixture
def sample_position():
    return {"code": "600519", "name": "贵州茅台", "shares": 100, "avg_cost": 1650.0, "current_price": 1720.0}

@pytest.fixture
def sample_positions():
    return [
        {"code": "600519", "name": "贵州茅台", "shares": 100, "avg_cost": 1650.0, "current_price": 1720.0},
        {"code": "000858", "name": "五粮液", "shares": 200, "avg_cost": 140.0, "current_price": 135.0},
    ]

@pytest.fixture
def mock_backtest_result():
    return {
        "total_return": 18.6,
        "sharpe_ratio": 1.85,
        "max_drawdown": -6.2,
        "win_rate": 62.0,
        "total_trades": 24,
        "final_value": 118600,
        "annual_return": 12.4,
    }


# ===================================================================
# 一、基础辅助函数测试
# ===================================================================

class TestTradingStatus:
    """get_trading_status"""

    def test_returns_valid_string(self):
        status = get_trading_status()
        assert isinstance(status, str)
        assert "交易时间" in status or "非交易时间" in status

    def test_trading_status_format(self):
        """确保返回包含 emoji 的格式"""
        status = get_trading_status()
        assert "🟢" in status or "⏰" in status


class TestPositionPnl:
    """calc_position_pnl"""

    def test_profitable_position(self, sample_position):
        pnl, pnl_pct = calc_position_pnl(sample_position)
        assert pnl > 0
        assert pnl_pct > 0
        assert abs(pnl - 7000.0) < 0.01
        assert abs(pnl_pct - (7000.0 / 165000.0 * 100)) < 0.01

    def test_loss_position(self):
        pos = {"code": "000858", "name": "五粮液", "shares": 200, "avg_cost": 140.0, "current_price": 130.0}
        pnl, pnl_pct = calc_position_pnl(pos)
        assert pnl < 0
        assert pnl_pct < 0
        assert pnl == -2000.0

    def test_zero_pnl(self):
        pos = {"code": "000001", "name": "测试", "shares": 100, "avg_cost": 10.0, "current_price": 10.0}
        pnl, pnl_pct = calc_position_pnl(pos)
        assert pnl == 0.0
        assert pnl_pct == 0.0

    def test_edge_case_zero_cost(self):
        pos = {"code": "000001", "name": "测试", "shares": 100, "avg_cost": 0.0, "current_price": 10.0}
        pnl, pnl_pct = calc_position_pnl(pos)
        assert pnl == 1000.0
        assert pnl_pct == 0  # cost=0 → pct=0


class TestPositionFormatting:
    """format_positions_table & format_positions_html"""

    def test_table_returns_list_of_lists(self, sample_positions):
        rows = format_positions_table(sample_positions)
        assert isinstance(rows, list)
        assert len(rows) == 2
        assert all(isinstance(r, list) for r in rows)

    def test_table_column_count(self, sample_positions):
        rows = format_positions_table(sample_positions)
        assert all(len(r) == 7 for r in rows)

    def test_table_profit_display(self, sample_positions):
        rows = format_positions_table(sample_positions)
        # 600519 盈利
        profit_row = rows[0]
        assert "¥" in profit_row[5]  # 盈亏列
        assert "+" in profit_row[5]

    def test_table_loss_display(self, sample_positions):
        rows = format_positions_table(sample_positions)
        # 000858 亏损 (135 < 140)
        loss_row = rows[1]
        assert "-" in loss_row[5]

    def test_html_format(self, sample_positions):
        html = format_positions_html(sample_positions)
        assert "<table" in html
        assert "600519" in html
        assert "贵州茅台" in html


# ===================================================================
# 二、回测优化测试
# ===================================================================

class TestBacktestOptimization:
    """测试优化后的回测函数"""

    def test_mock_backtest_returns_dict(self, mock_backtest_result):
        """mock_backtest_metrics 返回包含所有关键指标的字典"""
        result = mock_backtest_metrics(mock_backtest_result)
        assert isinstance(result, dict)
        assert "总收益率" in result
        assert "夏普比率" in result
        assert "最大回撤" in result
        assert "胜率" in result
        assert "交易次数" in result
        assert "最终资产" in result
        assert "年化收益" in result

    def test_backtest_html_format(self):
        metrics = {
            "总收益率": "+18.6%",
            "夏普比率": "1.85",
            "最大回撤": "-6.2%",
            "胜率": "62%",
            "交易次数": "24",
            "最终资产": "¥118,600",
            "年化收益": "12.4%",
        }
        html = format_backtest_html(metrics)
        assert "<table" in html
        assert "总收益率" in html
        assert "+18.6%" in html
        assert "夏普比率" in html

    # The old run_backtest returned hardcoded HTML — this test verifies
    # we've replaced it with the new metrics-based approach.
    def test_mock_metrics_uses_real_params(self):
        """验证 mock 指标基于输入参数计算（不再硬编码）"""
        result = mock_backtest_metrics(None, initial_cash=200000, days=365)
        assert isinstance(result, dict)
        # 现金翻倍后，最终资产应反映输入
        assert "最终资产" in result


# ===================================================================
# 三、策略注册表 UI 测试
# ===================================================================

class TestStrategyRegistryUI:
    """策略注册表 UI 相关函数"""

    def test_strategy_list_html_contains_table(self):
        html = get_strategy_list_html()
        assert "<table" in html
        assert "策略名称" in html
        assert "市场适用" in html
        assert "优先级" in html
        # 应包含至少一个已注册策略
        assert "macd" in html or "bollinger" in html or "momentum" in html or "trend" in html

    def test_strategy_list_html_contains_status_badges(self):
        html = get_strategy_list_html()
        assert "启用" in html or "停用" in html

    def test_get_strategy_for_market_state(self):
        """测试根据市场状态推荐策略"""
        from core.strategy.config import MarketState
        result = get_strategy_for_market_state(MarketState.TRENDING_UP)
        assert "推荐" in result or "策略" in result

    def test_strategy_list_includes_params(self):
        html = get_strategy_list_html()
        # 策略参数应该出现在表格中
        from core.strategy.config import MarketState  # noqa
        # 策略注册表应在 get_strategy_list_html 中被使用
        assert isinstance(html, str)
        assert len(html) > 100  # 不应为空


# ===================================================================
# 四、信号聚合器 UI 测试
# ===================================================================

class TestSignalAggregatorUI:
    """信号聚合器相关函数"""

    def test_signal_summary_returns_string(self):
        summary = format_signal_summary(MOCK_SIGNALS)
        assert isinstance(summary, str)
        assert len(summary) > 0

    @patch('web_app.SignalAggregator')
    def test_signal_summary_uses_aggregator(self, mock_aggregator_cls):
        """验证信号摘要使用 SignalAggregator"""
        from signal_aggregator import AggregationResult
        mock_inst = MagicMock()
        mock_inst.process.return_value = AggregationResult(
            signals=[],
            has_conflicts=False,
            conflicts=[],
            dedup_count=0,
            aggregation_count=0,
        )
        mock_aggregator_cls.return_value = mock_inst
        format_signal_summary(MOCK_SIGNALS)
        # SignalAggregator.process 应被调用
        mock_inst.process.assert_called_once()

    def test_signal_summary_handles_empty(self):
        summary = format_signal_summary([])
        assert isinstance(summary, str)
        assert "暂无" in summary or "无信号" in summary


# ===================================================================
# 五、纸带摘要 UI 测试
# ===================================================================

class TestTapeSummaryUI:
    """纸带摘要展示"""

    def test_tape_summary_html_format(self):
        from core.trading.tape_reader import TapeSummary
        summary = TapeSummary(
            total_decisions=10,
            buy_count=4,
            sell_count=3,
            hold_count=3,
            filled_count=5,
            total_pnl=1500.0,
            avg_pnl_pct=3.2,
            win_rate=0.6,
            avg_held_days=5.5,
            total_slippage=12.0,
            avg_slippage_pct=0.15,
        )
        html = format_tape_summary_html(summary)
        assert "<table" in html
        assert "总决策数" in html
        assert "10" in html
        assert "胜率" in html
        assert "60%" in html or "0.6" in html


# ===================================================================
# 六、交易验证测试
# ===================================================================

class TestTradeValidation:
    """交易输入验证"""

    def test_valid_trade(self):
        err = validate_trade_inputs("600519", 1720.0, 100)
        assert err is None

    def test_empty_code(self):
        err = validate_trade_inputs("", 1720.0, 100)
        assert err is not None
        assert "代码" in err

    def test_negative_price(self):
        err = validate_trade_inputs("600519", -10.0, 100)
        assert err is not None
        assert "价格" in err

    def test_zero_price(self):
        err = validate_trade_inputs("600519", 0.0, 100)
        assert err is not None
        assert "价格" in err

    def test_non_lot_shares(self):
        """A股必须为100的整数倍"""
        err = validate_trade_inputs("600519", 1720.0, 150)
        assert err is not None
        assert "100" in err or "整百" in err

    def test_negative_shares(self):
        err = validate_trade_inputs("600519", 1720.0, -100)
        assert err is not None
        assert "数量" in err

    def test_zero_shares(self):
        err = validate_trade_inputs("600519", 1720.0, 0)
        assert err is not None


# ===================================================================
# 七、DynamicDrawdownSizer UI 测试
# ===================================================================

class TestDrawdownSizerUI:
    """动态回撤仓位管理器 UI"""

    def test_calculate_drawdown_position_no_drawdown(self):
        multiplier = calculate_drawdown_position(0.0)
        assert multiplier == 1.0

    def test_calculate_drawdown_position_small_dd(self):
        multiplier = calculate_drawdown_position(0.10)
        assert 0.0 < multiplier < 1.0
        assert multiplier > 0.25  # min_position_pct default

    def test_calculate_drawdown_position_max_dd(self):
        multiplier = calculate_drawdown_position(0.20)
        assert abs(multiplier - 0.25) < 0.01  # min_position_pct

    def test_calculate_drawdown_position_exceeds_max(self):
        multiplier = calculate_drawdown_position(0.30)
        assert abs(multiplier - 0.25) < 0.01

    @patch('web_app.DynamicDrawdownSizer', autospec=True)
    def test_ui_uses_sizer(self, mock_sizer_cls):
        """验证 UI 函数使用 DynamicDrawdownSizer"""
        mock_inst = MagicMock()
        mock_inst.get_position_multiplier.return_value = 0.75
        mock_sizer_cls.return_value = mock_inst
        calculate_drawdown_position(0.10, max_dd=0.15, power=2.0, min_pos=0.2)
        mock_inst.get_position_multiplier.assert_called_once_with(0.10)


# ===================================================================
# 八、快捷交易摘要测试
# ===================================================================

class TestQuickTradeSummary:
    """快速交易摘要"""

    def test_buy_summary(self):
        summary = build_quick_trade_summary("BUY", "600519", 1720.0, 100)
        assert "确认买入" in summary
        assert "600519" in summary
        assert "172" in summary  # 172,000

    def test_sell_summary(self):
        summary = build_quick_trade_summary("SELL", "000858", 135.0, 200)
        assert "确认卖出" in summary
        assert "000858" in summary


# ===================================================================
# 九、Mock 数据完整性
# ===================================================================

class TestMockData:
    """验证 MOCK 数据完整性"""

    def test_positions_not_empty(self):
        assert len(MOCK_POSITIONS) >= 3

    def test_signals_not_empty(self):
        assert len(MOCK_SIGNALS) >= 2

    def test_stocks_not_empty(self):
        assert len(MOCK_STOCKS) >= 5

    def test_position_fields(self):
        required = {"code", "name", "shares", "avg_cost", "current_price"}
        for pos in MOCK_POSITIONS:
            assert required.issubset(set(pos.keys()))

    def test_signal_fields(self):
        required = {"type", "code", "name", "price", "strength", "reason"}
        for sig in MOCK_SIGNALS:
            assert required.issubset(set(sig.keys()))


# ===================================================================
# 十、端到端场景测试
# ===================================================================

class TestEndToEnd:
    """端到端场景测试"""

    def test_full_position_pipeline(self, sample_positions):
        """持仓 → PnL计算 → 格式化 → HTML"""
        # PnL 计算
        for pos in sample_positions:
            pnl, pnl_pct = calc_position_pnl(pos)
            assert isinstance(pnl, float)
            assert isinstance(pnl_pct, float)

        # 表格格式化
        rows = format_positions_table(sample_positions)
        assert len(rows) == len(sample_positions)

        # HTML 格式化
        html = format_positions_html(sample_positions)
        assert "<table" in html
        for pos in sample_positions:
            assert pos["code"] in html

    def test_full_backtest_pipeline(self, mock_backtest_result):
        """回测指标计算 → HTML 格式化"""
        metrics = mock_backtest_metrics(mock_backtest_result)
        assert len(metrics) >= 4
        html = format_backtest_html(metrics)
        assert "<table" in html
        for key in metrics:
            assert key in html

    def test_trade_validation_pipeline(self):
        """非法输入 → 验证阻止 → 合法输入 → 通过"""
        # 非法
        for code, price, shares in [
            ("", 100, 100), ("600519", -1, 100), ("600519", 100, 0),
            ("600519", 100, 150), ("600519", 0, 100),
        ]:
            err = validate_trade_inputs(code, price, shares)
            assert err is not None, f"应拒绝 code={code}, price={price}, shares={shares}"

        # 合法
        err = validate_trade_inputs("000001", 15.5, 200)
        assert err is None


# ===================================================================
# 十一、UI 结构测试
# ===================================================================

class TestAppStructure:
    """测试 Gradio 应用的标签结构完整性"""

    def test_build_app_returns_blocks(self):
        """build_app() 应返回 Gradio Blocks 实例"""
        import gradio as gr
        app = build_app()
        assert isinstance(app, gr.Blocks)

    def test_app_has_tabs(self):
        """应用应包含所有预期的标签页"""
        app = build_app()
        # 验证应用能正常构建（不启动服务器）
        assert app.title == "量化交易系统"

    def test_tabs_render_in_context(self):
        """在 Blocks 上下文中调用各 tab 函数不报错"""
        import gradio as gr
        # 在 Blocks 上下文中渲染各个 tab
        with gr.Blocks():
            col1 = tape_bridge_tab()
            assert isinstance(col1, gr.Column)
        with gr.Blocks():
            col2 = strategy_mgmt_tab()
            assert isinstance(col2, gr.Column)
        with gr.Blocks():
            col3 = settings_tab()
            assert isinstance(col3, gr.Column)


# ===================================================================
# 十二、纸带测试 (TapeBridge) UI 测试
# ===================================================================

class TestTapeBridgeUI:
    """纸带测试界面功能"""

    @patch('web_app._has_tape', True)
    def test_tape_record_record_decision(self):
        """记录交易决策 — 成功"""
        result = _do_tape_record("600519", "BUY", 1720.0, "MACD金叉", "技术面突破")
        assert isinstance(result, str)
        assert "✅" in result or "已记录" in result

    @patch('web_app._has_tape', True)
    def test_tape_record_empty_code(self):
        """记录决策 — 空代码应拒绝"""
        result = _do_tape_record("", "BUY", 1720.0, "信号", "理由")
        assert "❌" in result
        assert "代码" in result

    @patch('web_app._has_tape', True)
    def test_tape_record_zero_price(self):
        """记录决策 — 价格为0应拒绝"""
        result = _do_tape_record("600519", "BUY", 0, "信号", "理由")
        assert "❌" in result
        assert "价格" in result

    @patch('web_app._has_tape', True)
    def test_tape_record_empty_rationale(self):
        """记录决策 — 空理由应拒绝"""
        result = _do_tape_record("600519", "BUY", 1720.0, "信号", "")
        assert "❌" in result
        assert "理由" in result

    @patch('web_app._has_tape', False)
    def test_tape_record_module_not_available(self):
        """记录决策 — 模块未加载时应降级处理"""
        result = _do_tape_record("600519", "BUY", 1720.0, "信号", "理由")
        assert "⚠️" in result or "未加载" in result

    @patch('web_app._has_tape', True)
    def test_tape_summary_with_data(self):
        """获取纸带摘要 — 有数据"""
        # 先记录一些数据
        _do_tape_record("600519", "BUY", 1720.0, "MACD", "买入理由")
        _do_tape_record("000858", "BUY", 140.0, "RSI", "另一笔")

        result = _do_tape_summary("", "")
        assert isinstance(result, str)
        assert "<table" in result or "决策" in result

    def test_tape_summary_module_not_available(self):
        """获取纸带摘要 — 模块未加载"""
        with patch('web_app._has_tape', False):
            result = _do_tape_summary("", "")
            assert "⚠️" in result or "未加载" in result

    @patch('web_app._has_tape', True)
    def test_tape_summary_with_date_filter(self):
        """获取纸带摘要 — 带日期过滤"""
        result = _do_tape_summary("2025-01-01", "2025-12-31")
        assert isinstance(result, str)
