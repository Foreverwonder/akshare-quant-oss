"""
信号通知系统深度优化测试 (P10-26)

测试范围:
1. TradingSignalConfidenceCalculator (重命名后的信号属性计算器)
2. MarketDataConfidenceCalculator (重命名后的DataFrame计算器)
3. 向后兼容别名 (SignalConfidenceCalculator)
4. Console 通知渠道
5. 信号历史持久化 (save/load History)
6. 每日信号检索 (get_daily_signals)
7. aggregate_and_notify 便捷管道函数
8. NotificationConfig enable_console 字段
"""

import sys
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock
from io import StringIO

import pytest

QUANT_ROOT = str(Path(__file__).resolve().parent.parent)
if QUANT_ROOT not in sys.path:
    sys.path.insert(0, QUANT_ROOT)

from signal_notification import (
    TradingSignal,
    TradingSignalConfidenceCalculator,
    SignalConfidenceCalculator,  # backward-compat alias
    NotificationConfig,
    NotificationLevel,
    SignalNotifier,
    AlertManager,
    aggregate_and_notify,
)
from signal_aggregator import SignalAggregator, AggregatedSignal as AggSig
from signals.signal_confidence_calculator import (
    MarketDataConfidenceCalculator,
    SignalConfidenceCalculator as MarketCompatAlias,
)


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def make_signal(code='600519', signal_type='BUY', strategy='Test',
                strength=80, confidence=None, reason='test'):
    """快捷创建 TradingSignal"""
    return TradingSignal(
        code=code,
        name='测试股票',
        signal_type=signal_type,
        price=100.0,
        strength=strength,
        reason=reason,
        strategy=strategy,
        confidence=confidence,
    )


# ================================================================== #
# 1. TradingSignalConfidenceCalculator (重命名测试)
# ================================================================== #

class TestTradingSignalConfidenceCalculator:
    """测试基于信号属性的置信度计算器"""

    def test_class_exists_with_new_name(self):
        """TradingSignalConfidenceCalculator 应该存在"""
        calc = TradingSignalConfidenceCalculator()
        assert calc is not None

    def test_backward_compat_alias(self):
        """SignalConfidenceCalculator 应该指向 TradingSignalConfidenceCalculator"""
        assert SignalConfidenceCalculator is TradingSignalConfidenceCalculator

    def test_calculate_buy_signal(self):
        """BUY 信号置信度应在 0-1 之间"""
        calc = TradingSignalConfidenceCalculator()
        signal = make_signal(strength=80)
        confidence = calc.calculate(signal, market_data={})
        assert 0.0 <= confidence <= 1.0

    def test_enhance_signal_sets_confidence(self):
        """enhance_signal 应该设置 confidence 字段"""
        calc = TradingSignalConfidenceCalculator()
        signal = make_signal(strength=90)
        result = calc.enhance_signal(signal)
        assert result.confidence is not None
        assert 0.0 <= result.confidence <= 1.0

    def test_weight_constants(self):
        """权重应总和为 1.0"""
        total = (TradingSignalConfidenceCalculator.WEIGHT_STRENGTH +
                 TradingSignalConfidenceCalculator.WEIGHT_VOLUME +
                 TradingSignalConfidenceCalculator.WEIGHT_INDICATOR +
                 TradingSignalConfidenceCalculator.WEIGHT_MOMENTUM)
        assert abs(total - 1.0) < 1e-9


# ================================================================== #
# 2. MarketDataConfidenceCalculator + 兼容别名
# ================================================================== #

class TestMarketDataConfidenceCalculator:
    """测试基于DataFrame的置信度计算器"""

    def test_class_exists_with_new_name(self):
        """MarketDataConfidenceCalculator 应该存在"""
        calc = MarketDataConfidenceCalculator()
        assert calc is not None

    def test_backward_compat_alias_points_to_market_data(self):
        """signals 模块的 SignalConfidenceCalculator 应该指向 MarketDataConfidenceCalculator"""
        assert MarketCompatAlias is MarketDataConfidenceCalculator

    def test_calculate_with_sample_df(self):
        """基于OHLCV数据计算置信度"""
        import pandas as pd
        import numpy as np
        np.random.seed(42)
        dates = pd.date_range('2024-01-01', periods=30, freq='D')
        prices = 100 + np.cumsum(np.random.randn(30) * 2)
        df = pd.DataFrame({
            'open': prices - 1,
            'high': prices + 2,
            'low': prices - 2,
            'close': prices,
            'volume': np.random.randint(1000000, 5000000, size=30),
        }, index=dates)

        calc = MarketDataConfidenceCalculator()
        confidence = calc.calculate_confidence(df, 'BUY')
        assert 0.0 <= confidence <= 1.0


# ================================================================== #
# 3. Console 通知渠道
# ================================================================== #

class TestConsoleNotification:
    """测试控制台通知功能"""

    def test_config_has_enable_console(self):
        """NotificationConfig 应该有 enable_console 字段"""
        config = NotificationConfig()
        assert hasattr(config, 'enable_console')
        assert config.enable_console is False  # 默认关闭

    def test_config_enable_console(self):
        """可以启用 Console 通知"""
        config = NotificationConfig(enable_console=True)
        assert config.enable_console is True

    def test_console_notify_when_enabled(self):
        """启用 console 时应该发送通知"""
        config = NotificationConfig(
            enable_desktop=False,
            enable_sound=False,
            enable_console=True,
        )
        notifier = SignalNotifier(config)
        signal = make_signal(strength=80)

        result = notifier.notify(signal)
        assert result is True  # console 应该返回 True

    def test_console_notify_when_disabled(self):
        """禁用 console 时不发送"""
        config = NotificationConfig(
            enable_desktop=False,
            enable_sound=False,
            enable_console=False,
            enable_feishu=False,
        )
        notifier = SignalNotifier(config)
        signal = make_signal(strength=80)

        result = notifier.notify(signal)
        assert result is False  # 没有任何渠道启用

    @patch('signal_notification.SignalNotifier._notify_console')
    def test_notify_calls_console_method(self, mock_console,):
        """notify() 应该在 enable_console=True 时调用 _notify_console"""
        mock_console.return_value = True
        config = NotificationConfig(
            enable_desktop=False,
            enable_sound=False,
            enable_console=True,
        )
        notifier = SignalNotifier(config)
        signal = make_signal(strength=80)

        notifier.notify(signal, NotificationLevel.CRITICAL)
        mock_console.assert_called_once()
        # 检查传递的 level 参数
        args = mock_console.call_args
        assert args[0][1] == NotificationLevel.CRITICAL

    def test_console_output_format(self, capsys):
        """Console 通知应该输出可读格式"""
        config = NotificationConfig(
            enable_desktop=False,
            enable_sound=False,
            enable_console=True,
        )
        notifier = SignalNotifier(config)
        signal = TradingSignal(
            code='600519',
            name='贵州茅台',
            signal_type='BUY',
            price=1850.0,
            strength=85.0,
            reason='MACD金叉',
            strategy='MACD',
            confidence=0.75,
            target_price=2000.0,
            stop_loss=1700.0,
        )

        notifier.notify(signal)
        captured = capsys.readouterr()

        # 验证输出包含关键信息
        assert '600519' in captured.out
        assert '贵州茅台' in captured.out
        assert 'BUY' in captured.out
        assert '1850' in captured.out
        assert 'MACD金叉' in captured.out


# ================================================================== #
# 4. Signal History Persistence
# ================================================================== #

class TestSignalHistoryPersistence:
    """测试信号历史持久化"""

    def test_save_history_creates_file(self, tmp_path):
        """save_history_to_file 应该创建 JSON 文件"""
        config = NotificationConfig(enable_desktop=False, enable_sound=False)
        notifier = SignalNotifier(config)

        notifier._signal_history.append(make_signal(code='600519'))
        notifier._signal_history.append(make_signal(code='000858'))

        output_path = str(tmp_path / 'history.json')
        notifier.save_history_to_file(output_path)

        assert os.path.exists(output_path)
        with open(output_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        assert data['total'] == 2

    def test_load_history_restores_signals(self, tmp_path):
        """load_history_from_file 应该恢复信号"""
        config = NotificationConfig(enable_desktop=False, enable_sound=False)
        notifier = SignalNotifier(config)

        notifier._signal_history.append(make_signal(code='600519', strategy='MACD'))
        notifier._signal_history.append(make_signal(code='000858', strategy='KDJ'))

        output_path = str(tmp_path / 'history.json')
        notifier.save_history_to_file(output_path)

        # 新实例从文件加载
        config2 = NotificationConfig(enable_desktop=False, enable_sound=False)
        notifier2 = SignalNotifier(config2)
        count = notifier2.load_history_from_file(output_path)

        assert count == 2
        assert notifier2._signal_history[0].code == '600519'
        assert notifier2._signal_history[0].strategy == 'MACD'
        assert notifier2._signal_history[1].code == '000858'
        assert notifier2._signal_history[1].strategy == 'KDJ'

    def test_load_nonexistent_file_returns_zero(self, tmp_path):
        """加载不存在的文件应该返回 0"""
        config = NotificationConfig(enable_desktop=False, enable_sound=False)
        notifier = SignalNotifier(config)
        count = notifier.load_history_from_file(str(tmp_path / 'nonexistent.json'))
        assert count == 0

    def test_save_load_roundtrip_preserves_fields(self, tmp_path):
        """保存/加载应该保留所有字段"""
        config = NotificationConfig(enable_desktop=False, enable_sound=False)
        notifier = SignalNotifier(config)

        signal = TradingSignal(
            code='601318',
            name='中国平安',
            signal_type='BUY',
            price=50.0,
            strength=88.0,
            reason='政策利好',
            strategy='Policy',
            confidence=0.8,
            target_price=60.0,
            stop_loss=45.0,
            position_size=0.2,
            risk_level='LOW',
            notes='测试备注',
        )
        notifier._signal_history.append(signal)

        output_path = str(tmp_path / 'roundtrip.json')
        notifier.save_history_to_file(output_path)

        notifier2 = SignalNotifier(NotificationConfig(enable_desktop=False, enable_sound=False))
        notifier2.load_history_from_file(output_path)

        loaded = notifier2._signal_history[0]
        assert loaded.code == '601318'
        assert loaded.confidence == 0.8
        assert loaded.target_price == 60.0
        assert loaded.stop_loss == 45.0
        assert loaded.position_size == 0.2
        assert loaded.risk_level == 'LOW'
        assert loaded.notes == '测试备注'

    def test_get_daily_signals(self):
        """get_daily_signals 应该按日期过滤"""
        config = NotificationConfig(enable_desktop=False, enable_sound=False)
        notifier = SignalNotifier(config)

        # 模拟不同日期的信号
        for i, date in enumerate(['2026-04-01', '2026-04-01', '2026-04-02']):
            sig = make_signal(code=f'S{i}', strength=80)
            sig.timestamp = f'{date} 10:00:0{i}'
            notifier._signal_history.append(sig)

        april_01 = notifier.get_daily_signals('2026-04-01')
        assert len(april_01) == 2

        april_02 = notifier.get_daily_signals('2026-04-02')
        assert len(april_02) == 1

        april_03 = notifier.get_daily_signals('2026-04-03')
        assert len(april_03) == 0


# ================================================================== #
# 5. aggregate_and_notify Pipeline
# ================================================================== #

class TestAggregateAndNotify:
    """测试便捷管道函数 aggregate_and_notify"""

    @pytest.fixture
    def mock_components(self):
        """创建 mock 组件"""
        aggregator = SignalAggregator(dedup_window=3600)
        notifier = SignalNotifier(NotificationConfig(
            enable_desktop=False,
            enable_sound=False,
            enable_console=True,  # enable console for testing
        ))
        return aggregator, notifier

    def test_basic_pipeline(self, mock_components):
        """基本管道: 信号 → 聚合 → 通知"""
        aggregator, notifier = mock_components

        signals = [
            make_signal(code='600519', strategy='Trend', strength=80, reason='均线金叉'),
            make_signal(code='600519', strategy='MACD', strength=75, reason='MACD金叉'),
            make_signal(code='000858', strategy='KDJ', strength=70, reason='KDJ金叉'),
        ]

        result = aggregate_and_notify(
            signals=signals,
            aggregator=aggregator,
            notifier=notifier,
        )

        assert 'aggregated' in result
        assert 'notified' in result
        assert 'conflicts' in result
        assert 'statistics' in result

    def test_pipeline_enhances_confidence(self, mock_components):
        """管道应该增强信号（计算置信度）"""
        aggregator, notifier = mock_components

        signal = make_signal(code='600519', confidence=None, strength=85)

        result = aggregate_and_notify(
            signals=[signal],
            aggregator=aggregator,
            notifier=notifier,
        )

        # 原始信号的 confidence 应该被设置
        assert signal.confidence is not None
        assert 0.0 <= signal.confidence <= 1.0

    def test_pipeline_dedup_same_stock_same_strategy(self, mock_components):
        """管道应该去重相同股票的相同策略信号"""
        aggregator, notifier = mock_components

        signals = [
            make_signal(code='600519', strategy='Trend', strength=80),
            make_signal(code='600519', strategy='Trend', strength=75),  # 重复
        ]

        result = aggregate_and_notify(
            signals=signals,
            aggregator=aggregator,
            notifier=notifier,
        )

        # 应该只剩一个
        assert len(result['aggregated']) == 1

    def test_pipeline_detects_conflicts(self, mock_components):
        """管道应该检测冲突信号"""
        aggregator, notifier = mock_components

        signals = [
            make_signal(code='600519', signal_type='BUY', strategy='Trend', strength=80),
            make_signal(code='600519', signal_type='SELL', strategy='Bollinger', strength=70),
        ]

        result = aggregate_and_notify(
            signals=signals,
            aggregator=aggregator,
            notifier=notifier,
        )

        assert result['conflicts'] is True

    @patch('signal_notification.SignalNotifier.save_history_to_file')
    def test_pipeline_save_history(self, mock_save, mock_components):
        """管道在 save_history=True 时应该持久化历史"""
        aggregator, notifier = mock_components

        signals = [make_signal(code='600519', strength=80)]

        aggregate_and_notify(
            signals=signals,
            aggregator=aggregator,
            notifier=notifier,
            save_history=True,
        )

        mock_save.assert_called_once()

    def test_pipeline_min_strength_filter(self, mock_components):
        """管道应该过滤低于 min_strength 的信号"""
        aggregator, notifier = mock_components
        notifier.config.min_strength = 70

        signals = [
            make_signal(code='600519', strength=80),
            make_signal(code='000858', strength=50),  # 低于阈值
        ]

        result = aggregate_and_notify(
            signals=signals,
            aggregator=aggregator,
            notifier=notifier,
        )

        # 两个信号都通过聚合（聚合不过滤强度）
        # 但通知时低强度的应该被过滤
        assert result['notified'] <= 1  # 最多只有1个通过强度过滤


# ================================================================== #
# 6. NotificationConfig Extended Tests
# ================================================================== #

class TestNotificationConfigExtended:
    """NotificationConfig 扩展测试"""

    def test_default_enable_console_is_false(self):
        """默认情况下 console 应该关闭"""
        config = NotificationConfig()
        assert config.enable_console is False

    def test_console_in_to_dict(self):
        """enable_console 应该在 to_dict 中"""
        config = NotificationConfig(enable_console=True)
        d = config.to_dict()
        assert 'enable_console' in d
        assert d['enable_console'] is True

    def test_full_config_roundtrip(self, tmp_path):
        """完整配置的保存/加载"""
        config = NotificationConfig(
            enable_desktop=True,
            enable_sound=False,
            enable_console=True,
            enable_feishu=True,
            feishu_webhook='https://example.com/feishu',
            min_strength=55.0,
            min_confidence=0.6,
        )

        path = str(tmp_path / 'config.json')
        config.to_file(path)
        loaded = NotificationConfig.from_file(path)

        assert loaded.enable_desktop is True
        assert loaded.enable_sound is False
        assert loaded.enable_console is True
        assert loaded.enable_feishu is True
        assert loaded.feishu_webhook == 'https://example.com/feishu'
        assert loaded.min_strength == 55.0
        assert loaded.min_confidence == 0.6


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
