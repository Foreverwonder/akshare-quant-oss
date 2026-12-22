"""
信号通知模块单元测试
测试邮件、钉钉、飞书、webhook推送功能及配置验证
"""

import pytest
import sys
import requests  # 添加这行
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from signal_notification import (
    SignalNotifier,
    NotificationConfig,
    TradingSignal,
    NotificationLevel,
    DingTalkSigner,
    AlertManager
)
from config_validator import ConfigValidator, ValidationResult, ConnectionTester
from retry_decorator import retry_with_exponential_backoff, is_retryable_exception


class TestTradingSignal:
    """测试 TradingSignal 数据类"""

    def test_signal_creation(self):
        """测试信号创建"""
        signal = TradingSignal(
            code='600519',
            name='贵州茅台',
            signal_type='BUY',
            price=1850.0,
            strength=85.0,
            reason='MACD金叉',
            strategy='MACD'
        )

        assert signal.code == '600519'
        assert signal.name == '贵州茅台'
        assert signal.signal_type == 'BUY'
        assert signal.price == 1850.0
        assert signal.strength == 85.0
        assert signal.timestamp is not None

    def test_signal_to_dict(self):
        """测试信号转字典"""
        signal = TradingSignal(
            code='600519',
            name='贵州茅台',
            signal_type='BUY',
            price=1850.0,
            strength=85.0,
            reason='MACD金叉',
            strategy='MACD',
            target_price=2000.0,
            stop_loss=1700.0
        )

        d = signal.to_dict()
        assert d['code'] == '600519'
        assert d['target_price'] == 2000.0
        assert d['stop_loss'] == 1700.0


class TestNotificationConfig:
    """测试通知配置"""

    def test_default_config(self):
        """测试默认配置"""
        config = NotificationConfig()
        assert config.enable_desktop is True
        assert config.enable_sound is True
        assert config.enable_feishu is False
        assert config.enable_dingtalk is False
        assert config.enable_email is False
        assert config.min_strength == 60.0

    def test_config_with_dict(self):
        """测试带字典的配置"""
        config = NotificationConfig(
            enable_feishu=True,
            feishu_webhook='https://open.feishu.cn/mock',
            min_strength=50.0
        )
        assert config.enable_feishu is True
        assert config.feishu_webhook == 'https://open.feishu.cn/mock'
        assert config.min_strength == 50.0


class TestDingTalkSigner:
    """测试钉钉签名"""

    def test_sign_generation(self):
        """测试签名生成"""
        secret = 'SECxxx'
        timestamp, sign = DingTalkSigner.sign(secret)

        assert timestamp is not None
        assert sign is not None
        assert len(timestamp) > 0
        assert len(sign) > 0

    def test_sign_consistency(self):
        """测试签名一致性（同时间戳产生相同签名）"""
        secret = 'SECtest'
        # 同时间戳产生相同签名
        with patch('time.time') as mock_time:
            mock_time.return_value = 1234567890.0
            t1, s1 = DingTalkSigner.sign(secret)
            t2, s2 = DingTalkSigner.sign(secret)
            assert t1 == t2
            assert s1 == s2


class TestConfigValidator:
    """测试配置验证器"""

    def test_validate_webhook_url_valid(self):
        """测试有效 webhook URL"""
        result = ConfigValidator.validate_webhook_url(
            'https://example.com/webhook'
        )
        assert result.is_valid is True
        assert result.error_count == 0

    def test_validate_webhook_url_empty(self):
        """测试空 webhook URL"""
        result = ConfigValidator.validate_webhook_url('')
        assert result.is_valid is False
        assert result.error_count > 0

    def test_validate_webhook_url_http_warning(self):
        """测试 HTTP URL 警告"""
        result = ConfigValidator.validate_webhook_url('http://example.com/webhook')
        assert result.is_valid is True
        assert result.warning_count > 0

    def test_validate_email_config_valid(self):
        """测试有效邮件配置"""
        config = {
            'smtp_server': 'smtp.qq.com',
            'smtp_port': 465,
            'smtp_user': 'test@qq.com',
            'smtp_password': 'password',
            'to_addrs': ['recipient@example.com']
        }
        result = ConfigValidator.validate_email_config(config)
        assert result.is_valid is True

    def test_validate_email_config_missing_fields(self):
        """测试缺失字段的邮件配置"""
        config = {
            'smtp_server': 'smtp.qq.com'
        }
        result = ConfigValidator.validate_email_config(config)
        assert result.is_valid is False
        assert result.error_count > 0

    def test_validate_dingtalk_config_valid(self):
        """测试有效钉钉配置"""
        config = {
            'dingtalk_webhook': 'https://oapi.dingtalk.com/robot/send?access_token=xxx',
            'dingtalk_secret': 'SECxxx'
        }
        result = ConfigValidator.validate_dingtalk_config(config)
        assert result.is_valid is True

    def test_validate_dingtalk_config_empty(self):
        """测试空钉钉配置"""
        config = {
            'dingtalk_webhook': ''
        }
        result = ConfigValidator.validate_dingtalk_config(config)
        assert result.is_valid is False


class TestRetryDecorator:
    """测试重试装饰器"""

    def test_is_retryable_exception_timeout(self):
        """测试超时异常可重试"""
        import requests
        exc = requests.exceptions.Timeout('timeout')
        assert is_retryable_exception(exc) is True

    def test_is_retryable_exception_connection_error(self):
        """测试连接错误可重试"""
        import requests
        exc = requests.exceptions.ConnectionError('connection error')
        assert is_retryable_exception(exc) is True

    def test_is_retryable_exception_404(self):
        """测试 404 不可重试"""
        exc = Exception('404 Not Found')
        assert is_retryable_exception(exc) is False

    def test_retry_success(self):
        """测试重试成功后返回"""
        call_count = 0

        @retry_with_exponential_backoff(max_retries=3, base_delay=0.1)
        def succeed_on_third():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise requests.exceptions.Timeout('timeout')
            return 'success'

        result = succeed_on_third()
        assert result == 'success'
        assert call_count == 3

    def test_retry_exhausted(self):
        """测试重试次数耗尽"""
        call_count = 0

        @retry_with_exponential_backoff(max_retries=2, base_delay=0.1)
        def always_fail():
            nonlocal call_count
            call_count += 1
            raise requests.exceptions.Timeout('timeout')

        with pytest.raises(requests.exceptions.Timeout):
            always_fail()

        assert call_count == 3  # 初始 + 2次重试


class TestSignalNotifier:
    """测试信号通知器"""

    @pytest.fixture
    def config(self):
        """创建测试配置"""
        return NotificationConfig(
            enable_desktop=False,
            enable_sound=False,
            enable_feishu=True,
            feishu_webhook='https://open.feishu.cn/mock',
            enable_dingtalk=True,
            dingtalk_webhook='https://oapi.dingtalk.com/robot/send?access_token=xxx',
            enable_email=True,
            email_config={
                'smtp_server': 'smtp.qq.com',
                'smtp_port': 465,
                'smtp_user': 'test@qq.com',
                'smtp_password': 'test',
                'use_ssl': True,
                'to_addrs': ['test@example.com']
            },
            min_strength=50.0
        )

    @pytest.fixture
    def signal(self):
        """创建测试信号"""
        return TradingSignal(
            code='600519',
            name='贵州茅台',
            signal_type='BUY',
            price=1850.0,
            strength=85.0,
            reason='MACD金叉',
            strategy='MACD'
        )

    def test_notifier_init(self, config):
        """测试通知器初始化"""
        notifier = SignalNotifier(config)
        assert notifier.config == config
        assert notifier._session is not None

    def test_notify_low_strength_filtered(self, config, signal):
        """测试低强度信号被过滤"""
        signal.strength = 30.0  # 低于默认阈值 50
        config.min_strength = 50.0
        notifier = SignalNotifier(config)

        result = notifier.notify(signal)
        assert result is False

    @patch('signal_notification.SignalNotifier._notify_feishu')
    def test_notify_calls_feishu(self, mock_feishu, config, signal):
        """测试调用飞书通知"""
        mock_feishu.return_value = True
        notifier = SignalNotifier(config)

        result = notifier.notify(signal)
        assert result is True
        mock_feishu.assert_called_once()

    @patch('signal_notification.SignalNotifier._notify_dingtalk')
    def test_notify_calls_dingtalk(self, mock_dingtalk, config, signal):
        """测试调用钉钉通知"""
        mock_dingtalk.return_value = True
        notifier = SignalNotifier(config)

        result = notifier.notify(signal)
        assert result is True
        mock_dingtalk.assert_called_once()

    def test_notify_batch(self, config, signal):
        """测试批量通知"""
        config.enable_feishu = True
        config.feishu_webhook = 'https://open.feishu.cn/mock'

        with patch.object(SignalNotifier, '_notify_feishu', return_value=True):
            notifier = SignalNotifier(config)
            signals = [signal, signal]

            result = notifier.notify_batch(signals)
            assert result is True

    def test_dedup_blocked(self, config, signal):
        """测试去重功能"""
        config.enable_dingtalk = True
        config.dingtalk_webhook = 'https://oapi.dingtalk.com/robot/send?access_token=xxx'

        with patch.object(SignalNotifier, '_notify_dingtalk', return_value=True):
            notifier = SignalNotifier(config)

            # 第一次发送
            result1 = notifier.notify(signal)
            assert result1 is True

            # 第二次发送（应该被去重）
            result2 = notifier.notify(signal)
            assert result2 is False

    def test_get_statistics(self, config, signal):
        """测试统计信息"""
        config.enable_feishu = True
        config.feishu_webhook = 'https://open.feishu.cn/mock'

        with patch.object(SignalNotifier, '_notify_feishu', return_value=True):
            notifier = SignalNotifier(config)

            signal1 = TradingSignal(
                code='600519', name='茅台', signal_type='BUY',
                price=1850, strength=85, reason='test', strategy='test'
            )
            signal2 = TradingSignal(
                code='000858', name='五粮液', signal_type='SELL',
                price=200, strength=70, reason='test', strategy='test'
            )

            notifier.notify(signal1)
            notifier.notify(signal2)

            stats = notifier.get_statistics()
            assert stats['total_signals'] == 2
            assert stats['buy_signals'] == 1
            assert stats['sell_signals'] == 1


class TestAlertManager:
    """测试警报管理器"""

    def test_add_price_alert(self):
        """测试添加价格警报"""
        manager = AlertManager()
        manager.add_price_alert('600519', '贵州茅台', high_price=2000, low_price=1500)

        assert '600519' in manager.price_alerts
        assert manager.price_alerts['600519']['high'] == 2000
        assert manager.price_alerts['600519']['low'] == 1500

    def test_add_trailing_stop(self):
        """测试添加移动止损"""
        manager = AlertManager()
        manager.add_trailing_stop('600519', stop_loss_pct=0.07, trailing_pct=0.03)

        assert '600519' in manager.trailing_stops
        assert manager.trailing_stops['600519']['stop_loss_pct'] == 0.07

    def test_trailing_stop_trigger(self):
        """测试移动止损触发"""
        manager = AlertManager()
        manager.add_trailing_stop('600519', trailing_pct=0.05)

        # 价格上涨
        signal = manager.update_trailing_stop('600519', 100.0)
        assert signal is None

        # 价格继续上涨
        signal = manager.update_trailing_stop('600519', 110.0)
        assert signal is None

        # 价格回落 5%，触发止损
        signal = manager.update_trailing_stop('600519', 104.5)
        assert signal is not None
        assert signal.signal_type == 'SELL'

    def test_price_alert_trigger(self):
        """测试价格警报触发"""
        manager = AlertManager()
        manager.add_price_alert('600519', '贵州茅台', high_price=2000)

        signals = manager.check_price_alerts({'600519': 2100})
        assert len(signals) == 1
        assert signals[0].signal_type == 'SELL'


class TestConnectionTester:
    """测试连接测试器"""

    def test_webhook_connection_success(self):
        """测试 webhook 连接成功"""
        # 使用 httpbin.org 进行测试
        success, msg = ConnectionTester.test_webhook_connection(
            'https://httpbin.org/post',
            method='POST'
        )
        # httpbin.org 会返回 200
        assert success is True

    def test_webhook_connection_timeout(self):
        """测试 webhook 连接超时"""
        # 使用一个会超时的地址
        success, msg = ConnectionTester.test_webhook_connection(
            'https://10.255.255.1/',
        )
        # 应该失败
        assert success is False


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
