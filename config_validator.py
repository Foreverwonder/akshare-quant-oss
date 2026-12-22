"""
配置验证器模块
验证邮件、钉钉、飞书等通知配置的完整性和正确性
"""

import re
import ssl
import smtplib
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """验证结果"""
    is_valid: bool
    errors: List[str]
    warnings: List[str]

    @property
    def error_count(self) -> int:
        return len(self.errors)

    @property
    def warning_count(self) -> int:
        return len(self.warnings)

    def __str__(self) -> str:
        parts = []
        if self.errors:
            parts.append(f"Errors ({len(self.errors)}): " + "; ".join(self.errors))
        if self.warnings:
            parts.append(f"Warnings ({len(self.warnings)}): " + "; ".join(self.warnings))
        if not parts:
            return "Validation passed"
        return " | ".join(parts)


class ConfigValidator:
    """配置验证器"""

    @staticmethod
    def validate_webhook_url(url: str, name: str = "webhook") -> ValidationResult:
        """验证 Webhook URL 格式"""
        errors = []
        warnings = []

        if not url:
            errors.append(f"{name} URL 不能为空")
            return ValidationResult(False, errors, warnings)

        try:
            parsed = urlparse(url)
            if not parsed.scheme:
                errors.append(f"{name} URL 缺少协议 (http/https)")
            elif parsed.scheme not in ('http', 'https'):
                errors.append(f"{name} URL 协议必须是 http 或 https，当前: {parsed.scheme}")
            if not parsed.netloc:
                errors.append(f"{name} URL 缺少主机名")
        except Exception as e:
            errors.append(f"{name} URL 格式错误: {e}")

        # 警告：非 HTTPS
        if url and not url.startswith('https://'):
            warnings.append(f"{name} URL 未使用 HTTPS，可能存在安全风险")

        return ValidationResult(len(errors) == 0, errors, warnings)

    @staticmethod
    def validate_email_config(email_config: Dict) -> ValidationResult:
        """验证邮件配置"""
        errors = []
        warnings = []

        if not email_config:
            errors.append("邮件配置为空")
            return ValidationResult(False, errors, warnings)

        # 必填字段
        required_fields = ['smtp_server', 'smtp_port', 'smtp_user', 'smtp_password', 'to_addrs']
        for field in required_fields:
            if field not in email_config or not email_config[field]:
                errors.append(f"缺少必填字段: {field}")

        # SMTP 服务器
        smtp_server = email_config.get('smtp_server', '')
        if smtp_server:
            # 常见 SMTP 服务器域名检查
            valid_smtp_domains = (
                'smtp.gmail.com',
                'smtp-mail.outlook.com',
                'smtp.office365.com',
                'smtp.163.com',
                'smtp.sina.com',
                'smtp.qq.com',
                'smtp.126.com',
            )
            domain = smtp_server.lower()
            if not any(domain.startswith(d) for d in valid_smtp_domains):
                warnings.append(f"SMTP 服务器地址不常见: {smtp_server}")

        # SMTP 端口
        smtp_port = email_config.get('smtp_port')
        if smtp_port:
            try:
                port = int(smtp_port)
                if port <= 0 or port > 65535:
                    errors.append(f"SMTP 端口无效: {port}")
                elif port not in (25, 465, 587, 993, 995):
                    warnings.append(f"SMTP 端口 {port} 不是常用端口 (465, 587, 993, 995)")
            except (ValueError, TypeError):
                errors.append(f"SMTP 端口必须是数字: {smtp_port}")

        # 用户名格式
        smtp_user = email_config.get('smtp_user', '')
        if smtp_user and '@' not in smtp_user:
            warnings.append("SMTP 用户名可能不是邮箱格式")

        # 收件人
        to_addrs = email_config.get('to_addrs', [])
        if isinstance(to_addrs, str):
            to_addrs = [to_addrs]
        if not to_addrs:
            errors.append("收件人列表为空")
        else:
            email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
            for addr in to_addrs:
                if not re.match(email_pattern, str(addr)):
                    errors.append(f"收件人邮箱格式错误: {addr}")

        # SSL/TLS
        use_ssl = email_config.get('use_ssl', True)
        smtp_port = email_config.get('smtp_port', 465)
        if use_ssl and int(smtp_port) not in (465, 993):
            warnings.append("use_ssl=True 但端口不是 465/993，可能不匹配")
        if not use_ssl and int(smtp_port) == 465:
            warnings.append("端口 465 通常需要 SSL，但 use_ssl=False")

        return ValidationResult(len(errors) == 0, errors, warnings)

    @staticmethod
    def validate_feishu_config(config: Dict) -> ValidationResult:
        """验证飞书配置"""
        errors = []
        warnings = []

        webhook = config.get('feishu_webhook', '') if isinstance(config, dict) else config or ''

        if not webhook:
            errors.append("飞书 Webhook URL 不能为空")
            return ValidationResult(False, errors, warnings)

        # 验证 URL
        url_result = ConfigValidator.validate_webhook_url(webhook, "飞书")
        errors.extend(url_result.errors)
        warnings.extend(url_result.warnings)

        # 飞书特定检查
        if 'open.feishu.cn' not in webhook and 'larksuite.com' not in webhook:
            warnings.append("飞书 Webhook URL 可能不是官方地址")

        return ValidationResult(len(errors) == 0, errors, warnings)

    @staticmethod
    def validate_dingtalk_config(config: Dict) -> ValidationResult:
        """验证钉钉配置"""
        errors = []
        warnings = []

        webhook = config.get('dingtalk_webhook', '') if isinstance(config, dict) else config or ''

        if not webhook:
            errors.append("钉钉 Webhook URL 不能为空")
            return ValidationResult(False, errors, warnings)

        # 验证 URL
        url_result = ConfigValidator.validate_webhook_url(webhook, "钉钉")
        errors.extend(url_result.errors)
        warnings.extend(url_result.warnings)

        # 钉钉特定检查
        if 'oapi.dingtalk.com' not in webhook:
            warnings.append("钉钉 Webhook URL 可能不是官方地址")

        # 密钥格式（如果提供）
        secret = config.get('dingtalk_secret', '') if isinstance(config, dict) else ''
        if secret:
            if len(secret) < 32:
                warnings.append("钉钉密钥长度可能不足")

        return ValidationResult(len(errors) == 0, errors, warnings)

    @staticmethod
    def validate_notification_config(config: 'NotificationConfig') -> ValidationResult:
        """验证完整的通知配置"""
        errors = []
        warnings = []

        # 检查是否至少启用了一种通知方式
        enabled = []
        if config.enable_desktop:
            enabled.append("桌面通知")
        if config.enable_feishu:
            enabled.append("飞书")
        if config.enable_dingtalk:
            enabled.append("钉钉")
        if config.enable_email:
            enabled.append("邮件")
        if config.enable_webhook:
            enabled.append("Webhook")

        if not enabled:
            errors.append("未启用任何通知方式")

        # 飞书验证
        if config.enable_feishu:
            feishu_result = ConfigValidator.validate_feishu_config({
                'feishu_webhook': config.feishu_webhook
            })
            errors.extend(feishu_result.errors)
            warnings.extend(feishu_result.warnings)

        # 钉钉验证
        if config.enable_dingtalk:
            dingtalk_result = ConfigValidator.validate_dingtalk_config({
                'dingtalk_webhook': config.dingtalk_webhook,
                'dingtalk_secret': config.dingtalk_secret
            })
            errors.extend(dingtalk_result.errors)
            warnings.extend(dingtalk_result.warnings)

        # 邮件验证
        if config.enable_email:
            if not config.email_config:
                errors.append("启用邮件通知但未提供邮件配置")
            else:
                email_result = ConfigValidator.validate_email_config(config.email_config)
                errors.extend(email_result.errors)
                warnings.extend(email_result.warnings)

        # Webhook 验证
        if config.enable_webhook:
            webhook_result = ConfigValidator.validate_webhook_url(config.webhook_url, "Webhook")
            errors.extend(webhook_result.errors)
            warnings.extend(webhook_result.warnings)

        # 信号强度过滤
        if config.min_strength < 0 or config.min_strength > 100:
            errors.append(f"信号强度阈值无效: {config.min_strength}，应在 0-100 之间")

        # 去重窗口
        if config.dedup_window < 0:
            errors.append(f"去重时间窗口不能为负: {config.dedup_window}")

        return ValidationResult(len(errors) == 0, errors, warnings)


class ConnectionTester:
    """连接测试器"""

    @staticmethod
    def test_email_connection(email_config: Dict) -> Tuple[bool, str]:
        """
        测试邮件连接

        Returns:
            (success, message)
        """
        try:
            smtp_server = email_config.get('smtp_server')
            smtp_port = email_config.get('smtp_port', 465)
            smtp_user = email_config.get('smtp_user')
            smtp_password = email_config.get('smtp_password')
            use_ssl = email_config.get('use_ssl', True)

            if not all([smtp_server, smtp_user, smtp_password]):
                return False, "配置不完整，缺少必填字段"

            if use_ssl:
                context = ssl.create_default_context()
                with smtplib.SMTP_SSL(smtp_server, smtp_port, context=context, timeout=10) as server:
                    server.login(smtp_user, smtp_password)
            else:
                with smtplib.SMTP(smtp_server, smtp_port, timeout=10) as server:
                    server.starttls()
                    server.login(smtp_user, smtp_password)

            return True, "邮件服务器连接成功"

        except smtplib.SMTPAuthenticationError as e:
            return False, f"认证失败: {e}"
        except smtplib.SMTPConnectError as e:
            return False, f"连接失败: {e}"
        except smtplib.SMTPTimeoutException as e:
            return False, f"连接超时: {e}"
        except Exception as e:
            return False, f"连接错误: {type(e).__name__}: {e}"

    @staticmethod
    def test_webhook_connection(url: str, headers: Dict = None, method: str = "GET") -> Tuple[bool, str]:
        """
        测试 Webhook 连接

        Returns:
            (success, message)
        """
        import requests

        try:
            headers = headers or {}
            headers['Content-Type'] = 'application/json'

            if method == "GET":
                response = requests.get(url, headers=headers, timeout=10)
            else:
                # 发送测试 payload
                test_payload = {"event": "test", "timestamp": "test"}
                response = requests.post(url, json=test_payload, headers=headers, timeout=10)

            if response.status_code in (200, 201, 202, 204):
                return True, f"Webhook 连接成功 (HTTP {response.status_code})"
            else:
                return False, f"Webhook 返回错误 (HTTP {response.status_code}): {response.text[:200]}"

        except requests.exceptions.Timeout:
            return False, "Webhook 请求超时"
        except requests.exceptions.ConnectionError as e:
            return False, f"Webhook 连接失败: {e}"
        except Exception as e:
            return False, f"Webhook 测试错误: {type(e).__name__}: {e}"

    @staticmethod
    def test_feishu_connection(webhook_url: str) -> Tuple[bool, str]:
        """测试飞书 Webhook"""
        return ConnectionTester.test_webhook_connection(webhook_url, method="POST")

    @staticmethod
    def test_dingtalk_connection(webhook_url: str, secret: str = None) -> Tuple[bool, str]:
        """测试钉钉 Webhook"""
        # 如果有密钥，需要先签名
        if secret:
            from signal_notification import DingTalkSigner
            timestamp, sign = DingTalkSigner.sign(secret)
            webhook_url = f"{webhook_url}&timestamp={timestamp}&sign={sign}"

        return ConnectionTester.test_webhook_connection(webhook_url, method="POST")


def demo():
    """演示配置验证"""
    print("Config Validator Demo")
    print("=" * 50)

    # 验证邮件配置
    email_config = {
        'smtp_server': 'smtp.qq.com',
        'smtp_port': 465,
        'smtp_user': 'test@qq.com',
        'smtp_password': 'xxxx',
        'use_ssl': True,
        'to_addrs': ['recipient@example.com']
    }

    result = ConfigValidator.validate_email_config(email_config)
    print(f"\n[Email Config] {result}")

    # 验证钉钉配置
    dingtalk_config = {
        'dingtalk_webhook': 'https://oapi.dingtalk.com/robot/send?access_token=xxx',
        'dingtalk_secret': 'SECxxx'
    }

    result = ConfigValidator.validate_dingtalk_config(dingtalk_config)
    print(f"\n[DingTalk Config] {result}")

    # 测试连接（仅演示，不实际发送）
    print("\n[Connection Test]")
    success, msg = ConnectionTester.test_webhook_connection(
        'https://httpbin.org/post'
    )
    print(f"  httpbin.org: {msg}")


if __name__ == '__main__':
    demo()
