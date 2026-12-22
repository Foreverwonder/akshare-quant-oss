"""
交易信号提醒模块 - 增强版
支持多种提醒方式：邮件、钉钉、飞书、Webhook、桌面通知
"""

import sys
import smtplib
import ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
import os
import subprocess
import platform
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import hashlib
import time
import logging

# 配置日志
logger = logging.getLogger(__name__)

# 尝试导入win10toast（Windows桌面通知）
try:
    from win10toast import ToastNotifier
    _win10toast_available = True
except ImportError:
    _win10toast_available = False


class NotificationLevel(Enum):
    """通知级别"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class TradingSignal:
    """交易信号"""
    code: str
    name: str
    signal_type: str  # 'BUY' or 'SELL'
    price: float
    strength: float
    reason: str
    strategy: str
    timestamp: str = None
    # 扩展字段
    target_price: float = None      # 目标价
    stop_loss: float = None        # 止损价
    position_size: float = None     # 建议仓位
    holding_period: int = None      # 持有天数
    risk_level: str = "MEDIUM"      # 风险等级 LOW/MEDIUM/HIGH
    expected_return: float = None    # 预期收益
    notes: str = ""                  # 备注
    # 置信度字段 (新增)
    confidence: float = None        # 0-100, 多因素计算的信号置信度
    volume_ratio: float = None      # 成交量比
    indicator_count: int = None      # 确认指标数量
    momentum_20d: float = None       # 20日动量

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    def to_dict(self) -> Dict:
        return {
            'code': self.code,
            'name': self.name,
            'signal_type': self.signal_type,
            'price': self.price,
            'strength': self.strength,
            'reason': self.reason,
            'strategy': self.strategy,
            'timestamp': self.timestamp,
            'target_price': self.target_price,
            'stop_loss': self.stop_loss,
            'position_size': self.position_size,
            'holding_period': self.holding_period,
            'risk_level': self.risk_level,
            'expected_return': self.expected_return,
            'notes': self.notes,
            'confidence': self.confidence,
            'volume_ratio': self.volume_ratio,
            'indicator_count': self.indicator_count,
            'momentum_20d': self.momentum_20d
        }


class TradingSignalConfidenceCalculator:
    """
    信号置信度计算器（基于 TradingSignal 属性）
    
    注意: 此计算器直接操作 TradingSignal 对象.
    若需基于 OHLCV DataFrame 计算，请使用:
        signals.signal_confidence_calculator.MarketDataConfidenceCalculator
    
    基于多个因素计算信号置信度:
    - signal_strength_norm: 标准化信号强度 (20%)
    - volume_confirmation: 成交量确认 (30%)
    - indicator_alignment: 多指标共振 (35%)
    - price_momentum: 价格动量确认 (15%)
    """
    
    # 权重配置
    WEIGHT_STRENGTH = 0.20
    WEIGHT_VOLUME = 0.30
    WEIGHT_INDICATOR = 0.35
    WEIGHT_MOMENTUM = 0.15


    @classmethod
    def calculate(
        cls,
        signal: TradingSignal,
        market_data: Dict = None
    ) -> float:
        """
        计算信号置信度 (0.0 - 1.0)
        
        Args:
            signal: 交易信号
            market_data: 市场数据字典，包含:
                - volume_ratio: 成交量比 (当前成交量/平均成交量)
                - indicator_count: 确认指标数量
                - momentum_20d: 20日动量百分比
                - avg_volume: 平均成交量
                - current_volume: 当前成交量
        """
        if market_data is None:
            market_data = {}
        
        # 1. 信号强度归一化 (20%)
        strength_score = min(signal.strength / 100.0, 1.0) if signal.strength else 0.5
        
        # 2. 成交量确认 (30%)
        volume_score = cls._calculate_volume_score(signal, market_data)
        
        # 3. 指标共振 (35%)
        indicator_score = cls._calculate_indicator_score(signal, market_data)
        
        # 4. 动量确认 (15%)
        momentum_score = cls._calculate_momentum_score(signal, market_data)
        
        # 加权计算
        confidence = (
            strength_score * cls.WEIGHT_STRENGTH +
            volume_score * cls.WEIGHT_VOLUME +
            indicator_score * cls.WEIGHT_INDICATOR +
            momentum_score * cls.WEIGHT_MOMENTUM
        )
        
        # 限制在 0.0-1.0 范围
        return max(0.0, min(1.0, confidence))
    
    @classmethod
    def _calculate_volume_score(cls, signal: TradingSignal, market_data: Dict) -> float:
        """计算成交量确认得分"""
        volume_ratio = signal.volume_ratio or market_data.get('volume_ratio', 1.0)
        
        if volume_ratio >= 1.5:
            return 1.0  # 放量确认
        elif volume_ratio >= 1.2:
            return 0.8  # 温和放量
        elif volume_ratio >= 1.0:
            return 0.6  # 正常量
        elif volume_ratio >= 0.8:
            return 0.4  # 缩量
        else:
            return 0.2  # 严重缩量（信号可疑）
    
    @classmethod
    def _calculate_indicator_score(cls, signal: TradingSignal, market_data: Dict) -> float:
        """计算指标共振得分"""
        indicator_count = signal.indicator_count or market_data.get('indicator_count', 1)
        total_indicators = market_data.get('total_indicators', 4)
        
        if total_indicators <= 0:
            total_indicators = 4
        
        alignment_ratio = indicator_count / total_indicators
        
        if alignment_ratio >= 0.75:
            return 1.0  # 多指标共振
        elif alignment_ratio >= 0.5:
            return 0.75  # 部分共振
        elif alignment_ratio >= 0.25:
            return 0.5  # 少量确认
        else:
            return 0.25  # 缺乏确认
    
    @classmethod
    def _calculate_momentum_score(cls, signal: TradingSignal, market_data: Dict) -> float:
        """计算动量确认得分"""
        momentum = signal.momentum_20d or market_data.get('momentum_20d', 0.0)
        
        # 买入信号需要正向动量，卖出信号需要负向动量
        if signal.signal_type == "BUY":
            if momentum >= 5.0:
                return 1.0
            elif momentum >= 2.0:
                return 0.8
            elif momentum >= 0.0:
                return 0.6
            elif momentum >= -3.0:
                return 0.4
            else:
                return 0.2
        else:  # SELL
            if momentum <= -5.0:
                return 1.0
            elif momentum <= -2.0:
                return 0.8
            elif momentum <= 0.0:
                return 0.6
            elif momentum <= 3.0:
                return 0.4
            else:
                return 0.2
    
    @classmethod
    def enhance_signal(
        cls,
        signal: TradingSignal,
        market_data: Dict = None
    ) -> TradingSignal:
        """增强信号，计算并设置置信度"""
        signal.confidence = cls.calculate(signal, market_data)
        return signal


# 向后兼容别名（已有代码可能直接引用此名称）
SignalConfidenceCalculator = TradingSignalConfidenceCalculator


@dataclass
class NotificationConfig:
    """通知配置"""
    # 桌面通知
    enable_desktop: bool = True
    # 声音
    enable_sound: bool = True
    # 控制台输出 (开发/调试)
    enable_console: bool = False
    sound_file: str = ""  # 自定义声音文件
    # 飞书
    enable_feishu: bool = False
    feishu_webhook: str = ""
    # 钉钉
    enable_dingtalk: bool = False
    dingtalk_webhook: str = ""
    dingtalk_secret: str = ""  # 钉钉加签密钥
    # Email
    enable_email: bool = False
    email_config: Dict = None
    # Webhook
    enable_webhook: bool = False
    webhook_url: str = ""
    webhook_headers: Dict = None
    # 过滤配置
    min_strength: float = 60.0  # 最小信号强度
    min_confidence: float = 0.5  # 最小置信度阈值 (0.0-1.0)
    enable_dedup: bool = True   # 去重
    dedup_window: int = 300     # 去重时间窗口(秒)

    @classmethod
    def from_file(cls, path: str) -> 'NotificationConfig':
        """从文件加载配置"""
        if not os.path.exists(path):
            return cls()

        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return cls(**data)
        except Exception:
            return cls()

    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'enable_desktop': self.enable_desktop,
            'enable_sound': self.enable_sound,
            'enable_console': self.enable_console,
            'sound_file': self.sound_file,
            'enable_feishu': self.enable_feishu,
            'feishu_webhook': self.feishu_webhook,
            'enable_dingtalk': self.enable_dingtalk,
            'dingtalk_webhook': self.dingtalk_webhook,
            'dingtalk_secret': self.dingtalk_secret,
            'enable_email': self.enable_email,
            'email_config': self.email_config,
            'enable_webhook': self.enable_webhook,
            'webhook_url': self.webhook_url,
            'webhook_headers': self.webhook_headers,
            'min_strength': self.min_strength,
            'min_confidence': self.min_confidence,
            'enable_dedup': self.enable_dedup,
            'dedup_window': self.dedup_window,
        }

    def to_file(self, path: str):
        """保存配置到文件"""
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w', encoding='utf-8') as f:
                json.dump({
                    'enable_desktop': self.enable_desktop,
                    'enable_sound': self.enable_sound,
                    'sound_file': self.sound_file,
                    'enable_feishu': self.enable_feishu,
                    'feishu_webhook': self.feishu_webhook,
                    'enable_dingtalk': self.enable_dingtalk,
                    'dingtalk_webhook': self.dingtalk_webhook,
                    'dingtalk_secret': self.dingtalk_secret,
                    'enable_email': self.enable_email,
                    'email_config': self.email_config or {},
                    'enable_webhook': self.enable_webhook,
                    'webhook_url': self.webhook_url,
                    'webhook_headers': self.webhook_headers or {},
                    'enable_console': self.enable_console,
                    'min_strength': self.min_strength,
                    'min_confidence': self.min_confidence,
                    'enable_dedup': self.enable_dedup,
                    'dedup_window': self.dedup_window
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            import logging
            logging.warning(f"Failed to save notification config: {e}")


class DingTalkSigner:
    """钉钉加签工具"""

    @staticmethod
    def sign(secret: str) -> str:
        """生成钉钉签名"""
        import hmac
        import base64
        import urllib.parse

        timestamp = str(round(time.time() * 1000))
        secret_enc = secret.encode('utf-8')
        string_to_sign = f'{timestamp}\n{secret}'
        string_to_sign_enc = string_to_sign.encode('utf-8')
        hmac_code = hmac.new(secret_enc, string_to_sign_enc, digestmod=hashlib.sha256).digest()
        sign = urllib.parse.quote_plus(base64.b64encode(hmac_code))
        return timestamp, sign


class SignalNotifier:
    """
    交易信号提醒器

    支持的提醒方式:
    1. 桌面通知 (Windows toast)
    2. 飞书 Webhook
    3. 钉钉 Webhook (支持加签)
    4. Email (支持SMTP配置)
    5. 自定义 Webhook
    """

    def __init__(self, config: NotificationConfig = None):
        self.config = config or NotificationConfig()
        self._toaster = None
        self._signal_history: List[TradingSignal] = []
        self._recent_signals: Dict[str, float] = {}  # 用于去重 {signal_key: timestamp}

        # 创建带重试机制的 requests session
        self._session = self._create_session()

        if _win10toast_available and self.config.enable_desktop:
            try:
                self._toaster = ToastNotifier()
            except Exception:
                self._toaster = None

    def _create_session(self) -> requests.Session:
        """创建带重试机制的 session"""
        session = requests.Session()

        # 配置重试策略
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["HEAD", "GET", "POST"]
        )

        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)

        return session

    def _get_signal_key(self, signal: TradingSignal) -> str:
        """生成信号唯一键"""
        return f"{signal.code}_{signal.signal_type}_{signal.strategy}"

    def _is_duplicate(self, signal: TradingSignal) -> bool:
        """检查是否重复"""
        if not self.config.enable_dedup:
            return False

        key = self._get_signal_key(signal)
        now = time.time()

        # 清理过期记录
        expired = [k for k, t in self._recent_signals.items() if now - t > self.config.dedup_window]
        for k in expired:
            del self._recent_signals[k]

        # 检查是否重复
        if key in self._recent_signals:
            return True

        # 记录
        self._recent_signals[key] = now
        return False

    def notify(
        self,
        signal: TradingSignal,
        level: NotificationLevel = NotificationLevel.INFO
    ) -> bool:
        """
        发送通知
        """
        # 强度过滤
        if signal.strength < self.config.min_strength:
            return False

        # 置信度过滤 (新增)
        if signal.confidence is not None and signal.confidence < self.config.min_confidence:
            return False

        # 去重检查
        if self._is_duplicate(signal):
            return False

        results = []

        # 桌面通知
        if self.config.enable_desktop:
            results.append(self._notify_desktop(signal, level))

        # 控制台输出
        if self.config.enable_console:
            results.append(self._notify_console(signal, level))

        # 声音
        if self.config.enable_sound:
            self._play_sound()

        # 飞书
        if self.config.enable_feishu and self.config.feishu_webhook:
            results.append(self._notify_feishu(signal))

        # 钉钉
        if self.config.enable_dingtalk and self.config.dingtalk_webhook:
            results.append(self._notify_dingtalk(signal))

        # Email
        if self.config.enable_email and self.config.email_config:
            results.append(self._notify_email(signal, level))

        # Webhook
        if self.config.enable_webhook and self.config.webhook_url:
            results.append(self._notify_webhook(signal))

        # 记录历史
        self._signal_history.append(signal)

        return any(results) if results else False

    def notify_batch(
        self,
        signals: List[TradingSignal],
        level: NotificationLevel = NotificationLevel.INFO
    ) -> bool:
        """批量发送通知"""
        results = []
        for signal in signals:
            results.append(self.notify(signal, level))
        return any(results) if results else False

    def _play_sound(self):
        """播放提示音"""
        try:
            if self.config.sound_file and os.path.exists(self.config.sound_file):
                if platform.system() == 'Windows':
                    import winsound
                    winsound.PlaySound(self.config.sound_file, winsound.SND_ASYNC)
            else:
                # 系统默认提示音
                if platform.system() == 'Windows':
                    import winsound
                    winsound.MessageBeep(winsound.MB_ICONASTERISK)
        except Exception:
            pass

    def _notify_desktop(
        self,
        signal: TradingSignal,
        level: NotificationLevel
    ) -> bool:
        """发送桌面通知"""
        if not self._toaster:
            return False

        try:
            emoji = "📈" if signal.signal_type == "BUY" else "📉"
            title = f"{emoji} {signal.signal_type} 信号 - {signal.name}"
            
            # 构建消息，包含置信度
            message_lines = [
                f"代码: {signal.code}",
                f"价格: ¥{signal.price:.2f}",
                f"强度: {signal.strength:.0f}%",
            ]
            
            # 添加置信度信息
            if signal.confidence is not None:
                conf_emoji = "🟢" if signal.confidence >= 0.7 else "🟡" if signal.confidence >= 0.5 else "🔴"
                message_lines.append(f"置信度: {conf_emoji} {signal.confidence:.0%}")
            
            message_lines.extend([
                f"策略: {signal.strategy}",
                f"原因: {signal.reason}"
            ])
            
            message = "\n".join(message_lines)

            self._toaster.show_toast(
                title=title,
                msg=message,
                duration=5,
                threaded=True
            )
            return True
        except Exception as e:
            logger.warning(f"桌面通知失败: {e}")
            return False

    def _notify_console(
        self,
        signal: TradingSignal,
        level: NotificationLevel = NotificationLevel.INFO
    ) -> bool:
        """发送控制台通知（结构化输出，适合开发和服务器环境）"""
        try:
            emoji = "🟢" if signal.signal_type == "BUY" else "🔴"
            level_icons = {
                NotificationLevel.INFO: "[INFO]",
                NotificationLevel.WARNING: "[WARN]",
                NotificationLevel.ERROR: "[ERROR]",
                NotificationLevel.CRITICAL: "[CRIT]"
            }
            level_icon = level_icons.get(level, "[INFO]")

            lines = [
                f"{level_icon} {emoji} [{signal.signal_type}] {signal.name}({signal.code})",
                f"   价格: ¥{signal.price:.2f}  |  强度: {signal.strength:.0f}%",
                f"   策略: {signal.strategy}  |  原因: {signal.reason}",
            ]
            if signal.confidence is not None:
                conf_emoji = "HIGH" if signal.confidence >= 0.7 else "MED" if signal.confidence >= 0.5 else "LOW"
                lines.append(f"   置信度: {conf_emoji} {signal.confidence:.0%}")
            if signal.target_price or signal.stop_loss:
                extras = []
                if signal.target_price:
                    extras.append(f"目标 ¥{signal.target_price:.2f}")
                if signal.stop_loss:
                    extras.append(f"止损 ¥{signal.stop_loss:.2f}")
                lines.append(f"   {'  |  '.join(extras)}")

            for line in lines:
                logger.info(f"CONSOLE_SIGNAL: {line}")

            # Also print to stdout for direct console visibility
            print(f"\n{'='*60}")
            for line in lines:
                print(f"  {line}")
            print(f"{'='*60}")

            return True
        except Exception as e:
            logger.warning(f"控制台通知失败: {e}")
            return False

    def _notify_feishu(self, signal: TradingSignal) -> bool:
        """发送飞书通知"""
        try:
            url = self.config.feishu_webhook
            if not url:
                return False

            # 颜色映射
            color_map = {
                NotificationLevel.INFO: "green",
                NotificationLevel.WARNING: "yellow",
                NotificationLevel.ERROR: "red",
                NotificationLevel.CRITICAL: "red"
            }
            color = color_map.get(signal.signal_type, "grey")

            # 图标
            emoji = "🟢" if signal.signal_type == "BUY" else "🔴"

            elements = [
                {
                    "tag": "div",
                    "text": {
                        "tag": "lark_md",
                        "content": f"**代码**: {signal.code}\n"
                                  f"**名称**: {signal.name}\n"
                                  f"**价格**: ¥{signal.price:.2f}\n"
                                  f"**信号强度**: {signal.strength:.0f}%"
                    }
                }
            ]
            
            # 添加置信度信息 (新增)
            if signal.confidence is not None:
                conf_emoji = "🟢" if signal.confidence >= 0.7 else "🟡" if signal.confidence >= 0.5 else "🔴"
                elements.append({
                    "tag": "div",
                    "text": {
                        "tag": "lark_md",
                        "content": f"**置信度**: {conf_emoji} {signal.confidence:.0%}"
                    }
                })
            
            elements.extend([
                {
                    "tag": "hr"
                },
                {
                    "tag": "div",
                    "text": {
                        "tag": "lark_md",
                        "content": f"**策略**: {signal.strategy}\n"
                                  f"**原因**: {signal.reason}"
                    }
                }
            ])

            # 添加扩展信息
            if signal.target_price:
                elements.append({
                    "tag": "div",
                    "text": {
                        "tag": "lark_md",
                        "content": f"**目标价**: ¥{signal.target_price:.2f}"
                    }
                })

            if signal.stop_loss:
                elements.append({
                    "tag": "div",
                    "text": {
                        "tag": "lark_md",
                        "content": f"**止损价**: ¥{signal.stop_loss:.2f}"
                    }
                })

            elements.append({
                "tag": "note",
                "elements": [
                    {"tag": "plain_text", "content": f"生成时间: {signal.timestamp}"}
                ]
            })

            payload = {
                "msg_type": "interactive",
                "card": {
                    "header": {
                        "title": {
                            "tag": "plain_text",
                            "content": f"{emoji} {signal.signal_type} - {signal.name}"
                        },
                        "template": color
                    },
                    "elements": elements
                }
            }

            response = self._session.post(url, json=payload, timeout=10)
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"飞书通知失败: {e}")
            return False

    def _notify_dingtalk(self, signal: TradingSignal) -> bool:
        """发送钉钉通知（支持加签）"""
        try:
            webhook = self.config.dingtalk_webhook
            secret = self.config.dingtalk_secret
            if not webhook:
                return False

            url = webhook
            # 如果有加签密钥
            if secret:
                timestamp, sign = DingTalkSigner.sign(secret)
                url = f"{webhook}&timestamp={timestamp}&sign={sign}"

            # 图标
            emoji = "📈" if signal.signal_type == "BUY" else "📉"

            # 构建markdown内容
            content = f"## {emoji} {signal.signal_type} 信号\n\n"
            content += f"**{signal.name}** ({signal.code})\n\n"
            content += f"- 价格: ¥{signal.price:.2f}\n"
            content += f"- 强度: {signal.strength:.0f}%\n"
            content += f"- 策略: {signal.strategy}\n"
            content += f"- 原因: {signal.reason}\n"

            if signal.target_price:
                content += f"- 目标价: ¥{signal.target_price:.2f}\n"
            if signal.stop_loss:
                content += f"- 止损价: ¥{signal.stop_loss:.2f}\n"
            if signal.position_size:
                content += f"- 建议仓位: {signal.position_size:.1%}\n"
            if signal.risk_level:
                content += f"- 风险等级: {signal.risk_level}\n"

            content += f"\n---\n"
            content += f"生成时间: {signal.timestamp}"

            payload = {
                "msgtype": "markdown",
                "markdown": {
                    "title": f"{signal.signal_type} - {signal.name}",
                    "text": content
                }
            }

            response = self._session.post(url, json=payload, timeout=10)
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"钉钉通知失败: {e}")
            return False

    def _notify_email(self, signal: TradingSignal, level: NotificationLevel) -> bool:
        """发送Email通知"""
        try:
            email_config = self.config.email_config
            if not email_config:
                return False

            smtp_server = email_config.get('smtp_server', 'smtp.gmail.com')
            smtp_port = email_config.get('smtp_port', 465)
            smtp_user = email_config.get('smtp_user', '')
            smtp_password = email_config.get('smtp_password', '')
            use_ssl = email_config.get('use_ssl', True)
            from_addr = email_config.get('from_addr', smtp_user)
            to_addrs = email_config.get('to_addrs', [])

            if not to_addrs:
                return False

            msg = MIMEMultipart('alternative')
            msg['Subject'] = f"[{signal.signal_type}] {signal.name} ({signal.code}) - ¥{signal.price:.2f}"
            msg['From'] = from_addr
            msg['To'] = ', '.join(to_addrs)

            # 颜色映射
            color_map = {
                'BUY': '#28a745',
                'SELL': '#dc3545',
                'WARNING': '#ffc107',
                'INFO': '#17a2b8'
            }
            color = color_map.get(signal.signal_type, '#6c757d')
            emoji = "📈" if signal.signal_type == "BUY" else "📉"

            html_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <style>
                    body {{ font-family: Arial, sans-serif; line-height: 1.6; background: #f5f5f5; }}
                    .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                    .signal-card {{ background: white; border-radius: 12px; overflow: hidden; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
                    .signal-header {{ background: {color}; color: white; padding: 20px; text-align: center; }}
                    .signal-header h1 {{ margin: 0; font-size: 1.5em; }}
                    .signal-body {{ padding: 25px; }}
                    .field {{ margin: 15px 0; border-bottom: 1px solid #eee; padding-bottom: 10px; }}
                    .label {{ color: #666; font-size: 0.85em; text-transform: uppercase; }}
                    .value {{ font-weight: bold; font-size: 1.2em; color: #333; }}
                    .reason-box {{ background: #f8f9fa; padding: 15px; border-radius: 8px; margin-top: 15px; }}
                    .extra-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 15px; }}
                    .extra-item {{ background: #f8f9fa; padding: 10px; border-radius: 6px; }}
                    .footer {{ text-align: center; color: #999; font-size: 0.8em; padding: 15px; border-top: 1px solid #eee; }}
                    .risk-badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 0.8em; }}
                    .risk-low {{ background: #d4edda; color: #155724; }}
                    .risk-medium {{ background: #fff3cd; color: #856404; }}
                    .risk-high {{ background: #f8d7da; color: #721c24; }}
                </style>
            </head>
            <body>
                <div class="container">
                    <div class="signal-card">
                        <div class="signal-header">
                            <h1>{emoji} {signal.signal_type} 信号</h1>
                        </div>
                        <div class="signal-body">
                            <div class="field">
                                <div class="label">股票</div>
                                <div class="value">{signal.name} ({signal.code})</div>
                            </div>
                            <div class="field">
                                <div class="label">当前价格</div>
                                <div class="value">¥{signal.price:.2f}</div>
                            </div>
                            <div class="field">
                                <div class="label">信号强度</div>
                                <div class="value">{signal.strength:.0f}%</div>
                            </div>
                            <div class="reason-box">
                                <div class="label">信号原因</div>
                                <div>{signal.reason}</div>
                            </div>
                            <div class="extra-grid">
                                <div class="extra-item">
                                    <div class="label">策略</div>
                                    <div class="value" style="font-size:1em;">{signal.strategy}</div>
                                </div>
                                <div class="extra-item">
                                    <div class="label">风险等级</div>
                                    <div class="value" style="font-size:1em;">
                                        <span class="risk-badge risk-{signal.risk_level.lower()}">{signal.risk_level}</span>
                                    </div>
                                </div>
                                {f'<div class="extra-item"><div class="label">目标价</div><div class="value" style="font-size:1em;">¥{signal.target_price:.2f}</div></div>' if signal.target_price else ''}
                                {f'<div class="extra-item"><div class="label">止损价</div><div class="value" style="font-size:1em;">¥{signal.stop_loss:.2f}</div></div>' if signal.stop_loss else ''}
                                {f'<div class="extra-item"><div class="label">建议仓位</div><div class="value" style="font-size:1em;">{signal.position_size:.1%}</div></div>' if signal.position_size else ''}
                                {f'<div class="extra-item"><div class="label">持有天数</div><div class="value" style="font-size:1em;">{signal.holding_period}天</div></div>' if signal.holding_period else ''}
                            </div>
                        </div>
                        <div class="footer">
                            生成时间: {signal.timestamp}<br>
                            量化交易系统自动推送
                        </div>
                    </div>
                </div>
            </body>
            </html>
            """

            msg.attach(MIMEText(html_content, 'html'))

            # 纯文本版本
            text_content = f"""
{signal.signal_type} 信号

股票: {signal.name} ({signal.code})
价格: ¥{signal.price:.2f}
信号强度: {signal.strength:.0f}%
策略: {signal.strategy}
原因: {signal.reason}
{f'目标价: ¥{signal.target_price:.2f}' if signal.target_price else ''}
{f'止损价: ¥{signal.stop_loss:.2f}' if signal.stop_loss else ''}
{f'建议仓位: {signal.position_size:.1%}' if signal.position_size else ''}
{f'风险等级: {signal.risk_level}' if signal.risk_level else ''}

生成时间: {signal.timestamp}
量化交易系统自动推送
            """
            msg.attach(MIMEText(text_content, 'plain'))

            # 发送邮件
            if use_ssl:
                context = ssl.create_default_context()
                with smtplib.SMTP_SSL(smtp_server, smtp_port, context=context) as server:
                    server.login(smtp_user, smtp_password)
                    server.sendmail(from_addr, to_addrs, msg.as_string())
            else:
                with smtplib.SMTP(smtp_server, smtp_port) as server:
                    server.starttls()
                    server.login(smtp_user, smtp_password)
                    server.sendmail(from_addr, to_addrs, msg.as_string())

            return True
        except Exception as e:
            logger.warning(f"邮件通知失败: {e}")
            return False

    def _notify_webhook(self, signal: TradingSignal) -> bool:
        """发送自定义Webhook通知"""
        try:
            url = self.config.webhook_url
            if not url:
                return False

            headers = self.config.webhook_headers or {}
            headers['Content-Type'] = 'application/json'

            payload = {
                "event": "trading_signal",
                "data": signal.to_dict(),
                "timestamp": datetime.now().isoformat()
            }

            response = self._session.post(url, json=payload, headers=headers, timeout=10)
            return response.status_code in [200, 201, 202, 204]
        except Exception as e:
            logger.warning(f"Webhook通知失败: {e}")
            return False

    # ==================== 连接测试方法 ====================

    def test_feishu_connection(self) -> tuple:
        """
        测试飞书连接

        Returns:
            (success: bool, message: str)
        """
        from config_validator import ConnectionTester
        return ConnectionTester.test_feishu_connection(self.config.feishu_webhook)

    def test_dingtalk_connection(self) -> tuple:
        """
        测试钉钉连接

        Returns:
            (success: bool, message: str)
        """
        from config_validator import ConnectionTester
        return ConnectionTester.test_dingtalk_connection(
            self.config.dingtalk_webhook,
            self.config.dingtalk_secret
        )

    def test_email_connection(self) -> tuple:
        """
        测试邮件连接

        Returns:
            (success: bool, message: str)
        """
        from config_validator import ConnectionTester
        return ConnectionTester.test_email_connection(self.config.email_config or {})

    def test_webhook_connection(self) -> tuple:
        """
        测试自定义 Webhook 连接

        Returns:
            (success: bool, message: str)
        """
        from config_validator import ConnectionTester
        return ConnectionTester.test_webhook_connection(
            self.config.webhook_url,
            self.config.webhook_headers
        )

    def test_all_connections(self) -> Dict:
        """
        测试所有已启用通知渠道的连接

        Returns:
            Dict: {channel: (success, message)}
        """
        results = {}

        if self.config.enable_feishu and self.config.feishu_webhook:
            results['feishu'] = self.test_feishu_connection()

        if self.config.enable_dingtalk and self.config.dingtalk_webhook:
            results['dingtalk'] = self.test_dingtalk_connection()

        if self.config.enable_email and self.config.email_config:
            results['email'] = self.test_email_connection()

        if self.config.enable_webhook and self.config.webhook_url:
            results['webhook'] = self.test_webhook_connection()

        return results

    def get_signal_history(
        self,
        signal_type: str = None,
        limit: int = 100
    ) -> List[TradingSignal]:
        """获取信号历史"""
        history = self._signal_history

        if signal_type:
            history = [s for s in history if s.signal_type == signal_type]

        return history[-limit:]

    def clear_history(self):
        """清空历史"""
        self._signal_history = []

    # --------------------------------------------------------
    # 持久化信号历史
    # --------------------------------------------------------

    def save_history_to_file(self, path: str = None) -> str:
        """
        将内存中的信号历史持久化到 JSON 文件

        Args:
            path: 文件路径 (默认: logs/signal_history.json)

        Returns:
            保存的文件路径
        """
        if path is None:
            path = os.path.join(os.path.dirname(__file__), 'logs', 'signal_history.json')

        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        except (OSError, ValueError):
            pass  # 目录已存在或路径无效

        data = {
            'signals': [s.to_dict() for s in self._signal_history],
            'saved_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total': len(self._signal_history),
        }

        tmp_path = path + '.tmp'
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)

        logger.info(f"[SIGNAL_HISTORY] Saved {len(self._signal_history)} signals to {path}")
        return path

    def load_history_from_file(self, path: str = None) -> int:
        """
        从 JSON 文件加载信号历史到内存

        Args:
            path: 文件路径 (默认: logs/signal_history.json)

        Returns:
            加载的信号数量
        """
        if path is None:
            path = os.path.join(os.path.dirname(__file__), 'logs', 'signal_history.json')

        if not os.path.exists(path):
            return 0

        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            count = 0
            for item in data.get('signals', []):
                try:
                    signal = TradingSignal(
                        code=item.get('code', ''),
                        name=item.get('name', ''),
                        signal_type=item.get('signal_type', ''),
                        price=item.get('price', 0.0),
                        strength=item.get('strength', 0.0),
                        reason=item.get('reason', ''),
                        strategy=item.get('strategy', ''),
                        timestamp=item.get('timestamp'),
                        target_price=item.get('target_price'),
                        stop_loss=item.get('stop_loss'),
                        position_size=item.get('position_size'),
                        holding_period=item.get('holding_period'),
                        risk_level=item.get('risk_level', 'MEDIUM'),
                        expected_return=item.get('expected_return'),
                        notes=item.get('notes', ''),
                        confidence=item.get('confidence'),
                        volume_ratio=item.get('volume_ratio'),
                        indicator_count=item.get('indicator_count'),
                        momentum_20d=item.get('momentum_20d'),
                    )
                    self._signal_history.append(signal)
                    count += 1
                except (TypeError, KeyError):
                    continue

            logger.info(f"[SIGNAL_HISTORY] Loaded {count} signals from {path}")
            return count
        except Exception as e:
            logger.warning(f"[SIGNAL_HISTORY] Failed to load history from {path}: {e}")
            return 0

    def get_daily_signals(self, date_str: str) -> List[TradingSignal]:
        """
        获取指定日期的所有信号

        Args:
            date_str: 日期字符串 (YYYY-MM-DD 或 YYYY-MM-DD 前缀)

        Returns:
            该日期的信号列表
        """
        return [
            s for s in self._signal_history
            if s.timestamp and s.timestamp.startswith(date_str)
        ]

    def get_statistics(self) -> Dict:
        """获取统计信息"""
        total = len(self._signal_history)
        buy_count = sum(1 for s in self._signal_history if s.signal_type == "BUY")
        sell_count = sum(1 for s in self._signal_history if s.signal_type == "SELL")
        avg_strength = sum(s.strength for s in self._signal_history) / total if total > 0 else 0

        return {
            'total_signals': total,
            'buy_signals': buy_count,
            'sell_signals': sell_count,
            'avg_strength': round(avg_strength, 1)
        }


class AlertManager:
    """
    警报管理器

    功能:
    - 价格警报 (突破指定价格)
    - 持仓警报 (涨跌达到阈值)
    - 风险警报 (回撤、波动率超限)
    - 移动止损追踪
    """

    def __init__(self, notifier: SignalNotifier = None):
        self.notifier = notifier or SignalNotifier()
        self.price_alerts: Dict[str, Dict] = {}
        self.position_alerts: Dict[str, Dict] = {}
        self.risk_alerts: Dict[str, float] = {}
        # 移动止损追踪
        self.trailing_stops: Dict[str, Dict] = {}  # code -> {high_price, stop_loss_pct, trailing_pct}

    def add_price_alert(
        self,
        code: str,
        name: str,
        high_price: float = None,
        low_price: float = None
    ):
        """添加价格警报"""
        self.price_alerts[code] = {
            'name': name,
            'high': high_price,
            'low': low_price
        }

    def add_position_alert(
        self,
        code: str,
        name: str,
        gain_pct: float = 10.0,
        loss_pct: float = -5.0
    ):
        """添加持仓警报"""
        self.position_alerts[code] = {
            'name': name,
            'gain_pct': gain_pct,
            'loss_pct': loss_pct,
            'entry_price': None
        }

    def add_risk_alert(
        self,
        name: str,
        threshold: float
    ):
        """添加风险警报"""
        self.risk_alerts[name] = threshold

    def add_trailing_stop(
        self,
        code: str,
        stop_loss_pct: float = 0.07,
        trailing_pct: float = 0.03
    ):
        """添加移动止损追踪"""
        self.trailing_stops[code] = {
            'high_price': None,
            'stop_loss_pct': stop_loss_pct,
            'trailing_pct': trailing_pct,
            'triggered': False
        }

    def update_trailing_stop(
        self,
        code: str,
        current_price: float
    ) -> Optional[TradingSignal]:
        """更新移动止损，返回是否触发"""
        if code not in self.trailing_stops:
            return None

        ts = self.trailing_stops[code]
        if ts['triggered']:
            return None

        # 更新最高价
        if ts['high_price'] is None or current_price > ts['high_price']:
            ts['high_price'] = current_price

        # 计算跟踪止损价
        trailing_stop_price = ts['high_price'] * (1 - ts['trailing_pct'])

        # 检查是否触发
        if current_price <= trailing_stop_price:
            ts['triggered'] = True
            return TradingSignal(
                code=code,
                name=code,
                signal_type='SELL',
                price=current_price,
                strength=95,
                reason=f"移动止损触发: 从高点{ts['high_price']:.2f}回落{ts['trailing_pct']:.1%}",
                strategy='TrailingStop'
            )

        return None

    def check_price_alerts(
        self,
        prices: Dict[str, float]
    ) -> List[TradingSignal]:
        """检查价格警报"""
        signals = []

        for code, alert in self.price_alerts.items():
            if code not in prices:
                continue

            price = prices[code]
            name = alert['name']

            if alert['high'] and price >= alert['high']:
                signals.append(TradingSignal(
                    code=code,
                    name=name,
                    signal_type='SELL',
                    price=price,
                    strength=90,
                    reason=f"价格突破上限 ¥{alert['high']:.2f}",
                    strategy='PriceAlert'
                ))

            if alert['low'] and price <= alert['low']:
                signals.append(TradingSignal(
                    code=code,
                    name=name,
                    signal_type='BUY',
                    price=price,
                    strength=90,
                    reason=f"价格突破下限 ¥{alert['low']:.2f}",
                    strategy='PriceAlert'
                ))

        return signals

    def check_position_alerts(
        self,
        positions: Dict[str, Dict],
        prices: Dict[str, float]
    ) -> List[TradingSignal]:
        """检查持仓警报"""
        signals = []

        for code, alert in self.position_alerts.items():
            if code not in positions:
                continue

            pos = positions[code]
            current_price = prices.get(code, pos.get('current_price', 0))
            entry_price = pos.get('entry_price', pos.get('avg_cost', 0))

            if entry_price <= 0 or current_price <= 0:
                continue

            change_pct = (current_price - entry_price) / entry_price * 100
            name = alert['name']

            if change_pct >= alert['gain_pct']:
                signals.append(TradingSignal(
                    code=code,
                    name=name,
                    signal_type='SELL',
                    price=current_price,
                    strength=min(change_pct * 5, 100),
                    reason=f"盈利达到 {change_pct:.1f}%，触发警报 {alert['gain_pct']:.1f}%",
                    strategy='PositionAlert',
                    expected_return=change_pct
                ))

            if change_pct <= alert['loss_pct']:
                signals.append(TradingSignal(
                    code=code,
                    name=name,
                    signal_type='SELL',
                    price=current_price,
                    strength=min(abs(change_pct) * 5, 100),
                    reason=f"亏损达到 {change_pct:.1f}%，触发警报 {alert['loss_pct']:.1f}%",
                    strategy='PositionAlert',
                    risk_level='HIGH'
                ))

        return signals

    def check_risk_alerts(
        self,
        metrics: Dict[str, float]
    ) -> List[TradingSignal]:
        """检查风险警报"""
        signals = []

        for name, threshold in self.risk_alerts.items():
            if name in metrics:
                value = metrics[name]

                if value >= threshold:
                    signals.append(TradingSignal(
                        code='PORTFOLIO',
                        name='组合',
                        signal_type='WARNING',
                        price=0,
                        strength=min(value / threshold * 50, 100),
                        reason=f"{name}达到 {value:.2f}，超过阈值 {threshold:.2f}",
                        strategy='RiskAlert'
                    ))

        return signals

    def run_check(
        self,
        prices: Dict[str, float],
        positions: Dict[str, Dict] = None,
        risk_metrics: Dict[str, float] = None
    ) -> List[TradingSignal]:
        """运行所有检查"""
        all_signals = []

        all_signals.extend(self.check_price_alerts(prices))

        if positions:
            all_signals.extend(self.check_position_alerts(positions, prices))

        if risk_metrics:
            all_signals.extend(self.check_risk_alerts(risk_metrics))

        # 移动止损检查
        for code in self.trailing_stops:
            if code in prices:
                signal = self.update_trailing_stop(code, prices[code])
                if signal:
                    all_signals.append(signal)

        # 发送通知
        if all_signals:
            self.notifier.notify_batch(all_signals)

        return all_signals


# ============================================================
# 便捷管道函数: SignalAggregator → SignalNotifier → TapeBridge
# ============================================================


def aggregate_and_notify(
    signals: List[TradingSignal],
    aggregator=None,
    notifier: SignalNotifier = None,
    tape_bridge=None,
    config: NotificationConfig = None,
    confidence_calculator=None,
    prev_prices: Dict[str, float] = None,
    min_strength: float = None,
    dedup_window: int = None,
    save_history: bool = False,
) -> Dict:
    """
    一键完成信号处理完整管道。

    链路:
    1. 信号增强（置信度计算）
    2. 聚合去重 & 冲突解决（SignalAggregator）
    3. 通知推送（SignalNotifier）
    4. 纸带记录（TapeBridge，可选）
    5. 历史持久化（可选）

    Args:
        signals: 原始交易信号列表
        aggregator: SignalAggregator 实例 (None=自动创建)
        notifier: SignalNotifier 实例 (None=自动创建)
        tape_bridge: TapeBridge 实例 (None=跳过纸带)
        config: NotificationConfig (None=自动创建)
        confidence_calculator: TradingSignalConfidenceCalculator 实例 (None=使用默认)
        prev_prices: {code: prev_close_price} 字典 (用于 TapeBridge)
        save_history: 是否持久化到文件

    Returns:
        {
            'aggregated': List[AggregatedSignal],
            'notified': int,      # 成功通知数
            'recorded': int,      # 纸带记录数
            'conflicts': bool,    # 是否有冲突
            'statistics': Dict,
        }
    """
    # 自动创建组件
    if aggregator is None:
        aggregator = SignalAggregator(dedup_window=dedup_window or 300)

    if notifier is None:
        cfg = config or NotificationConfig()
        if min_strength is not None:
            cfg.min_strength = min_strength
        notifier = SignalNotifier(cfg)

    calc = confidence_calculator or TradingSignalConfidenceCalculator()

    # Step 1: 增强信号（计算置信度）
    enhanced = []
    for sig in signals:
        enhanced.append(calc.enhance_signal(sig, market_data={}))

    # Step 2: 聚合 & 去重
    agg_result = aggregator.process(enhanced)

    # Step 3: 通知（从 SignalPriority 映射到 NotificationLevel）
    _PRIO_TO_LEVEL = {
        'CRITICAL': NotificationLevel.CRITICAL,
        'HIGH': NotificationLevel.WARNING,
        'MEDIUM': NotificationLevel.INFO,
        'LOW': NotificationLevel.INFO,
    }
    notified = 0
    for agg_signal in agg_result.signals:
        raw = agg_signal.signal
        level = _PRIO_TO_LEVEL.get(agg_signal.priority.name, NotificationLevel.INFO)
        if notifier.notify(raw, level):
            notified += 1

    # Step 4: 纸带记录
    recorded = 0
    if tape_bridge is not None:
        for raw in signals:
            prev_close = (prev_prices or {}).get(raw.code) if prev_prices else None
            tape_bridge.record_signal(raw, prev_close=prev_close)
            recorded = len(tape_bridge.recorder.entries)

    # Step 5: 持久化
    if save_history:
        notifier.save_history_to_file()

    return {
        'aggregated': agg_result.signals,
        'notified': notified,
        'recorded': recorded,
        'conflicts': agg_result.has_conflicts,
        'statistics': notifier.get_statistics(),
    }


def demo():
    """演示函数"""
    print("=" * 60)
    print("Enhanced Signal Notification Demo")
    print("=" * 60)

    # 创建配置
    config = NotificationConfig(
        enable_desktop=True,
        enable_sound=True,
        enable_dingtalk=False,
        min_strength=50
    )

    # 创建通知器
    notifier = SignalNotifier(config)

    # 创建测试信号
    signal = TradingSignal(
        code='600519',
        name='贵州茅台',
        signal_type='BUY',
        price=1850.0,
        strength=85.0,
        reason='MACD金叉，RSI超卖，均线多头排列',
        strategy='MACD+RSI',
        target_price=2000.0,
        stop_loss=1700.0,
        position_size=0.15,
        risk_level='MEDIUM'
    )

    print(f"\n[Send Notification]")
    result = notifier.notify(signal, NotificationLevel.INFO)
    print(f"  Result: {'Success' if result else 'Failed'}")

    # 重复信号测试（应该被去重）
    print(f"\n[Duplicate Test]")
    result2 = notifier.notify(signal, NotificationLevel.INFO)
    print(f"  Result: {'Blocked (duplicate)' if not result2 else 'Sent'}")

    # 创建警报管理器
    print(f"\n[Alert Manager]")
    alert_mgr = AlertManager(notifier)

    # 添加价格警报
    alert_mgr.add_price_alert('600519', '贵州茅台', high_price=1900, low_price=1700)
    alert_mgr.add_trailing_stop('600519', stop_loss_pct=0.07, trailing_pct=0.03)

    # 检查警报
    signals = alert_mgr.run_check({'600519': 1920})
    print(f"  Alerts triggered: {len(signals)}")
    for s in signals:
        print(f"    {s.signal_type}: {s.reason}")

    # 统计信息
    stats = notifier.get_statistics()
    print(f"\n[Statistics]")
    print(f"  Total signals: {stats['total_signals']}")
    print(f"  Buy/Sell: {stats['buy_signals']}/{stats['sell_signals']}")


if __name__ == '__main__':
    demo()