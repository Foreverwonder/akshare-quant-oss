"""
Quant System Core — 统一配置注册表
===================================
使用方式：
    from core.config.registry import ConfigRegistry

    cfg = ConfigRegistry()                          # 默认配置
    cfg = ConfigRegistry(overrides={'stop_loss_short': 0.03})  # 用户覆盖
    cfg.validate()                                  # 验证全部

    print(cfg.get('stop_loss_short'))               # → 0.03
    print(cfg.snapshot)                             # 完整快照
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 字段定义 — 每个字段包含：类型、默认值、允许范围、描述
# ---------------------------------------------------------------------------

_CONFIG_SCHEMA: Dict[str, Dict[str, Any]] = {
    # --- 止损默认值 ---
    "stop_loss_short": {
        "type": float,
        "default": 0.05,
        "min": 0.0,
        "max": 1.0,
        "doc": "短线止损比例（默认 5%）",
    },
    "stop_loss_medium": {
        "type": float,
        "default": 0.08,
        "min": 0.0,
        "max": 1.0,
        "doc": "中线止损比例（默认 8%）",
    },
    "stop_loss_long": {
        "type": float,
        "default": 0.03,
        "min": 0.0,
        "max": 1.0,
        "doc": "长线止损比例（默认 3%）",
    },
    # --- 止盈默认值 ---
    "take_profit_short": {
        "type": float,
        "default": 0.10,
        "min": 0.0,
        "max": 2.0,
        "doc": "短线止盈比例（默认 10%）",
    },
    "take_profit_medium": {
        "type": float,
        "default": 0.15,
        "min": 0.0,
        "max": 2.0,
        "doc": "中线止盈比例（默认 15%）",
    },
    "take_profit_long": {
        "type": float,
        "default": 0.05,
        "min": 0.0,
        "max": 2.0,
        "doc": "长线止盈比例（默认 5%）",
    },
    # --- 移动止损 ---
    "trailing_stop_trigger": {
        "type": float,
        "default": 0.08,
        "min": 0.0,
        "max": 1.0,
        "doc": "移动止损触发阈值（默认 8%）",
    },
    # --- 回撤控制 ---
    "drawdown_freeze_threshold": {
        "type": float,
        "default": 0.10,
        "min": 0.0,
        "max": 1.0,
        "doc": "回撤冻结阈值（默认 10%）",
    },
    # --- 连续止损 ---
    "consecutive_stop_loss_limit": {
        "type": int,
        "default": 3,
        "min": 0,
        "max": 100,
        "doc": "连续止损次数阈值（默认 3 次）",
    },
    # --- 单日亏损上限 ---
    "daily_loss_limit": {
        "type": float,
        "default": 0.05,
        "min": 0.0,
        "max": 1.0,
        "doc": "单日亏损上限（默认 5%）",
    },
    # --- 信号 ---
    "signal_confidence_threshold": {
        "type": float,
        "default": 0.6,
        "min": 0.0,
        "max": 1.0,
        "doc": "信号置信度阈值（默认 0.6）",
    },
    "adx_threshold": {
        "type": float,
        "default": 25.0,
        "min": 0.0,
        "max": 100.0,
        "doc": "ADX 趋势强度阈值（默认 25）",
    },
    "volume_ma_period": {
        "type": int,
        "default": 20,
        "min": 1,
        "max": 1000,
        "doc": "成交量均线周期（默认 20）",
    },
}


# ---------------------------------------------------------------------------
# ConfigRegistry 类
# ---------------------------------------------------------------------------

class ConfigRegistry:
    """统一的配置注册表

    支持三层配置：
    1. 内建默认值（_CONFIG_SCHEMA）
    2. 用户传入的覆盖值（overrides）
    3. 运行时动态设置（set()）

    用法：

    >>> cfg = ConfigRegistry()
    >>> cfg.get('stop_loss_short')      # 0.05

    >>> cfg = ConfigRegistry(overrides={'stop_loss_short': 0.04})
    >>> cfg.get('stop_loss_short')      # 0.04

    >>> cfg.set('adx_threshold', 30)
    >>> cfg.validate()                  # 无异常则校验通过
    """

    def __init__(self, overrides: Optional[Dict[str, Any]] = None):
        self._values: Dict[str, Any] = {}
        # 写入默认值
        for key, spec in _CONFIG_SCHEMA.items():
            self._values[key] = copy.deepcopy(spec["default"])
        # 应用用户覆盖
        if overrides:
            for key, value in overrides.items():
                if key not in _CONFIG_SCHEMA:
                    raise KeyError(
                        f"未知配置项: '{key}'。"
                        f"可用字段: {list(_CONFIG_SCHEMA.keys())}"
                    )
                self._values[key] = value

    # ------------------------------------------------------------------
    # 读 / 写
    # ------------------------------------------------------------------

    def get(self, key: str) -> Any:
        """获取配置值

        Args:
            key: 配置键名

        Returns:
            对应的配置值

        Raises:
            KeyError: 键不存在
        """
        if key not in _CONFIG_SCHEMA:
            raise KeyError(
                f"未知配置项: '{key}'。"
                f"可用字段: {list(_CONFIG_SCHEMA.keys())}"
            )
        return self._values[key]

    def set(self, key: str, value: Any) -> None:
        """设置单个配置值（运行时覆盖）

        Args:
            key: 配置键名
            value: 新的配置值

        Raises:
            KeyError: 键不存在
        """
        if key not in _CONFIG_SCHEMA:
            raise KeyError(
                f"未知配置项: '{key}'。"
                f"可用字段: {list(_CONFIG_SCHEMA.keys())}"
            )
        self._values[key] = value

    # ------------------------------------------------------------------
    # 批量操作
    # ------------------------------------------------------------------

    def update(self, overrides: Dict[str, Any]) -> None:
        """批量更新配置值

        Args:
            overrides: 键值对字典，会覆盖现有值
        """
        for key, value in overrides.items():
            self.set(key, value)

    def reset(self, key: str) -> None:
        """重置单个配置到默认值

        Args:
            key: 配置键名
        """
        if key not in _CONFIG_SCHEMA:
            raise KeyError(
                f"未知配置项: '{key}'。"
                f"可用字段: {list(_CONFIG_SCHEMA.keys())}"
            )
        self._values[key] = copy.deepcopy(_CONFIG_SCHEMA[key]["default"])

    def reset_all(self) -> None:
        """重置全部配置到默认值"""
        for key in _CONFIG_SCHEMA:
            self.reset(key)

    # ------------------------------------------------------------------
    # 验证
    # ------------------------------------------------------------------

    def validate(self) -> Tuple[bool, List[str]]:
        """验证所有配置值

        Returns:
            (is_valid, errors) — 布尔值 + 错误消息列表
        """
        errors: List[str] = []

        for key, spec in _CONFIG_SCHEMA.items():
            value = self._values.get(key)

            # 类型校验
            expected_type = spec["type"]
            if not isinstance(value, expected_type):
                # int 是 float 的子类型，可以接受
                if expected_type is float and isinstance(value, int):
                    pass
                else:
                    errors.append(
                        f"'{key}': 期望类型 {expected_type.__name__}, "
                        f"实际 {type(value).__name__} (值={value})"
                    )
                    continue

            # 范围校验
            min_val = spec.get("min")
            max_val = spec.get("max")
            if min_val is not None and value < min_val:
                errors.append(f"'{key}': 值 {value} 小于最小值 {min_val}")
            if max_val is not None and value > max_val:
                errors.append(f"'{key}': 值 {value} 大于最大值 {max_val}")

        return (len(errors) == 0, errors)

    def validate_or_raise(self) -> None:
        """验证配置，如果失败则抛出 ValueError

        Raises:
            ValueError: 包含所有验证错误的汇总信息
        """
        is_valid, errors = self.validate()
        if not is_valid:
            raise ValueError(
                f"配置验证失败 ({len(errors)} 个错误):\n"
                + "\n".join(f"  • {e}" for e in errors)
            )

    # ------------------------------------------------------------------
    # 导出
    # ------------------------------------------------------------------

    @property
    def snapshot(self) -> Dict[str, Any]:
        """返回当前配置的不可变快照（深拷贝）

        Returns:
            包含所有配置键值对的字典
        """
        return copy.deepcopy(self._values)

    @property
    def schema(self) -> Dict[str, Dict[str, Any]]:
        """返回完整的配置 schema（只读）"""
        return copy.deepcopy(_CONFIG_SCHEMA)

    @property
    def keys(self) -> List[str]:
        """返回所有配置键的列表"""
        return list(_CONFIG_SCHEMA.keys())

    def has_override(self, key: str) -> bool:
        """检查某个 key 是否被用户覆盖（不同于默认值）

        Args:
            key: 配置键名

        Returns:
            True 如果当前值与默认值不同
        """
        if key not in _CONFIG_SCHEMA:
            return False
        return self._values[key] != _CONFIG_SCHEMA[key]["default"]

    def __repr__(self) -> str:
        return f"ConfigRegistry({len(self._values)} keys)"

    def __str__(self) -> str:
        lines = ["ConfigRegistry (配置注册表):"]
        for key in self.keys:
            val = self._values[key]
            marker = " ✱" if self.has_override(key) else ""
            lines.append(f"  {key}: {val}{marker}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 便捷常量 — 旧代码可以直接导入使用，保持向后兼容
# ---------------------------------------------------------------------------

# 止损默认值
STOP_LOSS_SHORT: float = 0.05   # 5%
STOP_LOSS_MEDIUM: float = 0.08  # 8%
STOP_LOSS_LONG: float = 0.03    # 3%

# 止盈默认值
TAKE_PROFIT_SHORT: float = 0.10   # 10%
TAKE_PROFIT_MEDIUM: float = 0.15  # 15%
TAKE_PROFIT_LONG: float = 0.05    # 5%

# 移动止损
TRAILING_STOP_TRIGGER: float = 0.08  # 8%

# 回撤控制
DRAWDOWN_FREEZE_THRESHOLD: float = 0.10  # 10%

# 连续止损
CONSECUTIVE_STOP_LOSS_LIMIT: int = 3

# 单日亏损
DAILY_LOSS_LIMIT: float = 0.05  # 5%

# 信号
SIGNAL_CONFIDENCE_THRESHOLD: float = 0.6
ADX_THRESHOLD: float = 25.0
VOLUME_MA_PERIOD: int = 20
