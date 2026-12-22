"""
测试 core/config/registry.py — 统一配置注册表
==============================================
覆盖：默认值、用户覆盖、验证、边界、向后兼容、reset、snapshot 等
"""

from __future__ import annotations

import copy

import pytest

from core.config.registry import (
    ConfigRegistry,
    # 便捷常量
    STOP_LOSS_SHORT,
    STOP_LOSS_MEDIUM,
    STOP_LOSS_LONG,
    TAKE_PROFIT_SHORT,
    TAKE_PROFIT_MEDIUM,
    TAKE_PROFIT_LONG,
    TRAILING_STOP_TRIGGER,
    DRAWDOWN_FREEZE_THRESHOLD,
    CONSECUTIVE_STOP_LOSS_LIMIT,
    DAILY_LOSS_LIMIT,
    SIGNAL_CONFIDENCE_THRESHOLD,
    ADX_THRESHOLD,
    VOLUME_MA_PERIOD,
)


# ===================================================================
# 1. 默认值正确
# ===================================================================

class TestDefaults:
    """注册表默认值必须与任务定义一致"""

    def setup_method(self):
        self.cfg = ConfigRegistry()

    def test_stop_loss_short(self):
        assert self.cfg.get("stop_loss_short") == 0.05

    def test_stop_loss_medium(self):
        assert self.cfg.get("stop_loss_medium") == 0.08

    def test_stop_loss_long(self):
        assert self.cfg.get("stop_loss_long") == 0.03

    def test_take_profit_short(self):
        assert self.cfg.get("take_profit_short") == 0.10

    def test_take_profit_medium(self):
        assert self.cfg.get("take_profit_medium") == 0.15

    def test_take_profit_long(self):
        assert self.cfg.get("take_profit_long") == 0.05

    def test_trailing_stop_trigger(self):
        assert self.cfg.get("trailing_stop_trigger") == 0.08

    def test_drawdown_freeze(self):
        assert self.cfg.get("drawdown_freeze_threshold") == 0.10

    def test_consecutive_stop_loss_limit(self):
        assert self.cfg.get("consecutive_stop_loss_limit") == 3

    def test_daily_loss_limit(self):
        assert self.cfg.get("daily_loss_limit") == 0.05

    def test_signal_confidence(self):
        assert self.cfg.get("signal_confidence_threshold") == 0.6

    def test_adx_threshold(self):
        assert self.cfg.get("adx_threshold") == 25.0

    def test_volume_ma_period(self):
        assert self.cfg.get("volume_ma_period") == 20


# ===================================================================
# 2. 用户覆盖
# ===================================================================

class TestOverrides:
    """用户传入 overrides 应正确覆盖默认值"""

    def test_single_override(self):
        cfg = ConfigRegistry(overrides={"stop_loss_short": 0.03})
        assert cfg.get("stop_loss_short") == 0.03
        # 其他值应保持默认
        assert cfg.get("stop_loss_medium") == 0.08

    def test_multiple_overrides(self):
        cfg = ConfigRegistry(overrides={
            "stop_loss_short": 0.02,
            "adx_threshold": 30,
            "volume_ma_period": 50,
        })
        assert cfg.get("stop_loss_short") == 0.02
        assert cfg.get("adx_threshold") == 30
        assert cfg.get("volume_ma_period") == 50

    def test_unknown_key_raises(self):
        with pytest.raises(KeyError, match="未知配置项"):
            ConfigRegistry(overrides={"nonexistent_key": 1})

    def test_set_runtime(self):
        cfg = ConfigRegistry()
        cfg.set("signal_confidence_threshold", 0.8)
        assert cfg.get("signal_confidence_threshold") == 0.8

    def test_set_unknown_key_raises(self):
        cfg = ConfigRegistry()
        with pytest.raises(KeyError, match="未知配置项"):
            cfg.set("fake_key", 999)

    def test_update_batch(self):
        cfg = ConfigRegistry()
        cfg.update({"stop_loss_short": 0.01, "daily_loss_limit": 0.02})
        assert cfg.get("stop_loss_short") == 0.01
        assert cfg.get("daily_loss_limit") == 0.02


# ===================================================================
# 3. 验证
# ===================================================================

class TestValidation:
    """validate() 必须正确识别合法 / 非法值"""

    def test_defaults_pass(self):
        cfg = ConfigRegistry()
        valid, errors = cfg.validate()
        assert valid is True
        assert errors == []

    def test_valid_value_passes(self):
        cfg = ConfigRegistry()
        cfg.set("stop_loss_short", 0.5)
        valid, errors = cfg.validate()
        assert valid is True

    def test_below_min_fails(self):
        cfg = ConfigRegistry()
        cfg.set("stop_loss_short", -0.01)
        valid, errors = cfg.validate()
        assert valid is False
        assert any("stop_loss_short" in e for e in errors)

    def test_above_max_fails(self):
        cfg = ConfigRegistry()
        cfg.set("signal_confidence_threshold", 1.5)
        valid, errors = cfg.validate()
        assert valid is False
        assert any("signal_confidence_threshold" in e for e in errors)

    def test_wrong_type_fails(self):
        cfg = ConfigRegistry()
        cfg.set("volume_ma_period", "twenty")
        valid, errors = cfg.validate()
        assert valid is False
        assert any("volume_ma_period" in e for e in errors)

    def test_validate_or_raise_success(self):
        cfg = ConfigRegistry()
        cfg.validate_or_raise()  # 不应抛异常

    def test_validate_or_raise_failure(self):
        cfg = ConfigRegistry()
        cfg.set("daily_loss_limit", -1)
        with pytest.raises(ValueError, match="配置验证失败"):
            cfg.validate_or_raise()


# ===================================================================
# 4. Reset
# ===================================================================

class TestReset:
    """reset / reset_all 行为"""

    def test_reset_single(self):
        cfg = ConfigRegistry(overrides={"stop_loss_short": 0.01})
        assert cfg.get("stop_loss_short") == 0.01
        cfg.reset("stop_loss_short")
        assert cfg.get("stop_loss_short") == 0.05

    def test_reset_all(self):
        cfg = ConfigRegistry(overrides={
            "stop_loss_short": 0.01,
            "adx_threshold": 99,
        })
        cfg.reset_all()
        assert cfg.get("stop_loss_short") == 0.05
        assert cfg.get("adx_threshold") == 25.0

    def test_reset_unknown_key(self):
        cfg = ConfigRegistry()
        with pytest.raises(KeyError):
            cfg.reset("no_such_key")


# ===================================================================
# 5. Snapshot 深拷贝隔离
# ===================================================================

class TestSnapshot:
    """snapshot 必须是深拷贝，修改不互相影响"""

    def test_snapshot_is_copy(self):
        cfg = ConfigRegistry()
        snap = cfg.snapshot
        snap["stop_loss_short"] = 0.99
        assert cfg.get("stop_loss_short") == 0.05  # 不受影响

    def test_snapshot_contains_all(self):
        cfg = ConfigRegistry()
        snap = cfg.snapshot
        assert len(snap) == len(cfg.keys)


# ===================================================================
# 6. has_override
# ===================================================================

class TestHasOverride:
    """has_override 正确标记被覆盖的字段"""

    def test_no_overrides(self):
        cfg = ConfigRegistry()
        assert cfg.has_override("stop_loss_short") is False

    def test_after_override(self):
        cfg = ConfigRegistry(overrides={"stop_loss_short": 0.03})
        assert cfg.has_override("stop_loss_short") is True

    def test_unknown_key(self):
        cfg = ConfigRegistry()
        assert cfg.has_override("ghost_key") is False


# ===================================================================
# 7. 向后兼容：旧代码可直接导入常量
# ===================================================================

class TestBackwardCompatibility:
    """旧代码不修改，直接 import 常量即可使用"""

    def test_stop_loss_constants(self):
        assert STOP_LOSS_SHORT == 0.05
        assert STOP_LOSS_MEDIUM == 0.08
        assert STOP_LOSS_LONG == 0.03

    def test_take_profit_constants(self):
        assert TAKE_PROFIT_SHORT == 0.10
        assert TAKE_PROFIT_MEDIUM == 0.15
        assert TAKE_PROFIT_LONG == 0.05

    def test_other_constants(self):
        assert TRAILING_STOP_TRIGGER == 0.08
        assert DRAWDOWN_FREEZE_THRESHOLD == 0.10
        assert CONSECUTIVE_STOP_LOSS_LIMIT == 3
        assert DAILY_LOSS_LIMIT == 0.05
        assert SIGNAL_CONFIDENCE_THRESHOLD == 0.6
        assert ADX_THRESHOLD == 25.0
        assert VOLUME_MA_PERIOD == 20


# ===================================================================
# 8. 便捷属性
# ===================================================================

class TestConvenience:
    """schema / keys / repr / str"""

    def test_keys(self):
        cfg = ConfigRegistry()
        assert len(cfg.keys) == 13  # 共 13 个字段

    def test_schema(self):
        cfg = ConfigRegistry()
        schema = cfg.schema
        assert "stop_loss_short" in schema
        assert schema["stop_loss_short"]["type"] == float
        assert schema["stop_loss_short"]["default"] == 0.05

    def test_repr(self):
        cfg = ConfigRegistry()
        assert "ConfigRegistry" in repr(cfg)

    def test_str(self):
        cfg = ConfigRegistry()
        s = str(cfg)
        assert "stop_loss_short" in s
        assert "0.05" in s


# ===================================================================
# 9. 边界值
# ===================================================================

class TestEdgeCases:
    """边界值应通过验证"""

    def test_zero_float(self):
        cfg = ConfigRegistry()
        cfg.set("stop_loss_short", 0.0)
        valid, _ = cfg.validate()
        assert valid is True

    def test_max_float(self):
        cfg = ConfigRegistry()
        cfg.set("stop_loss_short", 1.0)
        valid, _ = cfg.validate()
        assert valid is True

    def test_int_as_float(self):
        """int 赋值给 float 字段应通过"""
        cfg = ConfigRegistry()
        cfg.set("stop_loss_short", 0)   # int 0
        valid, _ = cfg.validate()
        assert valid is True

    def test_min_int_field(self):
        cfg = ConfigRegistry()
        cfg.set("volume_ma_period", 1)
        valid, _ = cfg.validate()
        assert valid is True

    def test_below_min_int(self):
        cfg = ConfigRegistry()
        cfg.set("volume_ma_period", 0)
        valid, errors = cfg.validate()
        assert valid is False
