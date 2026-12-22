"""
System Health Check

系统健康检查 - 验证所有验证器正常工作
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from core.utils.validators import (
    validate_not_empty,
    validate_range,
    validate_positive,
    validate_numeric,
    handle_nan_inf,
)
from core.risk import RiskManager
from live_trading import LiveCapitalManager


def check_validators():
    """检查所有验证器是否正常工作"""
    print("=" * 60)
    print("系统健康检查 - 验证器验证")
    print("=" * 60)
    
    results = []
    
    # Test validate_not_empty
    print("\n[1] validate_not_empty")
    try:
        validate_not_empty([1, 2, 3], "test_list")
        validate_not_empty({"key": "value"}, "test_dict")
        try:
            validate_not_empty([], "empty_list")
            results.append(("validate_not_empty (empty)", False, "Should have raised ValueError"))
        except ValueError:
            results.append(("validate_not_empty (empty)", True, "OK"))
        try:
            validate_not_empty(None, "none")
            results.append(("validate_not_empty (None)", False, "Should have raised ValueError"))
        except ValueError:
            results.append(("validate_not_empty (None)", True, "OK"))
    except Exception as e:
        results.append(("validate_not_empty", False, str(e)))
    
    # Test validate_range
    print("[2] validate_range")
    try:
        validate_range(0.5, 0.0, 1.0, "test_value")
        results.append(("validate_range (valid)", True, "OK"))
        try:
            validate_range(1.5, 0.0, 1.0, "test_value")
            results.append(("validate_range (out of range)", False, "Should have raised ValueError"))
        except ValueError:
            results.append(("validate_range (out of range)", True, "OK"))
    except Exception as e:
        results.append(("validate_range", False, str(e)))
    
    # Test validate_positive
    print("[3] validate_positive")
    try:
        validate_positive(42.0, "test_value")
        results.append(("validate_positive (valid)", True, "OK"))
        try:
            validate_positive(-1.0, "test_value")
            results.append(("validate_positive (negative)", False, "Should have raised ValueError"))
        except ValueError:
            results.append(("validate_positive (negative)", True, "OK"))
    except Exception as e:
        results.append(("validate_positive", False, str(e)))
    
    # Test validate_numeric
    print("[4] validate_numeric")
    try:
        validate_numeric(42, "test_value")
        validate_numeric(3.14, "test_value")
        results.append(("validate_numeric (valid)", True, "OK"))
        try:
            validate_numeric("string", "test_value")
            results.append(("validate_numeric (invalid)", False, "Should have raised TypeError"))
        except TypeError:
            results.append(("validate_numeric (invalid)", True, "OK"))
    except Exception as e:
        results.append(("validate_numeric", False, str(e)))
    
    # Test handle_nan_inf
    print("[5] handle_nan_inf")
    import numpy as np
    try:
        assert handle_nan_inf(float('nan')) == 0.0
        assert handle_nan_inf(float('inf')) == 0.0
        assert handle_nan_inf(-float('inf')) == 0.0
        assert handle_nan_inf(42.0) == 42.0
        results.append(("handle_nan_inf", True, "OK"))
    except Exception as e:
        results.append(("handle_nan_inf", False, str(e)))
    
    return results


def check_risk_manager_integration():
    """检查RiskManager验证器集成"""
    print("\n" + "=" * 60)
    print("系统健康检查 - RiskManager集成")
    print("=" * 60)
    
    results = []
    
    print("\n[1] RiskManager valid initialization")
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            manager = RiskManager(
                db_path=str(db_path),
                max_drawdown=0.15,
                max_position=0.85,
                max_single_position=0.25,
                min_cash_ratio=0.05,
            )
            results.append(("RiskManager valid init", True, "OK"))
    except Exception as e:
        results.append(("RiskManager valid init", False, str(e)))
    
    print("[2] RiskManager invalid parameters")
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            try:
                RiskManager(db_path=str(db_path), max_drawdown=1.5)
                results.append(("RiskManager invalid max_drawdown", False, "Should have raised ValueError"))
            except ValueError:
                results.append(("RiskManager invalid max_drawdown", True, "OK"))
            
            try:
                RiskManager(db_path=str(db_path), max_position=-0.1)
                results.append(("RiskManager invalid max_position", False, "Should have raised ValueError"))
            except ValueError:
                results.append(("RiskManager invalid max_position", True, "OK"))
    except Exception as e:
        results.append(("RiskManager invalid params", False, str(e)))
    
    return results


def check_live_capital_manager():
    """检查LiveCapitalManager验证器集成"""
    print("\n" + "=" * 60)
    print("系统健康检查 - LiveCapitalManager集成")
    print("=" * 60)
    
    results = []
    
    print("\n[1] LiveCapitalManager valid initialization")
    try:
        manager = LiveCapitalManager(initial_cash=100000)
        results.append(("LiveCapitalManager valid init", True, "OK"))
    except Exception as e:
        results.append(("LiveCapitalManager valid init", False, str(e)))
    
    print("[2] LiveCapitalManager invalid parameters")
    try:
        try:
            LiveCapitalManager(initial_cash=-1000)
            results.append(("LiveCapitalManager invalid cash", False, "Should have raised ValueError"))
        except ValueError:
            results.append(("LiveCapitalManager invalid cash", True, "OK"))
    except Exception as e:
        results.append(("LiveCapitalManager invalid params", False, str(e)))
    
    return results


def main():
    """运行所有健康检查"""
    print("\n" + "=" * 60)
    print("量化交易系统 - 健康检查")
    print("=" * 60)
    
    all_results = []
    
    # Run checks
    all_results.extend(check_validators())
    all_results.extend(check_risk_manager_integration())
    all_results.extend(check_live_capital_manager())
    
    # Print summary
    print("\n" + "=" * 60)
    print("检查结果汇总")
    print("=" * 60)
    
    passed = 0
    failed = 0
    for name, success, message in all_results:
        status = "[PASS]" if success else "[FAIL]"
        print(f"{status} | {name}: {message}")
        if success:
            passed += 1
        else:
            failed += 1
    
    print("\n" + "-" * 60)
    print(f"Total: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("\nAll checks passed! System validators working correctly.")
        return 0
    else:
        print("\nSome checks failed. Please review errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
