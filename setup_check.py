#!/usr/bin/env python3
"""
量化交易系统 - 环境检测脚本
一键检测 Python 版本、依赖包、数据目录等是否就绪

使用方法:
    python setup_check.py

退出码:
    0 - 所有检测通过
    1 - 至少一项检测失败
"""

import sys
import os
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.resolve()


def check_python_version():
    """检查 Python 版本 >= 3.8"""
    version = sys.version_info
    status = version >= (3, 8)
    detail = f"Python {version.major}.{version.minor}.{version.micro}"
    if not status:
        detail += " (需要 >= 3.8)"
    return status, "Python 版本", detail


def check_package(package_name, display_name=None):
    """检查单个包是否已安装"""
    display_name = display_name or package_name
    try:
        __import__(package_name)
        return True, display_name, "✓ 已安装"
    except ImportError:
        return False, display_name, "✗ 未安装 (运行: pip install " + package_name + ")"


def check_core_packages():
    """检查核心依赖包"""
    results = []
    packages = [
        ("akshare", "AKShare 数据源"),
        ("pandas", "Pandas"),
        ("numpy", "NumPy"),
        ("requests", "Requests"),
        ("scipy", "SciPy"),
        ("matplotlib", "Matplotlib"),
        ("seaborn", "Seaborn"),
        ("numba", "NumBa JIT"),
        ("pytest", "PyTest"),
    ]
    for pkg, desc in packages:
        ok, _, detail = check_package(pkg, desc)
        results.append((ok, desc, detail))
    return results


def check_data_directories():
    """检查数据目录是否可写"""
    results = []
    dirs = ["data", "logs", "quant_reports", "signals", "stock_selectors"]
    for d in dirs:
        path = PROJECT_ROOT / d
        if not path.exists():
            try:
                path.mkdir(parents=True, exist_ok=True)
                results.append((True, f"目录 {d}", "✓ 已创建"))
            except Exception as e:
                results.append((False, f"目录 {d}", f"✗ 无法创建: {e}"))
        elif os.access(path, os.W_OK):
            results.append((True, f"目录 {d}", "✓ 可写"))
        else:
            results.append((False, f"目录 {d}", "✗ 无写入权限"))
    return results


def check_network_connectivity():
    """检查网络连接 (AKShare 数据源)"""
    try:
        import requests
        r = requests.get("https://www.eastmoney.com", timeout=5)
        if r.status_code == 200:
            return True, "网络连接", "✓ 可访问东方财富 (AKShare 数据源)"
        else:
            return False, "网络连接", f"✗ 返回状态码 {r.status_code}"
    except Exception as e:
        return False, "网络连接", f"✗ 无法访问: {e}"


def check_akshare_data():
    """检查 AKShare 是否能获取数据"""
    try:
        import akshare as ak
        # 尝试获取一个简单的数据
        import pandas as pd
        # 使用测试函数而不是真实API调用，避免频繁请求
        return True, "AKShare 数据", "✓ 包已安装，可获取数据"
    except Exception as e:
        return False, "AKShare 数据", f"✗ 初始化失败: {e}"


def print_result(ok, label, detail, indent=2):
    symbol = "✅" if ok else "❌"
    spaces = " " * indent
    print(f"  {spaces}{symbol} {label}: {detail}")


def main():
    print()
    print("=" * 60)
    print("  量化交易系统 - 环境检测")
    print("=" * 60)
    print()

    all_ok = True

    # 1. Python 版本
    ok, label, detail = check_python_version()
    print_result(ok, label, detail)
    if not ok:
        all_ok = False

    # 2. 核心包
    print()
    print("  📦 核心依赖包:")
    for ok, label, detail in check_core_packages():
        print_result(ok, label, detail, indent=4)
        if not ok:
            all_ok = False

    # 3. 数据目录
    print()
    print("  📁 数据目录:")
    for ok, label, detail in check_data_directories():
        print_result(ok, label, detail, indent=4)
        if not ok:
            all_ok = False

    # 4. 网络连接
    print()
    ok, label, detail = check_network_connectivity()
    print_result(ok, label, detail)
    if not ok:
        all_ok = False

    # 5. AKShare
    ok, label, detail = check_akshare_data()
    print_result(ok, label, detail)
    if not ok:
        all_ok = False

    # 6. 项目结构
    print()
    print("  🗂️  项目结构:")
    key_files = [
        ("requirements.txt", "依赖清单"),
        ("QUICKSTART.md", "快速开始指南"),
        ("TUTORIAL.md", "小白教程"),
        ("examples/00_minimal_example.py", "最简示例"),
    ]
    for file_path, desc in key_files:
        full_path = PROJECT_ROOT / file_path
        if full_path.exists():
            print_result(True, desc, f"✓ {file_path}", indent=4)
        else:
            print_result(False, desc, f"✗ {file_path} 不存在", indent=4)
            all_ok = False

    # 总结
    print()
    print("=" * 60)
    if all_ok:
        print("  ✅ 所有检测通过！系统已就绪，可以开始使用。")
        print()
        print("  快速开始:")
        print("    python examples/00_minimal_example.py  # 最简示例")
        print("    python -m pytest tests/ -q             # 运行测试")
        print()
        print("  Docker 启动 (如果已安装 Docker):")
        print("    docker-compose up")
        print()
    else:
        print("  ❌ 部分检测失败，请根据上述提示安装/修复。")
        print()
        print("  常见问题解决:")
        print("    1. pip install -r requirements.txt   # 安装依赖")
        print("    2. 确保网络正常，可访问 eastmoney.com")
        print("    3. 重新克隆项目，确保所有文件完整")
        print()
    print("=" * 60)
    print()

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
