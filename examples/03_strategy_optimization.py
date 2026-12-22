"""
量化交易系统使用示例 - 策略参数优化

本示例展示如何使用策略优化器:
1. 网格搜索
2. 随机搜索
3. 敏感性分析
4. 步行forward验证
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from strategy_optimizer import ParameterOptimizer, ParameterSpace, WalkForwardValidator
import random


def dummy_strategy(params):
    """模拟策略评分函数"""
    import math
    # 模拟一个基于参数的评分函数
    period = params.get('period', 20)
    std_dev = params.get('std_dev', 2.0)

    # 模拟评分：period=20, std_dev=2.0 时最优
    score = 100 - abs(period - 20) * 3 - abs(std_dev - 2.0) * 10
    # 添加一些噪声
    score += random.uniform(-2, 2)
    return max(0, score)


def example_grid_search():
    """网格搜索示例"""
    print("=" * 50)
    print("示例1: 网格搜索优化")
    print("=" * 50)

    # 定义参数空间
    spaces = {
        'period': ParameterSpace('period', 'int', 10, 30, 5),  # 10, 15, 20, 25, 30
        'std_dev': ParameterSpace('std_dev', 'float', 1.5, 3.0, 0.5)  # 1.5, 2.0, 2.5, 3.0
    }

    # 创建优化器
    optimizer = ParameterOptimizer(
        strategy_func=dummy_strategy,
        parameter_spaces=spaces,
        maximize=True
    )

    # 执行网格搜索
    result = optimizer.grid_search()

    print(f"最优参数: {result.best_params}")
    print(f"最优分数: {result.best_score:.2f}")
    print(f"搜索点数: {len(result.results)}")
    print("\n详细结果:")
    for r in result.results[:5]:  # 只显示前5个
        print(f"  {r['params']} -> {r['score']:.2f}")


def example_random_search():
    """随机搜索示例"""
    print("\n" + "=" * 50)
    print("示例2: 随机搜索优化")
    print("=" * 50)

    spaces = {
        'period': ParameterSpace('period', 'int', 5, 60, 1),
        'std_dev': ParameterSpace('std_dev', 'float', 0.5, 5.0, 0.1),
        'threshold': ParameterSpace('threshold', 'float', 0.0, 1.0, 0.05)
    }

    optimizer = ParameterOptimizer(
        strategy_func=dummy_strategy,
        parameter_spaces=spaces,
        maximize=True
    )

    # 随机搜索50次
    result = optimizer.random_search(n_iterations=50)

    print(f"最优参数: {result.best_params}")
    print(f"最优分数: {result.best_score:.2f}")
    print(f"实际搜索: {len(result.results)} 点")


def example_sensitivity_analysis():
    """敏感性分析示例"""
    print("\n" + "=" * 50)
    print("示例3: 参数敏感性分析")
    print("=" * 50)

    spaces = {
        'period': ParameterSpace('period', 'int', 5, 60, 5),
        'std_dev': ParameterSpace('std_dev', 'float', 0.5, 5.0, 0.5)
    }

    optimizer = ParameterOptimizer(
        strategy_func=dummy_strategy,
        parameter_spaces=spaces,
        maximize=True
    )

    # 分析period参数的敏感性
    df = optimizer.sensitivity_analysis('period', n_points=10)

    print("Period参数敏感性:")
    print(df.to_string(index=False))

    # 找出最敏感参数
    if 'sensitivity' in df.columns:
        most_sensitive = df.loc[df['sensitivity'].idxmax()]
        print(f"\n最敏感参数值: period={most_sensitive['period']}")


def example_walk_forward():
    """步行forward验证示例"""
    print("\n" + "=" * 50)
    print("示例4: 步行Forward验证")
    print("=" * 50)

    import numpy as np
    import pandas as pd
    from datetime import datetime, timedelta

    # 生成模拟价格数据
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', end='2024-12-31', freq='D')
    prices = 100 + np.cumsum(np.random.randn(len(dates)) * 2)

    # 定义策略函数
    def backtest_strategy(params, data):
        """简化的回测策略"""
        period = params['period']
        if len(data) < period:
            return 0

        # 简单策略：均线交叉
        ma = data.rolling(period).mean()
        signal = (data > ma).astype(int).diff()
        return float(signal.sum() > 0)

    spaces = {
        'period': ParameterSpace('period', 'int', 10, 50, 10)
    }

    optimizer = ParameterOptimizer(
        strategy_func=backtest_strategy,
        parameter_spaces=spaces,
        maximize=True
    )

    # 配置步行forward验证
    validator = WalkForwardValidator(
        optimizer=optimizer,
        train_window=180,  # 训练窗口: 180天
        test_window=60,    # 测试窗口: 60天
        step=30            # 步进: 30天
    )

    # 执行验证
    results = validator.validate(prices)

    print(f"验证周期数: {len(results)}")
    print("\n各周期结果:")
    for i, r in enumerate(results):
        print(f"  周期{i+1}: train_score={r['train_score']:.2f}, "
              f"test_score={r['test_score']:.2f}, "
              f"best_params={r['best_params']}")

    # 汇总统计
    avg_train = np.mean([r['train_score'] for r in results])
    avg_test = np.mean([r['test_score'] for r in results])
    print(f"\n平均训练分数: {avg_train:.2f}")
    print(f"平均测试分数: {avg_test:.2f}")
    print(f"过拟合程度: {((avg_train - avg_test) / avg_train * 100):.1f}%")


def example_bayesian_optimization():
    """贝叶斯优化示例"""
    print("\n" + "=" * 50)
    print("示例5: 贝叶斯优化")
    print("=" * 50)

    spaces = {
        'period': ParameterSpace('period', 'int', 10, 50, 1),
        'std_dev': ParameterSpace('std_dev', 'float', 1.0, 4.0, 0.1)
    }

    optimizer = ParameterOptimizer(
        strategy_func=dummy_strategy,
        parameter_spaces=spaces,
        maximize=True
    )

    # 贝叶斯优化
    result = optimizer.bayesian_optimization(
        n_iterations=30,
        n_initial_points=5
    )

    print(f"最优参数: {result.best_params}")
    print(f"最优分数: {result.best_score:.2f}")
    print(f"实际评估: {len(result.results)} 次")


if __name__ == '__main__':
    example_grid_search()
    example_random_search()
    example_sensitivity_analysis()
    example_walk_forward()
    example_bayesian_optimization()
    print("\n" + "=" * 50)
    print("优化示例执行完成!")
    print("=" * 50)
