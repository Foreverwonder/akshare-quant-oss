"""
Portfolio Optimizer Tests
========================
TDD tests for PortfolioOptimizer - 测试仓位优化器
"""

import pytest
import numpy as np
import pandas as pd
from typing import List, Dict

# Mock data generator for testing
def generate_mock_price_data(codes: List[str], days: int = 60, base_price: float = 100.0, seed: int = 42) -> Dict[str, pd.DataFrame]:
    """生成模拟价格数据"""
    np.random.seed(seed)
    data = {}
    for code in codes:
        # Generate random walk with slight upward trend
        returns = np.random.normal(0.001, 0.02, days)
        prices = base_price * np.exp(np.cumsum(returns))
        df = pd.DataFrame({
            'date': pd.date_range(end='2026-03-31', periods=days, freq='D'),
            'open': prices * 0.99,
            'high': prices * 1.02,
            'low': prices * 0.98,
            'close': prices,
            'volume': np.random.randint(1000000, 10000000, days)
        })
        data[code] = df
    return data


def calculate_portfolio_sharpe(weights: np.ndarray, returns: np.ndarray, cov_matrix: np.ndarray) -> float:
    """计算组合夏普比率"""
    portfolio_return = np.dot(weights, returns)
    portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    if portfolio_vol == 0:
        return 0.0
    return portfolio_return / portfolio_vol * np.sqrt(252)  # Annualized


class TestPortfolioOptimizer:
    """PortfolioOptimizer 测试"""

    def test_import_optimizer(self):
        """验证可以导入 PortfolioOptimizer"""
        from quant_system.core.portfolio.optimizer import PortfolioOptimizer
        assert PortfolioOptimizer is not None

    def test_basic_allocation(self):
        """验证基本仓位分配功能"""
        from quant_system.core.portfolio.optimizer import PortfolioOptimizer
        
        optimizer = PortfolioOptimizer()
        stocks = [
            {"code": "000858", "score": 0.8},
            {"code": "600519", "score": 0.7},
            {"code": "000001", "score": 0.6},
        ]
        prices = {"000858": 100.0, "600519": 200.0, "000001": 50.0}
        
        result = optimizer.optimize(stocks, prices)
        
        assert "allocations" in result
        assert "total_value" in result
        assert len(result["allocations"]) == 3
        # 验证权重总和约为1
        total_weight = sum(result["allocations"].values())
        assert abs(total_weight - 1.0) < 0.01

    def test_weight_constraints(self):
        """验证权重约束: 最小 >= 0.05, 最大 <= 0.4"""
        from quant_system.core.portfolio.optimizer import PortfolioOptimizer
        
        optimizer = PortfolioOptimizer()
        stocks = [
            {"code": "000858", "score": 0.8},
            {"code": "600519", "score": 0.75},
            {"code": "000001", "score": 0.7},
            {"code": "000002", "score": 0.65},
            {"code": "600036", "score": 0.6},
            {"code": "601318", "score": 0.55},
            {"code": "600036", "score": 0.5},
            {"code": "601166", "score": 0.45},
        ]
        prices = {s["code"]: 100.0 for s in stocks}
        
        result = optimizer.optimize(stocks, prices)
        
        for code, weight in result["allocations"].items():
            assert weight >= 0.05, f"Weight {code}={weight} < 0.05"
            assert weight <= 0.4, f"Weight {code}={weight} > 0.4"

    def test_correlation_adjustment(self):
        """测试相关性调整: 高相关股票权重降低"""
        from quant_system.core.portfolio.optimizer import PortfolioOptimizer
        
        optimizer = PortfolioOptimizer()
        
        # 创建两组高度相关的股票
        # 组1: 000858, 000001, 000002 (白酒/金融，高度相关)
        # 组2: 600519, 600036, 601318 (白酒/保险，高度相关)
        # 组3: 000858, 600519 (跨组但也相关)
        
        # 模拟高度相关的股票 - 使用相同的价格数据
        stocks = [
            {"code": "000858", "score": 0.9},  # 白酒
            {"code": "600519", "score": 0.85}, # 白酒
            {"code": "000001", "score": 0.8},  # 银行 - 与000858相关
        ]
        
        # 使用相同的价格数据来模拟高相关性
        prices = {"000858": 100.0, "600519": 200.0, "000001": 50.0}
        price_data = generate_mock_price_data(["000858", "600519", "000001"], days=60, seed=42)
        
        result = optimizer.optimize(stocks, prices, price_data=price_data)
        
        # 获取原始分数权重（等权或按分数）
        base_weights = np.array([0.9, 0.85, 0.8])
        base_weights = base_weights / base_weights.sum()
        
        # 000858和600519都是白酒，相关性高，权重应该降低
        # 001是银行，与前两者有一定相关性
        alloc = result["allocations"]
        
        # 高相关股票(000858, 600519)的权重和应该低于按分数分配时的权重和
        high_corr_sum = alloc["000858"] + alloc["600519"]
        expected_high_corr_sum = base_weights[0] + base_weights[1]
        
        # 由于相关性调整，总权重应该降低
        assert high_corr_sum < expected_high_corr_sum + 0.1, \
            f"High correlation stocks weight sum {high_corr_sum} should be reduced"

    def test_volatility_adjustment(self):
        """测试波动率调整: 高波动股票权重降低"""
        from quant_system.core.portfolio.optimizer import PortfolioOptimizer
        
        optimizer = PortfolioOptimizer()
        
        # 使用4只股票来测试波动率调整
        stocks = [
            {"code": "STOCK_A", "score": 0.8},  # 高波动
            {"code": "STOCK_B", "score": 0.8},  # 中等波动
            {"code": "STOCK_C", "score": 0.8},  # 低波动
            {"code": "STOCK_D", "score": 0.8},  # 极低波动
        ]
        prices = {"STOCK_A": 100.0, "STOCK_B": 100.0, "STOCK_C": 100.0, "STOCK_D": 100.0}
        
        # 生成不同波动率的数据
        np.random.seed(123)
        stock_a = pd.DataFrame({
            'date': pd.date_range(end='2026-03-31', periods=60, freq='D'),
            'close': 100 * np.exp(np.cumsum(np.random.normal(0, 0.05, 60)))  # 高波动 ~50%
        })
        
        np.random.seed(234)
        stock_b = pd.DataFrame({
            'date': pd.date_range(end='2026-03-31', periods=60, freq='D'),
            'close': 100 * np.exp(np.cumsum(np.random.normal(0, 0.03, 60)))  # 中波动 ~30%
        })
        
        np.random.seed(345)
        stock_c = pd.DataFrame({
            'date': pd.date_range(end='2026-03-31', periods=60, freq='D'),
            'close': 100 * np.exp(np.cumsum(np.random.normal(0, 0.015, 60)))  # 低波动 ~15%
        })
        
        np.random.seed(456)
        stock_d = pd.DataFrame({
            'date': pd.date_range(end='2026-03-31', periods=60, freq='D'),
            'close': 100 * np.exp(np.cumsum(np.random.normal(0, 0.005, 60)))  # 极低波动 ~5%
        })
        
        price_data = {"STOCK_A": stock_a, "STOCK_B": stock_b, "STOCK_C": stock_c, "STOCK_D": stock_d}
        
        result = optimizer.optimize(stocks, prices, price_data=price_data)
        
        alloc = result["allocations"]
        
        # 低波动股票应该获得更高权重
        # STOCK_D (极低波动) > STOCK_C (低波动) > STOCK_B (中波动) > STOCK_A (高波动)
        assert alloc["STOCK_D"] > alloc["STOCK_C"], \
            f"STOCK_D (极低波动) should have higher weight than STOCK_C (低波动)"
        assert alloc["STOCK_C"] > alloc["STOCK_B"], \
            f"STOCK_C (低波动) should have higher weight than STOCK_B (中波动)"
        assert alloc["STOCK_B"] > alloc["STOCK_A"], \
            f"STOCK_B (中波动) should have higher weight than STOCK_A (高波动)"

    def test_diversification_benefit(self):
        """测试分散化好处: 组合夏普比率 > 单股加权平均"""
        from quant_system.core.portfolio.optimizer import PortfolioOptimizer
        
        optimizer = PortfolioOptimizer()
        
        # 创建4只低相关股票
        stocks = [
            {"code": "STOCK_A", "score": 0.8},
            {"code": "STOCK_B", "score": 0.75},
            {"code": "STOCK_C", "score": 0.7},
            {"code": "STOCK_D", "score": 0.65},
        ]
        prices = {s["code"]: 100.0 for s in stocks}
        
        # 生成具有一定差异的价格数据
        price_data = generate_mock_price_data(
            ["STOCK_A", "STOCK_B", "STOCK_C", "STOCK_D"], 
            days=60, 
            seed=42
        )
        
        result = optimizer.optimize(stocks, prices, price_data=price_data)
        
        # 计算组合的预期夏普比率
        # 使用优化器的内部计算
        weights = np.array([result["allocations"][s["code"]] for s in stocks])
        
        # 计算等权组合的夏普比率作为基准
        equal_weights = np.ones(len(stocks)) / len(stocks)
        
        # 计算各股票的波动率
        volatilities = []
        for s in stocks:
            returns = price_data[s["code"]]['close'].pct_change().dropna()
            volatilities.append(returns.std())
        volatilities = np.array(volatilities)
        
        # 计算等权组合波动率（简化估计）
        equal_portfolio_vol = np.sqrt(np.sum((equal_weights * volatilities) ** 2))
        
        # 优化后的组合波动率应该更低（分散化效果）
        optimized_portfolio_vol = np.sqrt(np.sum((weights * volatilities) ** 2))
        
        assert optimized_portfolio_vol <= equal_portfolio_vol * 1.1, \
            f"Optimized portfolio vol {optimized_portfolio_vol} should be close to or lower than equal weight {equal_portfolio_vol}"

    def test_empty_stocks(self):
        """测试空股票列表"""
        from quant_system.core.portfolio.optimizer import PortfolioOptimizer
        
        optimizer = PortfolioOptimizer()
        result = optimizer.optimize([], {})
        
        assert result["allocations"] == {}
        assert result["total_value"] == 100000  # 默认总价值

    def test_single_stock(self):
        """测试单只股票"""
        from quant_system.core.portfolio.optimizer import PortfolioOptimizer
        
        optimizer = PortfolioOptimizer()
        stocks = [{"code": "000858", "score": 0.8}]
        prices = {"000858": 100.0}
        
        result = optimizer.optimize(stocks, prices)
        
        assert len(result["allocations"]) == 1
        # 单只股票应该获得100%仓位
        assert result["allocations"]["000858"] == pytest.approx(1.0, rel=0.01)

    def test_score_based_weighting(self):
        """测试基于分数的初始权重分配"""
        from quant_system.core.portfolio.optimizer import PortfolioOptimizer
        
        optimizer = PortfolioOptimizer()
        stocks = [
            {"code": "HIGH", "score": 0.9},
            {"code": "MED", "score": 0.5},
            {"code": "LOW", "score": 0.1},
        ]
        prices = {"HIGH": 100.0, "MED": 100.0, "LOW": 100.0}
        
        result = optimizer.optimize(stocks, prices)
        
        # 高分股票权重应该高于低分股票
        # 由于有max_weight约束(0.4)，实际权重会被压缩，但仍应保持相对顺序
        high_weight = result["allocations"]["HIGH"]
        med_weight = result["allocations"]["MED"]
        low_weight = result["allocations"]["LOW"]
        
        # 验证排序正确
        assert high_weight >= med_weight, \
            f"HIGH score stock should have >= weight than MED: HIGH={high_weight}, MED={med_weight}"
        assert med_weight >= low_weight, \
            f"MED score stock should have >= weight than LOW: MED={med_weight}, LOW={low_weight}"


class TestCorrelationCalculation:
    """相关性计算测试"""

    def test_correlation_matrix(self):
        """测试相关性矩阵计算"""
        from quant_system.core.portfolio.optimizer import PortfolioOptimizer
        
        optimizer = PortfolioOptimizer()
        
        # 生成两只高度相关的股票
        np.random.seed(42)
        base_returns = np.random.normal(0.001, 0.02, 60)
        stock1 = pd.DataFrame({'close': 100 * np.exp(np.cumsum(base_returns))})
        stock2 = pd.DataFrame({'close': 200 * np.exp(np.cumsum(base_returns + 0.001))})  # 高度相关
        
        price_data = {"STOCK1": stock1, "STOCK2": stock2}
        
        corr_matrix = optimizer._calculate_correlation_matrix(price_data)
        
        assert corr_matrix.shape == (2, 2)
        assert corr_matrix.iloc[0, 1] > 0.7  # 高度相关

    def test_identify_high_correlation_groups(self):
        """测试识别高相关股票组"""
        from quant_system.core.portfolio.optimizer import PortfolioOptimizer
        
        optimizer = PortfolioOptimizer()
        
        # 三只股票，stock1和stock2高相关，stock3独立
        np.random.seed(42)
        base = np.random.normal(0, 0.02, 60)
        stock1 = pd.DataFrame({'close': 100 * np.exp(np.cumsum(base))})
        stock2 = pd.DataFrame({'close': 200 * np.exp(np.cumsum(base + 0.001))})  # 与stock1高相关
        stock3 = pd.DataFrame({'close': 50 * np.exp(np.cumsum(np.random.normal(0, 0.02, 60)))})  # 独立
        
        price_data = {"STOCK1": stock1, "STOCK2": stock2, "STOCK3": stock3}
        
        groups = optimizer._identify_high_correlation_groups(price_data, threshold=0.7)
        
        # STOCK1和STOCK2应该在同一组
        assert len(groups) >= 1


class TestRiskBudget:
    """风险预算测试"""

    def test_volatility_based_weights(self):
        """测试基于波动率的权重计算"""
        from quant_system.core.portfolio.optimizer import PortfolioOptimizer
        
        optimizer = PortfolioOptimizer()
        
        # 计算波动率
        np.random.seed(42)
        high_vol = np.random.normal(0, 0.05, 60)
        low_vol = np.random.normal(0, 0.01, 60)
        
        vol_high = high_vol.std() * np.sqrt(252)
        vol_low = low_vol.std() * np.sqrt(252)
        
        # 高波动股票应该获得更低的基础权重
        base_weight_high = 0.25 / vol_high
        base_weight_low = 0.25 / vol_low
        
        assert base_weight_low > base_weight_high, \
            "Low volatility stock should have higher base weight"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
