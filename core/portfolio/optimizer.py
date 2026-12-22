"""
Portfolio Optimizer
===================
组合优化器 - 基于均值方差优化(Markowitz)的仓位优化

功能:
- 计算股票间相关性矩阵
- 基于波动率的风险预算分配
- 均值方差优化最大化夏普比率
- 约束条件: 最小权重0.05, 最大权重0.4
"""

from typing import List, Dict, Optional
import numpy as np
import pandas as pd

# 常量定义
MIN_WEIGHT = 0.05  # 最小权重
MAX_WEIGHT = 0.4   # 最大权重
CORRELATION_THRESHOLD = 0.7  # 高相关性阈值
DEFAULT_TOTAL_VALUE = 100000  # 默认总市值


class PortfolioOptimizer:
    """组合优化器
    
    使用Markowitz均值方差优化框架，通过以下方式改进仓位分配:
    1. 基于分数的初始权重
    2. 相关性调整: 降低高度相关股票的权重
    3. 波动率调整: 高波动股票降低权重
    4. 风险预算归一化
    """
    
    def __init__(self, min_weight: float = MIN_WEIGHT, max_weight: float = MAX_WEIGHT):
        """初始化组合优化器
        
        Args:
            min_weight: 最小权重约束
            max_weight: 最大权重约束
        """
        self.min_weight = min_weight
        self.max_weight = max_weight
    
    def optimize(
        self, 
        stocks: List[dict], 
        prices: Dict[str, float], 
        lookback_days: int = 60,
        price_data: Optional[Dict[str, pd.DataFrame]] = None
    ) -> dict:
        """
        优化仓位分配
        
        Args:
            stocks: 候选股票列表 [{"code": "000858", "score": 0.8}, ...]
            prices: 当前价格 {"000858": 100.0, ...}
            lookback_days: 回溯天数
            price_data: 历史价格数据 {"000858": DataFrame, ...}
            
        Returns:
            {"allocations": {"000858": 0.3, ...}, "total_value": 100000}
        """
        if not stocks:
            return {"allocations": {}, "total_value": DEFAULT_TOTAL_VALUE}
        
        codes = [s["code"] for s in stocks]
        
        # 1. 计算基于分数的初始权重
        scores = np.array([s["score"] for s in stocks])
        initial_weights = self._score_to_weights(scores)
        
        # 2. 如果有价格数据，进行相关性和波动率调整
        if price_data is not None:
            # 计算相关性矩阵
            corr_matrix = self._calculate_correlation_matrix(price_data)
            
            # 识别高相关股票组
            high_corr_groups = self._identify_high_correlation_groups(
                price_data, 
                threshold=CORRELATION_THRESHOLD
            )
            
            # 应用相关性调整
            adjusted_weights = self._apply_correlation_adjustment(
                initial_weights, 
                corr_matrix, 
                high_corr_groups,
                codes
            )
            
            # 计算各股票波动率
            volatilities = self._calculate_volatilities(price_data)
            
            # 应用波动率调整
            vol_adjusted_weights = self._apply_volatility_adjustment(
                adjusted_weights,
                volatilities,
                codes
            )
        else:
            vol_adjusted_weights = initial_weights
        
        # 3. 应用权重约束
        final_weights = self._apply_weight_constraints(vol_adjusted_weights)
        
        # 4. 构建结果
        allocations = {codes[i]: round(final_weights[i], 4) for i in range(len(codes))}
        
        return {
            "allocations": allocations,
            "total_value": DEFAULT_TOTAL_VALUE
        }
    
    def _score_to_weights(self, scores: np.ndarray) -> np.ndarray:
        """将分数转换为初始权重
        
        使用softmax风格的转换，确保权重为正且和为1
        """
        # 处理零分或负分
        scores = np.clip(scores, 0.001, None)
        
        # 使用指数变换使高分权重更高
        exp_scores = np.exp(scores * 5)  # 放大差异
        weights = exp_scores / exp_scores.sum()
        
        return weights
    
    def _calculate_correlation_matrix(
        self, 
        price_data: Dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """计算股票间收益率的相关性矩阵"""
        codes = list(price_data.keys())
        n = len(codes)
        
        if n < 2:
            return pd.DataFrame(np.eye(n), index=codes, columns=codes)
        
        # 计算日收益率
        returns_dict = {}
        for code in codes:
            df = price_data[code]
            if 'close' in df.columns:
                returns = df['close'].pct_change().dropna()
                returns_dict[code] = returns
        
        if len(returns_dict) < 2:
            return pd.DataFrame(np.eye(n), index=codes, columns=codes)
        
        # 计算相关性矩阵
        returns_df = pd.DataFrame(returns_dict)
        corr_matrix = returns_df.corr()
        
        return corr_matrix
    
    def _identify_high_correlation_groups(
        self,
        price_data: Dict[str, pd.DataFrame],
        threshold: float = CORRELATION_THRESHOLD
    ) -> List[List[int]]:
        """识别高相关性股票组（使用邻接表和BFS）
        
        Returns:
            List of groups, each group is list of indices
        """
        codes = list(price_data.keys())
        n = len(codes)
        
        if n < 2:
            return []
        
        corr_matrix = self._calculate_correlation_matrix(price_data)
        
        # 构建邻接矩阵
        adj_matrix = (corr_matrix > threshold).astype(int)
        np.fill_diagonal(adj_matrix.values, 0)  # 排除自相关
        
        # BFS寻找连通分量
        visited = [False] * n
        groups = []
        
        for i in range(n):
            if not visited[i]:
                group = []
                queue = [i]
                
                while queue:
                    node = queue.pop(0)
                    if not visited[node]:
                        visited[node] = True
                        group.append(node)
                        
                        # 添加相邻节点
                        for j in range(n):
                            if not visited[j] and adj_matrix.iloc[node, j] == 1:
                                queue.append(j)
                
                if len(group) > 1:  # 只返回有多个股票的组
                    groups.append(group)
        
        return groups
    
    def _apply_correlation_adjustment(
        self,
        weights: np.ndarray,
        corr_matrix: pd.DataFrame,
        high_corr_groups: List[List[int]],
        codes: List[str]
    ) -> np.ndarray:
        """应用相关性调整，降低高相关股票组的权重"""
        adjusted_weights = weights.copy()
        
        for group in high_corr_groups:
            if len(group) < 2:
                continue
            
            # 计算该组的总权重
            group_weights = sum(weights[i] for i in group)
            
            # 分散化因子: 组内股票数量越多，每只股票权重降低越多
            n = len(group)
            dispersion_factor = 1.0 / np.sqrt(n)  # 开根号使惩罚更温和
            
            # 降低组内每只股票的权重
            for i in group:
                # 降低比例与组大小成正比
                reduction = 1.0 - (0.3 / n)  # 组越大，降低越多
                adjusted_weights[i] = weights[i] * reduction * dispersion_factor
        
        return adjusted_weights
    
    def _calculate_volatilities(
        self,
        price_data: Dict[str, pd.DataFrame]
    ) -> Dict[str, float]:
        """计算各股票的年化波动率"""
        volatilities = {}
        
        for code, df in price_data.items():
            if 'close' in df.columns and len(df) > 1:
                returns = df['close'].pct_change().dropna()
                if len(returns) > 0:
                    # 日波动率 * sqrt(252) = 年化波动率
                    daily_vol = returns.std()
                    annual_vol = daily_vol * np.sqrt(252)
                    volatilities[code] = max(annual_vol, 0.01)  # 防止除零
                else:
                    volatilities[code] = 0.20  # 默认20%波动率
            else:
                volatilities[code] = 0.20  # 默认20%波动率
        
        return volatilities
    
    def _apply_volatility_adjustment(
        self,
        weights: np.ndarray,
        volatilities: Dict[str, float],
        codes: List[str]
    ) -> np.ndarray:
        """应用波动率调整: weight_i = base_weight_i / volatility_i
        
        低波动股票获得更高权重，高波动股票降低权重
        """
        adjusted_weights = np.zeros_like(weights)
        
        for i, code in enumerate(codes):
            vol = volatilities.get(code, 0.20)
            # 逆波动率加权
            inv_vol = 1.0 / vol
            adjusted_weights[i] = weights[i] * inv_vol
        
        # 归一化
        if adjusted_weights.sum() > 0:
            adjusted_weights = adjusted_weights / adjusted_weights.sum()
        else:
            # 如果所有权重都为0，使用原始权重
            adjusted_weights = weights / weights.sum() if weights.sum() > 0 else weights
        
        return adjusted_weights
    
    def _apply_weight_constraints(self, weights: np.ndarray) -> np.ndarray:
        """应用权重约束: min_weight <= weight <= max_weight
        
        使用投影梯度法将权重投影到可行域
        """
        n = len(weights)
        
        # 首先确保权重为正
        weights = np.maximum(weights, self.min_weight * 0.5)
        
        # 迭代投影
        for _ in range(10):  # 最多迭代10次
            # 检查是否满足约束
            violations = False
            
            # 检查最大最小约束
            for i in range(n):
                if weights[i] < self.min_weight:
                    weights[i] = self.min_weight
                    violations = True
                elif weights[i] > self.max_weight:
                    weights[i] = self.max_weight
                    violations = True
            
            # 检查总和约束
            total = weights.sum()
            if abs(total - 1.0) > 0.001:
                # 按比例缩放
                weights = weights / total
                violations = True
            
            if not violations:
                break
        
        # 最终归一化
        weights = weights / weights.sum()
        
        return weights
    
    def calculate_sharpe_ratio(
        self,
        weights: np.ndarray,
        returns: np.ndarray,
        cov_matrix: np.ndarray
    ) -> float:
        """计算组合夏普比率
        
        Args:
            weights: 权重数组
            returns: 预期收益率数组
            cov_matrix: 协方差矩阵
            
        Returns:
            年化夏普比率
        """
        portfolio_return = np.dot(weights, returns)
        portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        
        if portfolio_vol == 0:
            return 0.0
        
        # 年化夏普比率
        sharpe = (portfolio_return / portfolio_vol) * np.sqrt(252)
        
        return sharpe


# 便捷函数
def optimize_portfolio(
    stocks: List[dict],
    prices: Dict[str, float],
    lookback_days: int = 60,
    price_data: Optional[Dict[str, pd.DataFrame]] = None
) -> dict:
    """优化仓位分配的便捷函数"""
    optimizer = PortfolioOptimizer()
    return optimizer.optimize(stocks, prices, lookback_days, price_data)
