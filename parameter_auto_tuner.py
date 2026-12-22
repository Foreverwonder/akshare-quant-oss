"""
策略参数自动调优模块
支持多种优化算法和参数敏感性分析
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass, field
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import itertools
import random
import json
import os
import numpy as np
import pandas as pd
from functools import partial
import time

# 尝试导入scipy用于贝叶斯优化
_bayesian_available = False
try:
    from scipy.optimize import differential_evolution, dual_annealing
    _bayesian_available = True
except ImportError:
    pass


@dataclass
class OptimizationResult:
    """优化结果"""
    best_params: Dict[str, Any]
    best_score: float
    all_results: List[Dict]
    optimization_time: float
    method: str
    iterations: int
    convergence_history: List[float] = field(default_factory=list)


@dataclass
class ParameterSpace:
    """参数空间定义"""
    name: str
    param_type: str  # 'int', 'float', 'choice'
    min_value: float = None
    max_value: float = None
    step: float = None
    choices: List[Any] = None
    log_scale: bool = False  # 对数刻度


@dataclass
class TuningConfig:
    """调优配置"""
    max_iterations: int = 100
    population_size: int = 20
    mutation_rate: float = 0.1
    crossover_rate: float = 0.7
    elite_ratio: float = 0.2
    convergence_threshold: float = 0.01
    n_jobs: int = 1
    random_seed: int = 42


class GeneticOptimizer:
    """遗传算法优化器"""

    def __init__(self, param_spaces: Dict[str, ParameterSpace], config: TuningConfig = None):
        self.param_spaces = param_spaces
        self.config = config or TuningConfig()
        random.seed(self.config.random_seed)
        np.random.seed(self.config.random_seed)

    def _generate_random_chromosome(self) -> Dict[str, Any]:
        """生成随机染色体"""
        chromosome = {}
        for name, space in self.param_spaces.items():
            if space.param_type == 'int':
                if space.log_scale:
                    value = np.random.uniform(np.log10(space.min_value), np.log10(space.max_value))
                    chromosome[name] = int(round(10 ** value))
                else:
                    chromosome[name] = random.randint(int(space.min_value), int(space.max_value))
            elif space.param_type == 'float':
                if space.log_scale:
                    value = np.random.uniform(np.log10(space.min_value), np.log10(space.max_value))
                    chromosome[name] = 10 ** value
                else:
                    chromosome[name] = random.uniform(space.min_value, space.max_value)
            elif space.param_type == 'choice':
                chromosome[name] = random.choice(space.choices)
        return chromosome

    def _crossover(self, parent1: Dict, parent2: Dict) -> Tuple[Dict, Dict]:
        """交叉操作"""
        if random.random() > self.config.crossover_rate:
            return parent1.copy(), parent2.copy()

        child1, child2 = {}, {}
        for key in parent1.keys():
            if random.random() < 0.5:
                child1[key] = parent1[key]
                child2[key] = parent2[key]
            else:
                child1[key] = parent2[key]
                child2[key] = parent1[key]
        return child1, child2

    def _mutate(self, chromosome: Dict) -> Dict:
        """变异操作"""
        mutated = chromosome.copy()
        for name, space in self.param_spaces.items():
            if random.random() < self.config.mutation_rate:
                if space.param_type == 'int':
                    step = max(1, int((space.max_value - space.min_value) * 0.1))
                    delta = random.randint(-step, step)
                    if space.log_scale:
                        current = np.log10(mutated[name])
                        mutated[name] = int(round(10 ** (current + delta * 0.1)))
                    else:
                        mutated[name] = max(space.min_value, min(space.max_value, mutated[name] + delta))
                elif space.param_type == 'float':
                    delta = (space.max_value - space.min_value) * 0.1 * random.choice([-1, 1])
                    if space.log_scale:
                        current = np.log10(mutated[name])
                        mutated[name] = 10 ** (current + delta * 0.1)
                    else:
                        mutated[name] = max(space.min_value, min(space.max_value, mutated[name] + delta))
                elif space.param_type == 'choice':
                    mutated[name] = random.choice(space.choices)
        return mutated

    def _selection(self, population: List[Tuple[Dict, float]]) -> List[Dict]:
        """选择操作（精英保留+锦标赛）"""
        # 精英保留
        sorted_pop = sorted(population, key=lambda x: x[1], reverse=True)
        elite_count = max(1, int(len(population) * self.config.elite_ratio))
        elite = [x[0] for x in sorted_pop[:elite_count]]

        # 锦标赛选择
        remaining = [x[0] for x in sorted_pop[elite_count:]]
        while len(elite) < len(population):
            tournament_size = 3
            contestants = random.sample(remaining, min(tournament_size, len(remaining)))
            winner = max(contestants, key=lambda x: next((s for p, s in population if p is x), 0))
            elite.append(winner)
            if winner in remaining:
                remaining.remove(winner)

        return elite[:len(population)]

    def optimize(
        self,
        objective_func: Callable,
        maximize: bool = True
    ) -> OptimizationResult:
        """运行遗传算法优化"""
        start_time = time.time()
        all_results = []
        convergence_history = []

        # 初始化种群
        population = [self._generate_random_chromosome() for _ in range(self.config.population_size)]
        scores = [objective_func(chrom) for chrom in population]

        best_idx = np.argmax(scores) if maximize else np.argmin(scores)
        best_chromosome = population[best_idx]
        best_score = scores[best_idx]

        iteration = 0
        while iteration < self.config.max_iterations:
            # 评估
            population_with_scores = list(zip(population, scores))
            all_results.extend([{'params': p, 'score': s} for p, s in population_with_scores])

            # 记录收敛历史
            convergence_history.append(best_score)

            # 选择
            selected = self._selection(population_with_scores)

            # 生成新一代
            new_population = []
            while len(new_population) < self.config.population_size:
                p1, p2 = random.sample(selected, 2)
                c1, c2 = self._crossover(p1, p2)
                c1 = self._mutate(c1)
                c2 = self._mutate(c2)
                new_population.extend([c1, c2])

            population = new_population[:self.config.population_size]
            scores = [objective_func(chrom) for chrom in population]

            # 更新最优
            current_best_idx = np.argmax(scores) if maximize else np.argmin(scores)
            if (maximize and scores[current_best_idx] > best_score) or \
               (not maximize and scores[current_best_idx] < best_score):
                best_chromosome = population[current_best_idx]
                best_score = scores[current_best_idx]

            iteration += 1

            # 检查收敛
            if len(convergence_history) > 10:
                recent = convergence_history[-10:]
                if max(recent) - min(recent) < self.config.convergence_threshold:
                    break

        return OptimizationResult(
            best_params=best_chromosome,
            best_score=best_score,
            all_results=all_results,
            optimization_time=time.time() - start_time,
            method='genetic',
            iterations=iteration,
            convergence_history=convergence_history
        )


class GridSearchOptimizer:
    """网格搜索优化器"""

    def __init__(self, param_spaces: Dict[str, ParameterSpace]):
        self.param_spaces = param_spaces

    def _generate_grid(self) -> List[Dict]:
        """生成参数网格"""
        grids = []
        for name, space in self.param_spaces.items():
            if space.param_type == 'int':
                if space.log_scale:
                    values = np.logspace(
                        np.log10(space.min_value),
                        np.log10(space.max_value),
                        num=int((space.max_value - space.min_value) / space.step) if space.step else 10
                    )
                    grids.append([int(round(v)) for v in values])
                else:
                    grids.append(range(int(space.min_value), int(space.max_value) + 1, int(space.step or 1)))
            elif space.param_type == 'float':
                if space.log_scale:
                    grids.append(np.logspace(
                        np.log10(space.min_value),
                        np.log10(space.max_value),
                        num=int((space.max_value - space.min_value) / space.step) if space.step else 10
                    ))
                else:
                    grids.append(np.arange(space.min_value, space.max_value + 0.001, space.step or 0.1))
            elif space.param_type == 'choice':
                grids.append(space.choices)

        return [dict(zip(self.param_spaces.keys(), combination))
                for combination in itertools.product(*grids)]

    def optimize(
        self,
        objective_func: Callable,
        maximize: bool = True,
        n_jobs: int = 1
    ) -> OptimizationResult:
        """运行网格搜索"""
        start_time = time.time()
        grid = self._generate_grid()

        all_results = []
        best_params = None
        best_score = float('-inf') if maximize else float('inf')

        if n_jobs > 1:
            with ThreadPoolExecutor(max_workers=n_jobs) as executor:
                futures = {executor.submit(objective_func, params): params for params in grid}
                for future in as_completed(futures):
                    params = futures[future]
                    try:
                        score = future.result()
                        all_results.append({'params': params, 'score': score})
                        if (maximize and score > best_score) or (not maximize and score < best_score):
                            best_score = score
                            best_params = params
                    except Exception:
                        pass
        else:
            for params in grid:
                try:
                    score = objective_func(params)
                    all_results.append({'params': params, 'score': score})
                    if (maximize and score > best_score) or (not maximize and score < best_score):
                        best_score = score
                        best_params = params
                except Exception:
                    pass

        return OptimizationResult(
            best_params=best_params,
            best_score=best_score,
            all_results=all_results,
            optimization_time=time.time() - start_time,
            method='grid_search',
            iterations=len(grid)
        )


class BayesianOptimizer:
    """贝叶斯优化器（使用scipy的dual_annealing）"""

    def __init__(self, param_spaces: Dict[str, ParameterSpace], config: TuningConfig = None):
        self.param_spaces = param_spaces
        self.config = config or TuningConfig()

    def _params_to_bounds(self) -> List[Tuple[float, float]]:
        """转换参数空间为边界"""
        bounds = []
        for name, space in self.param_spaces.items():
            if space.param_type == 'int':
                bounds.append((space.min_value, space.max_value))
            elif space.param_type == 'float':
                bounds.append((space.min_value, space.max_value))
            else:
                # 对于choice类型，使用索引
                bounds.append((0, len(space.choices) - 1))
        return bounds

    def _bounds_to_params(self, bounds: np.ndarray) -> Dict[str, Any]:
        """转换边界值回参数"""
        params = {}
        for i, (name, space) in enumerate(self.param_spaces.items()):
            if space.param_type == 'int':
                params[name] = int(round(bounds[i]))
            elif space.param_type == 'float':
                params[name] = float(bounds[i])
            elif space.param_type == 'choice':
                idx = int(round(bounds[i]))
                idx = max(0, min(idx, len(space.choices) - 1))
                params[name] = space.choices[idx]
        return params

    def optimize(
        self,
        objective_func: Callable,
        maximize: bool = True
    ) -> OptimizationResult:
        """运行贝叶斯优化（使用模拟退火）"""
        start_time = time.time()
        bounds = self._bounds_to_bounds()

        # 定义包装函数
        def wrapped_func(x):
            params = self._bounds_to_params(x)
            result = objective_func(params)
            return -result if maximize else result

        result = dual_annealing(
            wrapped_func,
            bounds,
            maxiter=self.config.max_iterations,
            seed=self.config.random_seed
        )

        best_params = self._bounds_to_params(result.x)
        best_score = -result.fun if maximize else result.fun

        return OptimizationResult(
            best_params=best_params,
            best_score=best_score,
            all_results=[{'params': best_params, 'score': best_score}],
            optimization_time=time.time() - start_time,
            method='bayesian',
            iterations=result.nit
        )


class ParameterAutoTuner:
    """
    参数自动调优器

    支持多种优化方法：
    - genetic: 遗传算法
    - grid_search: 网格搜索
    - bayesian: 贝叶斯优化
    - random_search: 随机搜索
    """

    def __init__(self, strategy_class, param_spaces: Dict[str, ParameterSpace]):
        self.strategy_class = strategy_class
        self.param_spaces = param_spaces

    def create_objective_function(
        self,
        backtest_func: Callable,
        codes: List[str],
        metric: str = 'total_return'
    ) -> Callable:
        """创建目标函数"""
        def objective(params: Dict) -> float:
            try:
                # 创建策略实例
                strategy = self.strategy_class(**params)

                # 运行回测
                result = backtest_func(strategy, codes)

                # 根据metric返回对应指标
                if metric == 'total_return':
                    return result.total_return
                elif metric == 'sharpe_ratio':
                    return result.sharpe_ratio
                elif metric == 'calmar_ratio':
                    return getattr(result, 'calmar_ratio', 0)
                elif metric == 'score':
                    # 综合评分
                    return (
                        result.total_return * 0.4 +
                        result.sharpe_ratio * 10 * 0.3 +
                        (100 - result.max_drawdown) * 0.2 +
                        min(result.trade_count / 20, 1) * 100 * 0.1
                    )
                else:
                    return result.total_return
            except Exception:
                return float('-inf')

        return objective

    def tune(
        self,
        backtest_func: Callable,
        codes: List[str],
        method: str = 'genetic',
        metric: str = 'score',
        config: TuningConfig = None,
        maximize: bool = True
    ) -> OptimizationResult:
        """
        运行参数调优

        Args:
            backtest_func: 回测函数，接受(strategy, codes)返回回测结果
            codes: 股票代码列表
            method: 优化方法 ('genetic', 'grid_search', 'bayesian', 'random')
            metric: 评估指标 ('total_return', 'sharpe_ratio', 'score')
            config: 调优配置
            maximize: 是否最大化

        Returns:
            OptimizationResult: 优化结果
        """
        config = config or TuningConfig()
        objective = self.create_objective_function(backtest_func, codes, metric)

        if method == 'genetic':
            optimizer = GeneticOptimizer(self.param_spaces, config)
        elif method == 'grid_search':
            optimizer = GridSearchOptimizer(self.param_spaces)
        elif method == 'bayesian' and _bayesian_available:
            optimizer = BayesianOptimizer(self.param_spaces, config)
        else:
            # 默认使用遗传算法
            optimizer = GeneticOptimizer(self.param_spaces, config)

        return optimizer.optimize(objective, maximize)


class SensitivityAnalyzer:
    """参数敏感性分析器"""

    def __init__(self, param_spaces: Dict[str, ParameterSpace]):
        self.param_spaces = param_spaces

    def analyze(
        self,
        objective_func: Callable,
        best_params: Dict,
        param_name: str,
        range_pct: float = 0.5,
        n_steps: int = 10
    ) -> Dict:
        """
        分析单个参数的敏感性

        Args:
            objective_func: 目标函数
            best_params: 基准参数
            param_name: 要分析的参数名
            range_pct: 参数范围百分比（相对于最优值）
            n_steps: 步数

        Returns:
            敏感性分析结果
        """
        space = self.param_spaces.get(param_name)
        if not space:
            return {}

        # 计算参数范围
        best_value = best_params.get(param_name)
        if best_value is None:
            return {}

        if space.param_type in ('int', 'float'):
            delta = best_value * range_pct
            min_val = max(space.min_value, best_value - delta)
            max_val = min(space.max_value, best_value + delta)

            if space.param_type == 'int':
                values = np.linspace(min_val, max_val, n_steps).astype(int)
            else:
                values = np.linspace(min_val, max_val, n_steps)
        else:
            values = space.choices

        # 评估不同参数值
        scores = []
        for value in values:
            test_params = best_params.copy()
            test_params[param_name] = value
            try:
                score = objective_func(test_params)
                scores.append({'value': value, 'score': score})
            except Exception:
                scores.append({'value': value, 'score': float('-inf')})

        # 计算敏感性指标
        valid_scores = [s['score'] for s in scores if s['score'] != float('-inf')]
        if len(valid_scores) < 2:
            return {'param': param_name, 'sensitivity': 'unknown', 'scores': scores}

        score_range = max(valid_scores) - min(valid_scores)
        score_std = np.std(valid_scores)

        return {
            'param': param_name,
            'best_value': best_value,
            'best_score': best_params.get('_score'),
            'score_range': score_range,
            'score_std': score_std,
            'sensitivity': 'high' if score_std > 5 else ('medium' if score_std > 1 else 'low'),
            'scores': scores
        }

    def analyze_all(
        self,
        objective_func: Callable,
        best_params: Dict,
        range_pct: float = 0.5,
        n_steps: int = 10
    ) -> List[Dict]:
        """分析所有参数的敏感性"""
        results = []
        for param_name in self.param_spaces.keys():
            result = self.analyze(
                objective_func, best_params, param_name,
                range_pct, n_steps
            )
            results.append(result)
        return sorted(results, key=lambda x: x.get('score_std', 0), reverse=True)


def save_optimization_result(result: OptimizationResult, path: str):
    """保存优化结果"""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    data = {
        'best_params': result.best_params,
        'best_score': result.best_score,
        'optimization_time': result.optimization_time,
        'method': result.method,
        'iterations': result.iterations,
        'convergence_history': result.convergence_history,
        'all_results_count': len(result.all_results)
    }

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def demo():
    """演示函数"""
    print("=" * 60)
    print("Parameter Auto-Tuning Demo")
    print("=" * 60)

    from backtests.backtest_engine import BacktestEngine
    from strategy_framework import TrendFollowingStrategy

    # 定义参数空间
    param_spaces = {
        'short_ma': ParameterSpace('short_ma', 'int', 3, 20, 1),
        'long_ma': ParameterSpace('long_ma', 'int', 20, 60, 5),
    }

    # 创建调优器
    tuner = ParameterAutoTuner(TrendFollowingStrategy, param_spaces)

    # 回测函数
    def backtest_func(strategy, codes):
        engine = BacktestEngine(initial_cash=100000)
        return engine.run_backtest(strategy, codes)

    # 运行优化
    print("\n[Genetic Algorithm Optimization]")
    result = tuner.tune(
        backtest_func,
        codes=['600519'],
        method='genetic',
        metric='score',
        config=TuningConfig(max_iterations=20, population_size=10)
    )

    print(f"  Best params: {result.best_params}")
    print(f"  Best score: {result.best_score:.2f}")
    print(f"  Time: {result.optimization_time:.2f}s")
    print(f"  Iterations: {result.iterations}")


if __name__ == '__main__':
    demo()