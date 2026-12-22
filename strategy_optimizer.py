"""
策略参数优化模块 (Strategy Parameter Optimization)
支持：
1. 网格搜索 (Grid Search)
2. 随机搜索 (Random Search)
3. 遗传算法优化 (Genetic Algorithm)
4. 贝叶斯优化 (Bayesian Optimization)
5. 参数敏感性分析
6. 最优参数保存与加载
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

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

# 尝试导入scipy用于贝叶斯优化
_bayesian_available = False
try:
    from scipy.optimize import differential_evolution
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


class ParameterOptimizer:
    """
    策略参数优化器

    支持多种优化方法:
    - GridSearch: 网格搜索（穷举）
    - RandomSearch: 随机搜索
    - Genetic: 遗传算法
    - Bayesian: 贝叶斯优化（需要scipy）
    """

    def __init__(
        self,
        strategy_func: Callable,
        param_spaces: Dict[str, ParameterSpace],
        maximize: bool = True,
        n_jobs: int = 1
    ):
        """
        初始化优化器

        Args:
            strategy_func: 策略评估函数，接受参数字典，返回评分
            param_spaces: 参数空间定义 {param_name: ParameterSpace}
            maximize: 是否最大化评分
            n_jobs: 并行任务数
        """
        self.strategy_func = strategy_func
        self.param_spaces = param_spaces
        self.maximize = maximize
        self.n_jobs = n_jobs
        self.results: List[Dict] = []

    def _generate_grid(self) -> List[Dict]:
        """生成网格搜索参数组合"""
        grids = []
        keys = list(self.param_spaces.keys())

        for space in self.param_spaces.values():
            if space.param_type == 'choice':
                values = space.choices
            elif space.log_scale:
                log_min = np.log10(space.min_value)
                log_max = np.log10(space.max_value)
                n_steps = int((log_max - log_min) / np.log10(space.step)) + 1
                values = [10 ** (log_min + i * np.log10(space.step)) for i in range(n_steps)]
            else:
                values = np.arange(space.min_value, space.max_value + space.step/2, space.step)
                if space.param_type == 'int':
                    values = [int(v) for v in values]

            grids.append(values)

        combinations = list(itertools.product(*grids))
        return [dict(zip(keys, vals)) for vals in combinations]

    def _generate_random(self, n_iterations: int) -> List[Dict]:
        """生成随机搜索参数组合"""
        results = []
        keys = list(self.param_spaces.keys())

        for _ in range(n_iterations):
            params = {}
            for name, space in self.param_spaces.items():
                if space.param_type == 'choice':
                    params[name] = random.choice(space.choices)
                elif space.param_type == 'int':
                    params[name] = random.randint(int(space.min_value), int(space.max_value))
                else:
                    if space.log_scale:
                        log_val = random.uniform(
                            np.log10(space.min_value),
                            np.log10(space.max_value)
                        )
                        params[name] = 10 ** log_val
                    else:
                        params[name] = random.uniform(space.min_value, space.max_value)

            results.append(params)

        return results

    def _evaluate_params(self, params: Dict) -> Dict:
        """评估一组参数"""
        try:
            score = self.strategy_func(params)
            return {
                'params': params.copy(),
                'score': score,
                'success': True,
                'error': None
            }
        except Exception as e:
            return {
                'params': params.copy(),
                'score': -float('inf') if self.maximize else float('inf'),
                'success': False,
                'error': str(e)
            }

    def grid_search(self) -> OptimizationResult:
        """
        网格搜索

        适用于参数空间较小的情况
        """
        import time
        start_time = time.time()

        param_combinations = self._generate_grid()
        print(f"[GridSearch] Total combinations: {len(param_combinations)}")

        results = []
        if self.n_jobs > 1:
            with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
                futures = [executor.submit(self._evaluate_params, p) for p in param_combinations]
                for future in as_completed(futures):
                    results.append(future.result())
        else:
            for params in param_combinations:
                results.append(self._evaluate_params(params))
                if len(results) % 100 == 0:
                    print(f"  Progress: {len(results)}/{len(param_combinations)}")

        # 排序
        valid_results = [r for r in results if r['success']]
        if self.maximize:
            valid_results.sort(key=lambda x: x['score'], reverse=True)
        else:
            valid_results.sort(key=lambda x: x['score'])

        best = valid_results[0] if valid_results else None
        optimization_time = time.time() - start_time

        self.results = results

        return OptimizationResult(
            best_params=best['params'] if best else {},
            best_score=best['score'] if best else None,
            all_results=results,
            optimization_time=optimization_time,
            method='grid_search',
            iterations=len(param_combinations)
        )

    def random_search(self, n_iterations: int = 100) -> OptimizationResult:
        """
        随机搜索

        适用于参数空间较大的情况
        """
        import time
        start_time = time.time()

        param_combinations = self._generate_random(n_iterations)
        print(f"[RandomSearch] Iterations: {n_iterations}")

        results = []
        if self.n_jobs > 1:
            with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
                futures = [executor.submit(self._evaluate_params, p) for p in param_combinations]
                for i, future in enumerate(as_completed(futures)):
                    results.append(future.result())
                    if (i + 1) % 20 == 0:
                        print(f"  Progress: {i + 1}/{n_iterations}")
        else:
            for i, params in enumerate(param_combinations):
                results.append(self._evaluate_params(params))
                if (i + 1) % 20 == 0:
                    print(f"  Progress: {i + 1}/{n_iterations}")

        # 排序
        valid_results = [r for r in results if r['success']]
        if self.maximize:
            valid_results.sort(key=lambda x: x['score'], reverse=True)
        else:
            valid_results.sort(key=lambda x: x['score'])

        best = valid_results[0] if valid_results else None
        optimization_time = time.time() - start_time

        self.results = results

        return OptimizationResult(
            best_params=best['params'] if best else {},
            best_score=best['score'] if best else None,
            all_results=results,
            optimization_time=optimization_time,
            method='random_search',
            iterations=n_iterations
        )

    def genetic_search(
        self,
        n_generations: int = 50,
        population_size: int = 20,
        mutation_rate: float = 0.1,
        crossover_rate: float = 0.7,
        elite_ratio: float = 0.1,
        verbose: bool = True
    ) -> OptimizationResult:
        """
        遗传算法优化

        适用于参数空间复杂的情况
        """
        import time
        start_time = time.time()

        keys = list(self.param_spaces.keys())
        n_elite = max(1, int(population_size * elite_ratio))

        # 初始化种群
        def random_individual():
            ind = {}
            for name, space in self.param_spaces.items():
                if space.param_type == 'choice':
                    ind[name] = random.choice(space.choices)
                elif space.param_type == 'int':
                    ind[name] = random.randint(int(space.min_value), int(space.max_value))
                else:
                    if space.log_scale:
                        log_val = random.uniform(
                            np.log10(space.min_value),
                            np.log10(space.max_value)
                        )
                        ind[name] = 10 ** log_val
                    else:
                        ind[name] = random.uniform(space.min_value, space.max_value)
            return ind

        def crossover(parent1, parent2):
            child = {}
            for name in keys:
                if random.random() < crossover_rate:
                    child[name] = parent1[name]
                else:
                    child[name] = parent2[name]
            return child

        def mutate(ind):
            mutated = ind.copy()
            for name, space in self.param_spaces.items():
                if random.random() < mutation_rate:
                    if space.param_type == 'choice':
                        mutated[name] = random.choice(space.choices)
                    elif space.param_type == 'int':
                        delta = int((space.max_value - space.min_value) * 0.1)
                        val = int(mutated[name]) + random.randint(-delta, delta)
                        mutated[name] = max(space.min_value, min(space.max_value, val))
                    else:
                        if space.log_scale:
                            log_val = np.log10(mutated[name])
                            log_range = np.log10(space.max_value) - np.log10(space.min_value)
                            log_val += random.uniform(-0.1, 0.1) * log_range
                            mutated[name] = 10 ** max(np.log10(space.min_value),
                                                      min(np.log10(space.max_value), log_val))
                        else:
                            range_val = space.max_value - space.min_value
                            val = mutated[name] + random.uniform(-0.1, 0.1) * range_val
                            mutated[name] = max(space.min_value, min(space.max_value, val))
            return mutated

        # 评估函数
        def evaluate_population(population):
            return [(ind, self._evaluate_params(ind)['score']) for ind in population]

        # 初始化
        population = [random_individual() for _ in range(population_size)]
        best_ever = None
        best_score_ever = -float('inf') if self.maximize else float('inf')

        all_results = []

        for gen in range(n_generations):
            # 评估
            scored = evaluate_population(population)
            scored.sort(key=lambda x: x[1], reverse=self.maximize)

            # 记录
            if self.maximize:
                gen_best = scored[0][1]
                if gen_best > best_score_ever:
                    best_score_ever = gen_best
                    best_ever = scored[0][0].copy()
            else:
                gen_best = scored[0][1]
                if gen_best < best_score_ever:
                    best_score_ever = gen_best
                    best_ever = scored[0][0].copy()

            all_results.append({
                'generation': gen,
                'best_score': best_score_ever,
                'best_params': best_ever.copy() if best_ever else {},
                'avg_score': np.mean([s for _, s in scored])
            })

            if verbose and (gen + 1) % 10 == 0:
                print(f"  Generation {gen + 1}/{n_generations}: "
                      f"Best={best_score_ever:.4f}, Avg={all_results[-1]['avg_score']:.4f}")

            # 选择精英
            elite = [ind for ind, _ in scored[:n_elite]]

            # 生成新一代
            new_population = elite.copy()
            while len(new_population) < population_size:
                # 选择父母
                if self.maximize:
                    parents = random.choices(scored[:population_size//2], k=2, weights=[s for _, s in scored[:population_size//2]])
                else:
                    parents = random.choices(scored[:population_size//2], k=2, weights=[1/s if s > 0 else 1 for _, s in scored[:population_size//2]])

                parent1, parent2 = parents[0][0], parents[1][0]
                child = mutate(crossover(parent1, parent2))
                new_population.append(child)

            population = new_population[:population_size]

        optimization_time = time.time() - start_time

        self.results = all_results

        return OptimizationResult(
            best_params=best_ever or {},
            best_score=best_score_ever,
            all_results=all_results,
            optimization_time=optimization_time,
            method='genetic',
            iterations=n_generations * population_size
        )

    def bayesian_optimize(
        self,
        n_iterations: int = 50,
        n_initial: int = 10
    ) -> OptimizationResult:
        """
        贝叶斯优化（使用scipy的differential_evolution）

        适用于连续参数空间的全局优化
        """
        if not _bayesian_available:
            print("[WARNING] Bayesian optimization requires scipy. Falling back to genetic algorithm.")
            return self.genetic_search(n_generations=n_iterations)

        import time
        start_time = time.time()

        # 定义边界
        bounds = []
        keys = []
        for name, space in self.param_spaces.items():
            if space.param_type == 'float':
                if space.log_scale:
                    bounds.append((np.log10(space.min_value), np.log10(space.max_value)))
                else:
                    bounds.append((space.min_value, space.max_value))
                keys.append(name)

        if not bounds:
            print("[WARNING] No continuous parameters for Bayesian optimization.")
            return self.random_search(n_iterations=n_iterations)

        # 转换函数
        def decode_params(coded):
            params = {}
            for i, name in enumerate(keys):
                space = self.param_spaces[name]
                val = coded[i]
                if space.log_scale:
                    val = 10 ** val
                if space.param_type == 'int':
                    val = int(round(val))
                params[name] = val
            return params

        def objective(coded):
            params = decode_params(coded)
            result = self._evaluate_params(params)
            return -result['score'] if self.maximize else result['score']

        # 执行优化
        result = differential_evolution(objective, bounds, maxiter=n_iterations, seed=42)

        best_params = decode_params(result.x)
        best_score = -result.fun if self.maximize else result.fun

        optimization_time = time.time() - start_time

        return OptimizationResult(
            best_params=best_params,
            best_score=best_score,
            all_results=[{'params': best_params, 'score': best_score}],
            optimization_time=optimization_time,
            method='bayesian',
            iterations=n_iterations
        )

    def sensitivity_analysis(
        self,
        param_name: str,
        n_points: int = 20
    ) -> pd.DataFrame:
        """
        参数敏感性分析

        分析单个参数对评分的影响
        """
        space = self.param_spaces[param_name]
        keys = list(self.param_spaces.keys())

        # 生成参数范围
        if space.param_type == 'choice':
            values = space.choices
        elif space.log_scale:
            log_min = np.log10(space.min_value)
            log_max = np.log10(space.max_value)
            values = np.linspace(log_min, log_max, n_points)
            values = [10 ** v for v in values]
        else:
            values = np.linspace(space.min_value, space.max_value, n_points)
            if space.param_type == 'int':
                values = [int(v) for v in values]

        # 使用中位参数作为基准
        baseline = {}
        for name, sp in self.param_spaces.items():
            if name == param_name:
                continue
            if sp.param_type == 'choice':
                baseline[name] = sp.choices[len(sp.choices)//2]
            elif sp.param_type == 'int':
                baseline[name] = int((sp.min_value + sp.max_value) / 2)
            else:
                if sp.log_scale:
                    baseline[name] = 10 ** ((np.log10(sp.min_value) + np.log10(sp.max_value)) / 2)
                else:
                    baseline[name] = (sp.min_value + sp.max_value) / 2

        # 评估每个值
        results = []
        for val in values:
            params = baseline.copy()
            params[param_name] = val
            result = self._evaluate_params(params)
            results.append({
                param_name: val,
                'score': result['score'],
                'success': result['success']
            })

        df = pd.DataFrame(results)
        return df

    def save_results(self, path: str):
        """保存优化结果"""
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            data = {
                'timestamp': datetime.now().isoformat(),
                'param_spaces': {
                    name: {
                        'name': space.name,
                        'param_type': space.param_type,
                        'min_value': space.min_value,
                        'max_value': space.max_value,
                        'step': space.step,
                        'choices': space.choices,
                        'log_scale': space.log_scale
                    }
                    for name, space in self.param_spaces.items()
                },
                'results': [
                    {
                        'params': r['params'],
                        'score': r['score'],
                        'success': r['success']
                    }
                    for r in self.results
                ]
            }
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[ERROR] Failed to save results: {e}")

    def load_results(self, path: str) -> bool:
        """加载优化结果"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.results = [
                {
                    'params': r['params'],
                    'score': r['score'],
                    'success': r.get('success', True)
                }
                for r in data.get('results', [])
            ]
            return True
        except Exception:
            return False


class WalkForwardValidator:
    """
    walk-forward 验证器

    用于验证策略参数的稳健性
    """

    def __init__(
        self,
        strategy_func: Callable,
        train_window: int = 250,  # 训练窗口（交易日）
        test_window: int = 50,     # 测试窗口
        step: int = 20             # 滚动步长
    ):
        self.strategy_func = strategy_func
        self.train_window = train_window
        self.test_window = test_window
        self.step = step

    def validate(
        self,
        params: Dict,
        data: pd.DataFrame,
        score_col: str = 'return'
    ) -> Dict:
        """
        执行walk-forward验证

        Args:
            params: 策略参数
            data: 历史数据（含收益率列）
            score_col: 收益率列名
        """
        n = len(data)
        if n < self.train_window + self.test_window:
            return {'error': '数据长度不足'}

        results = []
        train_scores = []
        test_scores = []

        start = 0
        fold = 0

        while start + self.train_window + self.test_window <= n:
            train_end = start + self.train_window
            test_end = train_end + self.test_window

            train_data = data.iloc[start:train_end]
            test_data = data.iloc[train_end:test_end]

            # 训练集评估
            train_result = self._evaluate_window(params, train_data, score_col)
            train_score = train_result['score']
            train_scores.append(train_score)

            # 测试集评估
            test_result = self._evaluate_window(params, test_data, score_col)
            test_score = test_result['score']
            test_scores.append(test_score)

            results.append({
                'fold': fold,
                'train_start': start,
                'train_end': train_end,
                'test_start': train_end,
                'test_end': test_end,
                'train_score': train_score,
                'test_score': test_score,
                'train_params': train_result.get('best_params', params),
                'test_params': test_result.get('best_params', params)
            })

            fold += 1
            start += self.step

        # 汇总
        avg_train = np.mean(train_scores) if train_scores else 0
        avg_test = np.mean(test_scores) if test_scores else 0
        std_test = np.std(test_scores) if test_scores else 0

        # 计算稳定性
        positive_folds = sum(1 for s in test_scores if s > 0)
        stability = positive_folds / len(test_scores) if test_scores else 0

        return {
            'train_mean': avg_train,
            'test_mean': avg_test,
            'test_std': std_test,
            'stability': stability,
            'n_folds': fold,
            'results': results,
            'train_scores': train_scores,
            'test_scores': test_scores
        }

    def _evaluate_window(
        self,
        params: Dict,
        data: pd.DataFrame,
        score_col: str
    ) -> Dict:
        """评估单个窗口"""
        try:
            score = self.strategy_func(params, data)
            return {'score': score, 'best_params': params}
        except Exception:
            return {'score': -float('inf'), 'best_params': params}


def demo():
    """演示函数"""
    print("=" * 60)
    print("Strategy Parameter Optimization Demo")
    print("=" * 60)

    # 示例：布林带策略参数优化
    def bollinger_strategy(params: Dict, data: pd.DataFrame = None) -> float:
        """模拟布林带策略评估"""
        period = params.get('period', 20)
        std_dev = params.get('std_dev', 2.0)
        position_size = params.get('position_size', 0.1)

        # 模拟评分（实际应使用真实回测）
        score = (100 - abs(period - 20)) * 0.5 + \
                (10 - abs(std_dev - 2)) * 5 + \
                (50 - abs(position_size - 0.1) * 100)

        # 加上一些随机因素
        score += random.uniform(-5, 5)

        return score

    # 定义参数空间
    param_spaces = {
        'period': ParameterSpace('period', 'int', 10, 50, 5),
        'std_dev': ParameterSpace('std_dev', 'float', 1.5, 3.0, 0.25),
        'position_size': ParameterSpace('position_size', 'float', 0.05, 0.3, 0.05)
    }

    # 创建优化器
    optimizer = ParameterOptimizer(
        strategy_func=bollinger_strategy,
        param_spaces=param_spaces,
        maximize=True,
        n_jobs=1
    )

    print("\n[1] Grid Search")
    result = optimizer.grid_search()
    print(f"  Best params: {result.best_params}")
    print(f"  Best score: {result.best_score:.2f}")
    print(f"  Time: {result.optimization_time:.2f}s")

    print("\n[2] Random Search")
    result = optimizer.random_search(n_iterations=50)
    print(f"  Best params: {result.best_params}")
    print(f"  Best score: {result.best_score:.2f}")
    print(f"  Time: {result.optimization_time:.2f}s")

    print("\n[3] Genetic Algorithm")
    result = optimizer.genetic_search(
        n_generations=30,
        population_size=15,
        verbose=True
    )
    print(f"  Best params: {result.best_params}")
    print(f"  Best score: {result.best_score:.2f}")
    print(f"  Time: {result.optimization_time:.2f}s")

    print("\n[4] Sensitivity Analysis")
    df = optimizer.sensitivity_analysis('period', n_points=10)
    print(df.to_string())

    # 保存结果
    optimizer.save_results('optimization_results.json')
    print("\n[5] Results saved to optimization_results.json")


if __name__ == '__main__':
    demo()