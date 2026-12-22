# -*- coding: utf-8 -*-
"""
🐍 量化交易入门体验 (demo_beginner.py)
=========================================
"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import random
import math
from datetime import datetime, timedelta

# ──────────────────────────────────────────────
# Step 1: 合成模拟市场数据（不需要真实数据）
# ──────────────────────────────────────────────
def generate_mock_data(code, days=120):
    """生成模拟股票数据：日期/开盘/最高/最低/收盘/成交量"""
    base_price = random.uniform(10, 300)
    dates, opens, highs, lows, closes, volumes = [], [], [], [], [], []
    
    price = base_price
    for i in range(days):
        date = datetime(2024, 1, 1) + timedelta(days=i)
        # 模拟随机涨跌 + 轻微趋势
        change = random.gauss(0.001, 0.02)
        trend = 0.0003 if i > days // 2 else -0.0001
        price *= (1 + change + trend)
        price = max(price, 1.0)  # 防止价格为负
        
        daily_vol = random.uniform(0.5, 1.5) * base_price * 0.01
        open_ = price * (1 + random.gauss(0, 0.005))
        high_ = max(open_, price) * (1 + abs(random.gauss(0, 0.01)))
        low_ = min(open_, price) * (1 - abs(random.gauss(0, 0.01)))
        close_ = price
        vol = daily_vol * random.uniform(0.5, 2.0)
        
        dates.append(date.strftime('%Y-%m-%d'))
        opens.append(round(open_, 2))
        highs.append(round(high_, 2))
        lows.append(round(low_, 2))
        closes.append(round(close_, 2))
        volumes.append(int(vol))
    
    return {
        'date': dates, 'open': opens, 'high': highs,
        'low': lows, 'close': closes, 'volume': volumes
    }

# ──────────────────────────────────────────────
# Step 2: 简化选股评分（基于动量/波动率）
# ──────────────────────────────────────────────
def calc_momentum(closes):
    """计算动量：近期涨幅"""
    if len(closes) < 20:
        return 0
    return (closes[-1] - closes[-20]) / closes[-20] * 100

def calc_volatility(closes):
    """计算波动率：收益率标准差"""
    if len(closes) < 20:
        return 0
    returns = [(closes[i] - closes[i-1]) / closes[i-1] for i in range(1, len(closes))]
    mean = sum(returns) / len(returns)
    var = sum((r - mean) ** 2 for r in returns) / len(returns)
    return math.sqrt(var) * 100

def score_stock(data):
    """综合评分：动量得分 - 波动率惩罚"""
    closes = data['close']
    mom = calc_momentum(closes)
    vol = calc_volatility(closes)
    # 动量越高越好，波动率越低越好
    score = mom * 2 - vol * 5 + random.uniform(0, 10)
    return round(score, 1)

def select_stocks(stock_pool, top_n=3):
    """对股票池评分并排序"""
    results = []
    for code in stock_pool:
        data = generate_mock_data(code)
        score = score_stock(data)
        results.append((code, score, data))
    
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_n], results

# ──────────────────────────────────────────────
# Step 3: 简化回测（移动平均线策略）
# ──────────────────────────────────────────────
def simple_backtest(data, short_ma=5, long_ma=20):
    """移动平均线策略回测：MA5上穿MA20买，下穿卖"""
    closes = data['close']
    if len(closes) < long_ma + 5:
        return None
    
    # 计算均线
    def ma(n, idx):
        start = max(0, idx - n + 1)
        return sum(closes[start:idx+1]) / min(n, idx + 1)
    
    cash = 100_000.0
    position = 0.0
    trades = 0
    peak = cash
    max_dd = 0.0
    
    buy_price = 0
    for i in range(long_ma, len(closes)):
        ma5 = ma(short_ma, i)
        ma20 = ma(long_ma, i)
        prev_ma5 = ma(short_ma, i - 1)
        prev_ma20 = ma(long_ma, i - 1)
        
        price = closes[i]
        
        # 金叉买入
        if prev_ma5 <= prev_ma20 and ma5 > ma20 and position == 0:
            shares = cash // price
            if shares > 0:
                cash -= shares * price
                position = shares
                buy_price = price
                trades += 1
        
        # 死叉卖出
        elif prev_ma5 >= prev_ma20 and ma5 < ma20 and position > 0:
            cash += position * price
            position = 0.0
            trades += 1
        
        # 更新最大回撤
        portfolio_value = cash + position * price
        if portfolio_value > peak:
            peak = portfolio_value
        dd = (peak - portfolio_value) / peak * 100
        if dd > max_dd:
            max_dd = dd
    
    # 按最后收盘价计算最终价值
    final_price = closes[-1]
    final_value = cash + position * final_price
    total_return = (final_value - 100_000) / 100_000 * 100
    
    # 年化收益（假设120天 ≈ 4个月）
    ann_return = total_return * (365 / 120)
    
    # 夏普比率估算
    returns_list = [(closes[i] - closes[i-1]) / closes[i-1] for i in range(1, len(closes))]
    if len(returns_list) > 1:
        mean_r = sum(returns_list) / len(returns_list)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in returns_list) / len(returns_list))
        sharpe = (ann_return / 100) / max(std_r, 0.001) if std_r > 0 else 0
    else:
        sharpe = 0
    
    return {
        'total_return': round(total_return, 2),
        'sharpe_ratio': round(sharpe, 2),
        'max_drawdown': round(max_dd, 2),
        'total_trades': trades,
        'final_value': round(final_value, 2)
    }

# ──────────────────────────────────────────────
# 🚀 主程序：30秒体验
# ──────────────────────────────────────────────
def main():
    print("\n🐍 量化交易入门体验")
    print("═" * 44)
    print("  无需配置！无需真实数据！直接体验！")
    print("═" * 44 + "\n")
    
    # 模拟股票池
    stock_names = ['贵州茅台', '宁德时代', '招商银行', '中国平安', '比亚迪',
                   '五粮液', '中信证券', '东方财富', '恒瑞医药', '海康威视']
    stock_codes = ['600519', '300750', '600036', '601318', '002594',
                    '000858', '600030', '300059', '600276', '002415']
    
    print("📡 正在生成模拟市场数据...")
    all_stocks = select_stocks(stock_codes, top_n=10)
    top3, all_ranked = all_stocks
    
    print(f"\n📊 选股完成！Top 10 评分结果:")
    print("-" * 36)
    medals = ['🥇', '🥈', '🥉']
    for i, (code, score, _) in enumerate(all_ranked):
        name = stock_names[stock_codes.index(code)]
        medal = medals[i] if i < 3 else f"  {i+1}."
        print(f"  {medal} {name}({code})  综合评分: {score}")
    
    print(f"\n🔝 选中 Top 3 进行回测:")
    print("-" * 36)
    for i, (code, score, data) in enumerate(top3):
        name = stock_names[stock_codes.index(code)]
        result = simple_backtest(data)
        
        print(f"\n  {i+1}. {name}({code}) - MA策略回测")
        if result:
            print(f"     总收益率: {result['total_return']:+.2f}%")
            print(f"     夏普比率: {result['sharpe_ratio']:.2f}")
            print(f"     最大回撤: {result['max_drawdown']:.2f}%")
            print(f"     交易次数: {result['total_trades']}次")
    
    # 汇总
    all_returns = [simple_backtest(d)['total_return'] for _, _, d in top3]
    avg_return = sum(all_returns) / len(all_returns)
    best = max(all_returns)
    
    print(f"\n{'='*44}")
    print(f"  📈 组合平均收益率: {avg_return:+.2f}%")
    print(f"  🏆 最佳单只收益:   {best:+.2f}%")
    print(f"{'='*44}")
    print(f"\n✅ 恭喜！这是你的第一个量化策略回测！")
    print(f"\n📚 下一步学习:")
    print(f"   1. 阅读 QUICKSTART.md → 5分钟上手指南")
    print(f"   2. 运行 00_minimal_example.py → 真实数据回测")
    print(f"   3. 阅读 TUTORIAL.md → 完整小白教程\n")

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"❌ 运行出错: {e}")
        print("💡 如有问题，参考 TROUBLESHOOTING.md")
        import traceback
        traceback.print_exc()
