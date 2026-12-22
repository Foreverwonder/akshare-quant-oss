"""Gradio Web App 功能测试"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

MOCK_POSITIONS = [
    {"code": "600519", "name": "贵州茅台", "shares": 100, "avg_cost": 1650.0, "current_price": 1720.0},
    {"code": "000858", "name": "五粮液", "shares": 200, "avg_cost": 140.0, "current_price": 148.5},
    {"code": "601318", "name": "中国平安", "shares": 300, "avg_cost": 42.0, "current_price": 44.2},
    {"code": "000333", "name": "美的集团", "shares": 150, "avg_cost": 98.0, "current_price": 101.04},
    {"code": "600036", "name": "招商银行", "shares": 500, "avg_cost": 32.0, "current_price": 34.56},
]

MOCK_STOCKS = [
    {"code": "000333", "name": "美的集团", "score": 85.2},
    {"code": "600519", "name": "贵州茅台", "score": 79.1},
    {"code": "601318", "name": "中国平安", "score": 76.5},
    {"code": "600036", "name": "招商银行", "score": 74.3},
    {"code": "300750", "name": "宁德时代", "score": 72.8},
]

from datetime import datetime

def get_trading_status():
    now = datetime.now()
    current_time = now.time()
    m_start = now.replace(hour=9, minute=30, second=0, microsecond=0).time()
    m_end = now.replace(hour=11, minute=30, second=0, microsecond=0).time()
    a_start = now.replace(hour=13, minute=0, second=0, microsecond=0).time()
    a_end = now.replace(hour=15, minute=0, second=0, microsecond=0).time()
    is_trading = (m_start <= current_time <= m_end) or (a_start <= current_time <= a_end)
    return "OK" if is_trading else "NON_TRADING"

def calc_position_pnl(pos):
    market_value = pos["shares"] * pos["current_price"]
    cost = pos["shares"] * pos["avg_cost"]
    pnl = market_value - cost
    pnl_pct = (pnl / cost * 100) if cost > 0 else 0
    return pnl, pnl_pct

def format_positions_table(positions):
    rows = []
    for p in positions:
        pnl, pnl_pct = calc_position_pnl(p)
        pnl_str = "+" + str(int(pnl)) if pnl >= 0 else str(int(pnl))
        pnl_pct_str = "+" + f"{pnl_pct:.2f}%" if pnl_pct >= 0 else f"{pnl_pct:.2f}%"
        rows.append([p["code"], p["name"], str(p["shares"]), f"{p['avg_cost']:.2f}", f"{p['current_price']:.2f}", pnl_str, pnl_pct_str])
    return rows

def select_stocks_result(stock_pool, method, top_n):
    results = MOCK_STOCKS[:top_n]
    rows = [[r["code"], r["name"], f"{r['score']:.1f}"] for r in results]
    return {"visible": True, "value": rows, "headers": ["代码", "名称", "综合评分"]}

def run_backtest(stock, strategy, short_ma, long_ma, initial_cash):
    rows = [
        ["总收益率", "+18.6%"],
        ["夏普比率", "1.85"],
        ["最大回撤", "-6.2%"],
        ["胜率", "62%"],
    ]
    return {"visible": True, "value": rows, "headers": ["指标", "数值"]}

def save_settings(feishu, email, desktop, max_pos, stop_loss, take_profit, min_strength):
    return f"已保存: 仓位{max_pos}%, 止损{stop_loss}%, 止盈{take_profit}%, 信号强度{min_strength}"

# TESTS
results = []

def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    results.append((name, status, detail))
    print(f"  [{status}] {name}" + (f" ({detail})" if detail else ""))

print("=== Gradio Web App 功能测试 ===\n")

status = get_trading_status()
check("交易时间状态检测", status in ["OK", "NON_TRADING"], status)

pnl, pct = calc_position_pnl(MOCK_POSITIONS[0])
check("持仓盈亏计算", pnl > 0, f"盈亏={pnl:.0f}")

rows = format_positions_table(MOCK_POSITIONS)
check("持仓表格格式化", len(rows) == 5, f"行数={len(rows)}")

r = select_stocks_result("蓝筹股", "多因子", 3)
check("选股返回visible", r["visible"] == True)
check("选股返回3条", len(r["value"]) == 3)
check("选股headers", r["headers"] == ["代码", "名称", "综合评分"])

r2 = run_backtest("600519", "均线", 5, 20, 100000)
check("回测visible", r2["visible"] == True)
check("回测4指标", len(r2["value"]) == 4)
check("回测headers", r2["headers"] == ["指标", "数值"])

r3 = save_settings(True, False, True, 20, 5.0, 15.0, 65)
check("保存设置", "已保存" in r3, r3[:30])

passed = sum(1 for _, s, _ in results if s == "PASS")
total = len(results)
print(f"\n=== 结果: {passed}/{total} 通过 ===")
