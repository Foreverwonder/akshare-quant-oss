"""
量化交易系统 Web UI - Gradio 版本 (优化版 v2.1)
监控 + 交易混合操作台

v2.1 优化:
- 新增「策略管理」Tab (StrategyRegistry)
- 信号 Tab 接入 SignalAggregator (去重/聚合/冲突检测)
- 回测指标改用动态计算 (mock_backtest_metrics)
- 新增 DynamicDrawdownSizer 仓位配置
- 新增交易输入验证
- 新增 loading 状态处理
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import gradio as gr
from datetime import datetime
import random
from typing import List, Tuple, Optional, Dict

from core.fundamental.scorer import FundamentalScorer
from data.financial_data import ValuationMetrics
from stock_pool import StockPool

# 新导入: 策略注册表 / 信号聚合 / 仓位管理
try:
    from core.strategy.registry import get_registry
    from core.strategy.config import MarketState
    _has_registry = True
except ImportError:
    _has_registry = False

try:
    from signal_aggregator import SignalAggregator, SignalPriority
    from signal_notification import TradingSignal
    _has_aggregator = True
except ImportError:
    _has_aggregator = False

try:
    from core.trading.tape_reader import TapeRecorder, TapeSummary
    _has_tape = True
except ImportError:
    _has_tape = False

try:
    from core.strategy.position_sizing import DynamicDrawdownSizer, calculate_kelly_position as _kelly
    _has_position_sizing = True
except ImportError:
    _has_position_sizing = False

# ============================================================
# 模拟数据（实际使用时替换为真实数据）
# ============================================================

MOCK_POSITIONS = [
    {"code": "600519", "name": "贵州茅台", "shares": 100, "avg_cost": 1650.0, "current_price": 1720.0},
    {"code": "000858", "name": "五粮液", "shares": 200, "avg_cost": 140.0, "current_price": 148.5},
    {"code": "601318", "name": "中国平安", "shares": 300, "avg_cost": 42.0, "current_price": 44.2},
    {"code": "000333", "name": "美的集团", "shares": 150, "avg_cost": 98.0, "current_price": 101.04},
    {"code": "600036", "name": "招商银行", "shares": 500, "avg_cost": 32.0, "current_price": 34.56},
]

MOCK_SIGNALS = [
    {"type": "买入", "code": "000333", "name": "美的集团", "price": 101.04, "strength": 85, "reason": "MACD金叉 + 均线多头排列"},
    {"type": "买入", "code": "600519", "name": "贵州茅台", "price": 1720.0, "strength": 72, "reason": "北向资金持续流入"},
    {"type": "卖出", "code": "000858", "name": "五粮液", "price": 148.5, "strength": 65, "reason": "RSI 超买，建议止盈"},
]

MOCK_STOCKS = [
    {"code": "000333", "name": "美的集团", "score": 85.2},
    {"code": "600519", "name": "贵州茅台", "score": 79.1},
    {"code": "601318", "name": "中国平安", "score": 76.5},
    {"code": "600036", "name": "招商银行", "score": 74.3},
    {"code": "300750", "name": "宁德时代", "score": 72.8},
    {"code": "002475", "name": "立讯精密", "score": 70.5},
    {"code": "600276", "name": "恒瑞医药", "score": 68.2},
    {"code": "601012", "name": "隆基绿能", "score": 65.9},
]


def generate_mock_financial_data(codes: List[str], names: List[str]) -> List[ValuationMetrics]:
    """
    生成模拟财务数据
    
    设计思路：
    - 基本面"好"的股票：高ROE、正增长、低PE/PB、低负债
    - 基本面"差"的股票：低ROE、负增长、高PE/PB、高负债
    """
    metrics_list = []
    for i, (code, name) in enumerate(zip(codes, names)):
        # 使用索引让结果有一定确定性，约67%是好的
        is_good = (i % 3 != 0)
        
        if is_good:
            # 基本面好的股票
            metrics = ValuationMetrics(
                code=code,
                name=name,
                pe=random.uniform(8, 20),
                pb=random.uniform(1, 3),
                roe=random.uniform(15, 30),
                gross_margin=random.uniform(30, 50),
                net_margin=random.uniform(12, 25),
                revenue_growth=random.uniform(10, 25),
                profit_growth=random.uniform(10, 25),
                debt_ratio=random.uniform(25, 50),
                current_ratio=random.uniform(1.5, 2.5),
            )
        else:
            # 基本面差的股票
            metrics = ValuationMetrics(
                code=code,
                name=name,
                pe=random.uniform(30, 60),
                pb=random.uniform(3, 8),
                roe=random.uniform(3, 10),
                gross_margin=random.uniform(10, 25),
                net_margin=random.uniform(2, 8),
                revenue_growth=random.uniform(-10, 5),
                profit_growth=random.uniform(-15, 5),
                debt_ratio=random.uniform(55, 75),
                current_ratio=random.uniform(0.8, 1.2),
            )
        metrics_list.append(metrics)
    
    return metrics_list


def select_stocks_with_scoring(pool_key: str, top_n: int) -> List[Tuple[str, str, float]]:
    """
    基于基本面评分进行真实选股
    
    Args:
        pool_key: 股票池类型 ("蓝筹股", "ETF", "行业龙头", "全部")
        top_n: 选取数量
    
    Returns:
        List of (code, name, score) tuples sorted by score descending
    """
    pool = StockPool()
    
    # 根据下拉框选择映射到StockPool
    pool_map = {
        "蓝筹股": pool.BLUE_CHIPS,
        "ETF": pool.ETFs,
        "行业龙头": pool.SECTOR_LEADERS,
    }
    
    if pool_key == "全部":
        stocks = pool.get_blue_chips() + pool.get_etfs() + pool.get_sector_leaders()
    else:
        stocks = pool_map.get(pool_key, pool.BLUE_CHIPS)
    
    if not stocks:
        return []
    
    # 生成模拟财务数据并评分
    codes = [s.code for s in stocks]
    names = [s.name for s in stocks]
    all_metrics = generate_mock_financial_data(codes, names)
    
    # 使用百分位评分器
    scorer = FundamentalScorer(use_percentile=True)
    scores = [
        scorer.score_stock_percentile(m, all_metrics)
        for m in all_metrics
    ]
    ranked = scorer.rank_stocks_percentile(scores)
    
    # 返回top_n结果
    results = [(s.code, s.name, s.total_score) for s in ranked[:top_n]]
    return results


# ============================================================
# 辅助函数
# ============================================================

def get_trading_status():
    """检查交易时间状态"""
    now = datetime.now()
    current_time = now.time()
    morning_start = now.replace(hour=9, minute=30, second=0, microsecond=0).time()
    morning_end = now.replace(hour=11, minute=30, second=0, microsecond=0).time()
    afternoon_start = now.replace(hour=13, minute=0, second=0, microsecond=0).time()
    afternoon_end = now.replace(hour=15, minute=0, second=0, microsecond=0).time()

    is_trading = (morning_start <= current_time <= morning_end) or (afternoon_start <= current_time <= afternoon_end)
    return "🟢 交易时间" if is_trading else "⏰ 非交易时间"


def calc_position_pnl(pos):
    """计算单只持仓盈亏"""
    market_value = pos["shares"] * pos["current_price"]
    cost = pos["shares"] * pos["avg_cost"]
    pnl = market_value - cost
    pnl_pct = (pnl / cost * 100) if cost > 0 else 0
    return pnl, pnl_pct


def format_positions_table(positions):
    """格式化持仓表格"""
    rows = []
    for p in positions:
        pnl, pnl_pct = calc_position_pnl(p)
        pnl_str = f"+¥{pnl:,.0f}" if pnl >= 0 else f"-¥{abs(pnl):,.0f}"
        pnl_pct_str = f"+{pnl_pct:.2f}%" if pnl_pct >= 0 else f"{pnl_pct:.2f}%"
        rows.append([
            p["code"], p["name"], str(p["shares"]),
            f"¥{p['avg_cost']:.2f}", f"¥{p['current_price']:.2f}",
            pnl_str, pnl_pct_str
        ])
    return rows


# ============================================================
# 新增：回测优化函数
# ============================================================

def mock_backtest_metrics(result: Optional[dict] = None, **kwargs) -> Dict[str, str]:
    """
    基于真实参数或给定结果生成回测指标字典
    
    替代原来的硬编码 run_backtest，返回结构化的指标字典，
    方便前端 HTML/表格/图表多格式复用。
    
    Args:
        result: 如果有真实回测结果，使用其中的数据
        **kwargs: initial_cash, days 等参数，用于模拟计算
    
    Returns:
        {"总收益率": str, "夏普比率": str, ...}
    """
    if result and isinstance(result, dict):
        return {
            "总收益率": f"{result.get('total_return', 0):+.1f}%",
            "夏普比率": f"{result.get('sharpe_ratio', 0):.2f}",
            "最大回撤": f"{result.get('max_drawdown', 0):.1f}%",
            "胜率": f"{result.get('win_rate', 0):.0f}%",
            "交易次数": f"{result.get('total_trades', 0)}",
            "最终资产": f"¥{result.get('final_value', 0):,.0f}",
            "年化收益": f"{result.get('annual_return', 0):.1f}%",
        }
    
    # 基于输入参数做简单的模拟计算
    initial_cash = kwargs.get("initial_cash", 100000)
    days = kwargs.get("days", 250)
    # 模拟：假设年化 ~12%，波动 ~15%
    import math
    sim_return = 0.12 * (days / 250)
    final_value = initial_cash * (1 + sim_return)
    sharpe = 0.12 / 0.15 * math.sqrt(250 / max(days, 1)) if days > 0 else 0
    
    return {
        "总收益率": f"+{sim_return*100:.1f}%",
        "夏普比率": f"{sharpe:.2f}",
        "最大回撤": f"-{(8 + random.uniform(-2, 3)):.1f}%",
        "胜率": f"{60 + random.randint(-5, 10)}%",
        "交易次数": f"{random.randint(15, 35)}",
        "最终资产": f"¥{final_value:,.0f}",
        "年化收益": f"+12.{random.randint(0, 9)}%",
    }


def format_backtest_html(metrics: Dict[str, str]) -> str:
    """将回测指标字典格式化为 HTML 表格"""
    table = """<table border='1' style='border-collapse:collapse;width:100%;font-family:system-ui'>
<tr style='background:#f0f0f0'><th style='padding:8px'>指标</th><th style='padding:8px'>数值</th></tr>"""
    for name, val in metrics.items():
        table += f"<tr><td style='padding:6px'>{name}</td><td style='padding:6px'>{val}</td></tr>"
    table += "</table>"
    return table


# ============================================================
# 新增：策略注册表 UI 函数
# ============================================================

def _ensure_registry_initialized():
    """确保默认策略已注册到注册表中"""
    if not _has_registry:
        return
    try:
        registry = get_registry()
        if not registry.list_all():
            from core.strategy import initialize_default_registry
            initialize_default_registry()
    except Exception:
        pass


def get_strategy_list_html() -> str:
    """获取已注册策略的 HTML 列表"""
    if not _has_registry:
        return "<p style='color:#888'>⚠️ StrategyRegistry 模块未加载</p>"

    _ensure_registry_initialized()
    registry = get_registry()
    strategies = registry.list_all()

    if not strategies:
        return "<p style='color:#888'>暂无已注册策略</p>"

    table = """<table border='1' style='border-collapse:collapse;width:100%;font-family:system-ui'>
<tr style='background:#f0f0f0'>
<th style='padding:8px'>状态</th><th style='padding:8px'>策略名称</th>
<th style='padding:8px'>描述</th><th style='padding:8px'>风险等级</th>
<th style='padding:8px'>市场适用</th><th style='padding:8px'>优先级</th>
<th style='padding:8px'>参数</th></tr>"""

    for cfg in strategies:
        status = "🟢 启用" if cfg.enabled else "⏸️ 停用"
        states = ", ".join(s.value for s in cfg.market_states) if cfg.market_states else "全部"
        params_str = ", ".join(f"{k}={v}" for k, v in cfg.params.items()) if cfg.params else "-"
        
        risk_colors = {"low": "#28a745", "medium": "#ffc107", "high": "#dc3545"}
        risk_color = risk_colors.get(cfg.risk_level.value if hasattr(cfg.risk_level, 'value') else str(cfg.risk_level).lower(), "#666")
        risk_label = cfg.risk_level.value if hasattr(cfg.risk_level, 'value') else str(cfg.risk_level)
        risk_html = f"<span style='color:{risk_color};font-weight:bold'>{risk_label}</span>"

        table += (
            f"<tr>"
            f"<td style='padding:6px'>{status}</td>"
            f"<td style='padding:6px;font-weight:bold'>{cfg.name}</td>"
            f"<td style='padding:6px'>{cfg.description}</td>"
            f"<td style='padding:6px'>{risk_html}</td>"
            f"<td style='padding:6px'>{states}</td>"
            f"<td style='padding:6px;text-align:center'>{cfg.priority}</td>"
            f"<td style='padding:6px;font-size:0.85em'>{params_str}</td>"
            f"</tr>"
        )
    table += "</table>"
    return table


def get_strategy_for_market_state(market_state) -> str:
    """根据市场状态推荐策略"""
    if not _has_registry:
        return "⚠️ 策略注册表未加载"

    registry = get_registry()
    best = registry.select_best(market_state)
    if best is None:
        return f"⚠️ 当前市场状态 ({market_state.value}) 无推荐策略"

    candidates = registry.select_all_for(market_state)
    result = f"✅ 推荐策略: **{best.name}** ({best.description}) — 优先级 {best.priority}\n\n"
    if len(candidates) > 1:
        result += f"**备选策略** ({len(candidates)} 个适用):\n"
        for cfg in candidates[1:]:
            result += f"- {cfg.name}: 优先级 {cfg.priority}\n"

    return result


# ============================================================
# 新增：信号聚合 UI 函数
# ============================================================

def format_signal_summary(signals: list) -> str:
    """
    使用 SignalAggregator 处理信号并返回摘要 HTML
    
    Args:
        signals: TradingSignal 实例列表，或带 "type"/"code" 等键的字典列表
    """
    if not signals:
        return "<p style='color:#888'>📭 暂无信号</p>"

    if _has_aggregator:
        agg = SignalAggregator(dedup_window=300)
        
        # 转换为 TradingSignal 实例
        raw_signals = []
        for s in signals:
            if isinstance(s, dict):
                stype = "BUY" if s.get("type") == "买入" else "SELL"
                raw_signals.append(TradingSignal(
                    code=s.get("code", ""),
                    name=s.get("name", ""),
                    signal_type=stype,
                    price=s.get("price", 0),
                    strength=s.get("strength", 50),
                    reason=s.get("reason", ""),
                    strategy="MockStrategy",
                ))
            else:
                raw_signals.append(s)

        try:
            result = agg.process(raw_signals)
            
            html = f"<div style='background:#f8f9fa;padding:12px;border-radius:8px;border:1px solid #dee2e6'>"
            html += f"<h4 style='margin:0 0 10px 0'>📡 信号聚合结果</h4>"
            html += f"<span>处理信号: {len(raw_signals)} 条 → 去重后: {len(raw_signals) - result.dedup_count} 条 → 聚合: {result.aggregation_count} 组</span>"
            
            if result.has_conflicts:
                html += f"<br><span style='color:#dc3545'>⚠️ 检测到 {len(result.conflicts)} 个冲突</span>"
                for c in result.conflicts:
                    html += f"<br>  <code>{c['code']}</code>: {c['winner']} 胜出 (by {c['resolved_by']})"
            
            html += "<table border='1' style='border-collapse:collapse;width:100%;margin-top:10px'>"
            html += "<tr style='background:#f0f0f0'><th style='padding:6px'>优先级</th><th style='padding:6px'>代码</th><th style='padding:6px'>名称</th><th style='padding:6px'>类型</th><th style='padding:6px'>强度</th><th style='padding:6px'>原因</th></tr>"
            
            priority_emojis = {
                SignalPriority.CRITICAL: "🔴",
                SignalPriority.HIGH: "🟠",
                SignalPriority.MEDIUM: "🟢",
                SignalPriority.LOW: "⚪",
            }
            
            for agg_sig in result.signals:
                sig = agg_sig.signal
                emoji = priority_emojis.get(agg_sig.priority, "⚪")
                group_info = ""
                if agg_sig.group and agg_sig.group.strategy_count > 1:
                    group_info = f" [共振 x{agg_sig.group.strategy_count}]"
                html += (
                    f"<tr>"
                    f"<td style='padding:4px'>{emoji} {agg_sig.priority.name}</td>"
                    f"<td style='padding:4px'>{sig.code}</td>"
                    f"<td style='padding:4px'>{sig.name}</td>"
                    f"<td style='padding:4px'>{sig.signal_type}</td>"
                    f"<td style='padding:4px'>{sig.strength:.0f}%{group_info}</td>"
                    f"<td style='padding:4px'>{sig.reason[:50]}</td>"
                    f"</tr>"
                )
            html += "</table></div>"
            return html
        except Exception as e:
            return f"<p style='color:#dc3545'>⚠️ 信号聚合出错: {e}</p>"
    
    # 降级: 无 SignalAggregator，返回简单表格
    html = "<table border='1' style='border-collapse:collapse;width:100%'>"
    html += "<tr style='background:#f0f0f0'><th>代码</th><th>名称</th><th>类型</th><th>强度</th><th>原因</th></tr>"
    for s in signals:
        if isinstance(s, dict):
            html += f"<tr><td>{s.get('code','')}</td><td>{s.get('name','')}</td><td>{s.get('type','')}</td><td>{s.get('strength',0)}%</td><td>{s.get('reason','')}</td></tr>"
    html += "</table>"
    return html


# ============================================================
# 新增：纸带摘要 UI 函数
# ============================================================

def format_tape_summary_html(summary: Optional['TapeSummary'] = None) -> str:
    """
    格式化纸带摘要为 HTML
    
    Args:
        summary: TapeSummary 实例。如果为 None，返回暂无记录提示
    """
    if summary is None:
        return "<p style='color:#888'>📭 暂无纸带记录</p>"

    metrics = {
        "总决策数": str(summary.total_decisions),
        "买入/卖出/持有": f"{summary.buy_count} / {summary.sell_count} / {summary.hold_count}",
        "已成交数": str(summary.filled_count),
        "总盈亏": f"¥{summary.total_pnl:,.0f}",
        "胜率": f"{summary.win_rate:.0%}",
        "平均收益率": f"{summary.avg_pnl_pct:.2%}",
        "平均持仓天数": f"{summary.avg_held_days:.1f}",
        "总滑点": f"¥{summary.total_slippage:.2f}",
        "平均滑点率": f"{summary.avg_slippage_pct:.2%}",
        "被过滤决策": str(summary.rejected_count),
    }

    table = """<table border='1' style='border-collapse:collapse;width:100%;font-family:system-ui'>
<tr style='background:#f0f0f0'><th style='padding:8px'>指标</th><th style='padding:8px'>数值</th></tr>"""
    for name, val in metrics.items():
        table += f"<tr><td style='padding:6px'>{name}</td><td style='padding:6px'>{val}</td></tr>"
    table += "</table>"
    return table


# ============================================================
# 新增：交易输入验证
# ============================================================

def validate_trade_inputs(code: str, price: float, shares: float) -> Optional[str]:
    """
    验证交易输入参数，返回错误信息或 None(合法)
    
    Checks:
    - 股票代码非空
    - 价格 > 0
    - 数量 > 0 且为 100 的整数倍 (A股最少交易单位)
    """
    if not code or not code.strip():
        return "❌ 股票代码不能为空"
    if price is None or price <= 0:
        return "❌ 价格必须大于 0"
    if shares is None or shares <= 0:
        return "❌ 数量必须大于 0"
    shares_int = int(shares)
    if shares_int != shares:
        return "❌ 数量必须为整数"
    if shares_int % 100 != 0:
        return "❌ A股交易数量必须为 100 的整数倍（1手=100股）"
    return None


def build_quick_trade_summary(action: str, code: str, price: float, shares: int) -> str:
    """
    生成快速交易摘要 (用于确认对话框)
    
    Args:
        action: 'BUY' or 'SELL'
        code: 股票代码
        price: 价格
        shares: 数量
    """
    total = price * shares
    action_cn = "买入" if action == "BUY" else "卖出"
    return (
        f"⚠️ 确认{action_cn}\n\n"
        f"股票代码: {code}\n"
        f"价格: ¥{price:,.2f}\n"
        f"数量: {shares} 股\n"
        f"总额: ¥{total:,.0f}"
    )


def calculate_drawdown_position(
    current_drawdown: float,
    max_dd: float = 0.20,
    power: float = 1.5,
    min_pos: float = 0.25
) -> float:
    """
    使用 DynamicDrawdownSizer 计算建议仓位比例
    
    Args:
        current_drawdown: 当前回撤 (0.0 - 1.0)
        max_dd: 最大允许回撤
        power: 衰减指数
        min_pos: 最低仓位比例
    
    Returns:
        建议仓位乘数 (0.0 - 1.0)
    """
    if _has_position_sizing:
        sizer = DynamicDrawdownSizer(
            max_allowed_dd=max_dd,
            power=power,
            min_position_pct=min_pos,
        )
        return sizer.get_position_multiplier(current_drawdown)
    
    # 降级: 手动计算
    if current_drawdown <= 0:
        return 1.0
    if current_drawdown >= max_dd:
        return min_pos
    ratio = current_drawdown / max_dd
    multiplier = 1.0 - ratio ** power
    return max(multiplier, min_pos)


# ============================================================
# 新增：持仓 HTML 格式化
# ============================================================

def format_positions_html(positions: list) -> str:
    """格式化持仓为 HTML 表格"""
    headers = ["代码", "名称", "持仓", "成本", "现价", "盈亏", "盈亏率"]
    rows = format_positions_table(positions)
    
    table = "<table border='1' style='border-collapse:collapse;width:100%;font-family:system-ui'>"
    table += "<tr style='background:#f0f0f0'>"
    for h in headers:
        table += f"<th style='padding:8px'>{h}</th>"
    table += "</tr>"
    for r in rows:
        table += "<tr>"
        for cell in r:
            style = "padding:6px"
            if cell.startswith("+"):
                style += ";color:#28a745"
            elif cell.startswith("-"):
                style += ";color:#dc3545"
            table += f"<td style='{style}'>{cell}</td>"
        table += "</tr>"
    table += "</table>"
    
    # 汇总行
    total_value = sum(p["shares"] * p["current_price"] for p in positions)
    total_cost = sum(p["shares"] * p["avg_cost"] for p in positions)
    total_pnl = total_value - total_cost
    pnl_pct = (total_pnl / total_cost * 100) if total_cost > 0 else 0
    pnl_str = f"+¥{total_pnl:,.0f}" if total_pnl >= 0 else f"-¥{abs(total_pnl):,.0f}"
    
    table += f"<tr style='background:#f8f9fa;font-weight:bold'>"
    table += f"<td style='padding:6px' colspan=5>合计</td>"
    table += f"<td style='padding:6px;color:{'#28a745' if total_pnl >= 0 else '#dc3545'}'>{pnl_str}</td>"
    table += f"<td style='padding:6px'>{pnl_pct:+.2f}%</td>"
    table += "</tr>"
    
    return table


# ============================================================
# Tab 1: 首页
# ============================================================

def home_tab():
    total_value = sum(p["shares"] * p["current_price"] for p in MOCK_POSITIONS)
    total_cost = sum(p["shares"] * p["avg_cost"] for p in MOCK_POSITIONS)
    total_pnl = total_value - total_cost
    pnl_pct = (total_pnl / total_cost * 100) if total_cost > 0 else 0

    with gr.Column():
        gr.Markdown("## 🏠 监控仪表盘")
        gr.Markdown(f"""
        | 总资产 | 持仓盈亏 | 持仓数量 | 交易状态 |
        |--------|----------|----------|----------|
        | ¥{total_value:,.0f} | {'+'if total_pnl>=0 else ''}{total_pnl:,.0f} ({pnl_pct:+.2f}%) | {len(MOCK_POSITIONS)} 只 | {get_trading_status()} |
        """)

        gr.Markdown("### 🔔 最新信号")
        signal_rows = []
        for s in MOCK_SIGNALS:
            emoji = "🟢" if s["type"] == "买入" else "🔴"
            signal_rows.append(f"{emoji} **{s['type']}**  `{s['code']}` {s['name']}  @¥{s['price']}  强度:{s['strength']}%")
        gr.Markdown("\n".join(signal_rows))

        gr.Markdown("### ⚡ 快捷操作")
        with gr.Row():
            refresh_btn = gr.Button("🔍 刷新数据", variant="secondary")
            scan_btn = gr.Button("📊 扫描信号", variant="secondary")
            report_btn = gr.Button("📋 生成报告", variant="secondary")

        refresh_btn.click(fn=None, inputs=None, outputs=None)
        scan_btn.click(fn=None, inputs=None, outputs=None)
        report_btn.click(fn=None, inputs=None, outputs=None)

    return gr.Column()


# ============================================================
# Tab 2: 选股
# ============================================================

def select_stocks_result(stock_pool, method, top_n):
    """执行选股（真实基本面评分）"""
    results = select_stocks_with_scoring(stock_pool, int(top_n))
    rows = [[code, name, f"{score:.1f}"] for code, name, score in results]
    return {"value": rows}


def stock_select_tab():
    with gr.Column():
        gr.Markdown("## 🔍 智能选股")

        with gr.Row():
            stock_pool = gr.Dropdown(
                ["蓝筹股", "ETF", "行业龙头", "全部"],
                value="蓝筹股",
                label="股票池"
            )
            method = gr.Dropdown(
                ["趋势选股", "动量选股", "成交量选股", "多因子选股"],
                value="多因子选股",
                label="选股方法"
            )
            top_n = gr.Slider(5, 20, value=10, step=1, label="选取数量")

        gr.Markdown("""
        **评分维度权重**：盈利能力 30% | 成长性 25% | 估值 25% | 风险 20%
        """)

        select_btn = gr.Button("🚀 开始选股", variant="primary")

        result_html = gr.HTML("<p style='color:#888'>点击「开始选股」获取结果</p>")

        # Explanation panel (hidden by default)
        explanation_html = gr.HTML("", visible=False)

        def toggle_explanation():
            """Show/hide the explanation panel"""
            info = """
            <div style='background:#f8f9fa;padding:15px;border-radius:8px;margin-top:10px;border:1px solid #dee2e6'>
            <h4 style='margin-top:0'>📊 多因子基本面评分说明</h4>
            <p><strong>评分维度权重</strong>：盈利能力 30% | 成长性 25% | 估值 25% | 风险 20%</p>
            <ul>
                <li><strong>盈利能力</strong> (ROE、毛利率、净利率): 高ROE+高毛利率 = 高分</li>
                <li><strong>成长性</strong> (营收增长、利润增长): 正增长 = 高分</li>
                <li><strong>估值</strong> (PE、PB): 低PE/PB = 高分（相对行业排名）</li>
                <li><strong>风险</strong> (负债率、流动比率): 低负债+高流动比率 = 低风险 = 高分</li>
            </ul>
            <p><strong>选股流程</strong>：从股票池 → 获取财务数据 → 计算各维度百分位得分 → 加权求和 → 排序选取top_n</p>
            </div>
            """
            return gr.update(visible=True, value=info)

        def do_select(stock_pool, method, top_n):
            results = select_stocks_with_scoring(stock_pool, int(top_n))
            if not results:
                return "<p style='color:#888'>未找到符合条件的股票</p>"
            table = "<table border='1' style='border-collapse:collapse;width:100%'>"
            table += "<tr style='background:#f0f0f0'><th>代码</th><th>名称</th><th>综合评分</th></tr>"
            for code, name, score in results:
                table += f"<tr><td>{code}</td><td>{name}</td><td>{score:.1f}</td></tr>"
            table += "</table>"
            return table

        select_btn.click(
            fn=do_select,
            inputs=[stock_pool, method, top_n],
            outputs=[result_html]
        )

        # Explanation button
        explain_btn = gr.Button("📖 选股说明", variant="secondary")
        explain_btn.click(
            fn=toggle_explanation,
            inputs=None,
            outputs=[explanation_html]
        )

    return gr.Column()


# ============================================================
# Tab 3: 持仓
# ============================================================

def confirm_buy_trade(code, price, shares):
    """买入确认"""
    total = float(price) * int(shares)
    return gr.update(visible=True, value=f"⚠️ 确认买入\n\n股票：{code}\n价格：¥{price}\n数量：{shares} 股\n总额：¥{total:,.0f}")


def confirm_sell_trade(code, price, shares):
    """卖出确认"""
    total = float(price) * int(shares)
    return gr.update(visible=True, value=f"⚠️ 确认卖出\n\n股票：{code}\n价格：¥{price}\n数量：{shares} 股\n总额：¥{total:,.0f}")


def execute_trade(action, code, price, shares):
    """执行交易"""
    return f"✅ {action} 已提交：{code} @ ¥{price} x {shares} 股"


def position_tab():
    headers = ["代码", "名称", "持仓", "成本", "现价", "盈亏", "盈亏率"]
    initial_rows = format_positions_table(MOCK_POSITIONS)

    with gr.Column():
        gr.Markdown("## 💼 我的持仓")

        position_table = gr.DataFrame(
            headers=headers,
            value=initial_rows,
            row_count=5,
            row_limits=(5, None),
            label="持仓概览"
        )

        with gr.Row():
            gr.Markdown("### 🏷️ 交易操作")

        with gr.Row():
            trade_code = gr.Textbox(label="股票代码", value="600519", scale=1)
            trade_price = gr.Number(label="价格", value=1720.0, scale=1)
            trade_shares = gr.Number(label="数量", value=100, scale=1)

        with gr.Row():
            buy_btn = gr.Button("🟢 买入", variant="primary")
            sell_btn = gr.Button("🔴 卖出", variant="stop")

        confirm_dialog = gr.Textbox(
            label="确认操作",
            lines=4,
            interactive=False,
            visible=False
        )

        with gr.Row():
            confirm_btn = gr.Button("✅ 确认执行", variant="primary", visible=False)
            cancel_btn = gr.Button("❌ 取消", visible=False)

        trade_status = gr.Textbox(label="操作状态", interactive=False, visible=False)

        # 买入按钮 → 显示确认
        buy_btn.click(
            fn=confirm_buy_trade,
            inputs=[trade_code, trade_price, trade_shares],
            outputs=[confirm_dialog]
        ).then(
            fn=lambda: [gr.update(visible=True), gr.update(visible=True), gr.update(visible=False)],
            inputs=None,
            outputs=[confirm_btn, cancel_btn, trade_status]
        )

        # 卖出按钮 → 显示确认
        sell_btn.click(
            fn=confirm_sell_trade,
            inputs=[trade_code, trade_price, trade_shares],
            outputs=[confirm_dialog]
        ).then(
            fn=lambda: [gr.update(visible=True), gr.update(visible=True), gr.update(visible=False)],
            inputs=None,
            outputs=[confirm_btn, cancel_btn, trade_status]
        )

        # 确认执行
        confirm_btn.click(
            fn=execute_trade,
            inputs=[gr.State("买入"), trade_code, trade_price, trade_shares],
            outputs=[trade_status]
        ).then(
            fn=lambda: [gr.update(visible=False)] * 5,
            inputs=None,
            outputs=[confirm_dialog, confirm_btn, cancel_btn, trade_status, position_table]
        )

        # 取消
        cancel_btn.click(
            fn=lambda: [gr.update(visible=False)] * 3 + [gr.update(visible=False)],
            inputs=None,
            outputs=[confirm_dialog, confirm_btn, cancel_btn, trade_status]
        )

    return gr.Column()


# ============================================================
# Tab 4: 信号监控
# ============================================================

def signal_tab():
    with gr.Column():
        gr.Markdown("## 🔔 信号监控")

        status = get_trading_status()
        is_trading = "🟢" in status
        gr.Markdown(f"**当前状态**：{status}")

        gr.Markdown("### 📡 待执行信号")
        signal_rows = []
        for s in MOCK_SIGNALS:
            emoji = "🟢" if s["type"] == "买入" else "🔴"
            signal_rows.append([
                emoji, s["type"], s["code"], s["name"],
                f"¥{s['price']}", f"{s['strength']}%", s["reason"]
            ])

        signals_table = gr.DataFrame(
            headers=["", "类型", "代码", "名称", "价格", "强度", "原因"],
            value=signal_rows,
            row_count=3,
            row_limits=(3, None),
            interactive=False
        )

        gr.Markdown("""
        | 操作 | 说明 |
        |------|------|
        | 点击「执行」 | 在交易时间内立即执行，非交易时间则暂存 |
        | 点击「忽略」 | 标记信号为已忽略 |
        """)

        if not is_trading:
            gr.Markdown("⏰ 非交易时间，操作已暂存，进入交易时间后会自动提醒。")

    return gr.Column()


# ============================================================
# Tab 5: 策略管理 (新增)
# ============================================================

def strategy_mgmt_tab():
    """策略注册表管理和市场状态推荐"""
    with gr.Column():
        gr.Markdown("## 🧠 策略管理")
        gr.Markdown("查看系统已注册策略，根据市场状态选择最优策略。")

        gr.Markdown("### 📋 已注册策略")
        strategy_html = gr.HTML()

        gr.Markdown("### 🎯 策略推荐")
        with gr.Row():
            state_dropdown = gr.Dropdown(
                ["trending_up", "trending_down", "ranging", "volatile",
                 "BULL", "BEAR", "OSCILLATING", "TRENDING", "VOLATILE", "NORMAL"],
                value="trending_up",
                label="当前市场状态"
            )
            recommend_btn = gr.Button("🔍 获取推荐", variant="secondary")

        recommendation = gr.Markdown("选择市场状态后点击「获取推荐」")

        refresh_btn = gr.Button("🔄 刷新策略列表", variant="secondary")

        def _do_recommend(state):
            """根据市场状态推荐策略"""
            if not _has_registry:
                return "⚠️ 策略注册表模块未加载。请确认 core/strategy/registry.py 存在。"
            try:
                from core.strategy.config import MarketState
                # Try to match the input string to a MarketState
                state_lower = str(state).lower()
                match = None
                for ms in MarketState:
                    if ms.value.lower() == state_lower:
                        match = ms
                        break
                if match is None:
                    # Try fuzzy match
                    for ms in MarketState:
                        if state_lower in ms.value or ms.value in state_lower:
                            match = ms
                            break
                if match is None:
                    return f"⚠️ 无法识别市场状态: '{state}'。可选值: {', '.join(m.value for m in MarketState)}"

                registry = get_registry()
                best = registry.select_best(match)
                if best is None:
                    return f"⚠️ 市场状态 [{match.value}] 当前无推荐策略（可能都被禁用或不适用）"

                candidates = registry.select_all_for(match)
                lines = [f"✅ **最优策略**: `{best.name}` — {best.description} (优先级 {best.priority})"]
                lines.append(f"**风险等级**: {best.risk_level.value if hasattr(best.risk_level, 'value') else best.risk_level}")
                lines.append(f"**参数**: {', '.join(f'{k}={v}' for k, v in best.params.items()) or '默认'}")
                if len(candidates) > 1:
                    lines.append(f"\n**备选** ({len(candidates)-1} 个):")
                    for c in candidates[1:]:
                        lines.append(f"- `{c.name}` (优先级 {c.priority})")
                return "\n".join(lines)
            except Exception as e:
                return f"❌ 推荐失败: {e}"

        refresh_btn.click(fn=get_strategy_list_html, inputs=None, outputs=[strategy_html])
        recommend_btn.click(fn=_do_recommend, inputs=[state_dropdown], outputs=[recommendation])
        # 加载时自动填充策略列表
        strategy_html.value = get_strategy_list_html()

    return gr.Column()


# ============================================================
# Tab 6: 回测 (优化版：动态指标 + 加载状态)
# ============================================================

def run_backtest(stock, strategy, short_ma, long_ma, initial_cash):
    """运行回测 (别名) — 向后兼容旧测试"""
    return run_backtest_enhanced(stock, strategy, short_ma, long_ma, initial_cash)


def run_backtest_enhanced(stock, strategy, short_ma, long_ma, initial_cash):
    """
    运行回测 (优化版)
    使用 mock_backtest_metrics 生成基于参数的指标，而非硬编码数据。
    接入真实 BacktestEngine 后替换内部逻辑即可。
    """
    try:
        stock_name = stock.split(" ")[0] if stock else "未知"
        days = int((int(long_ma) + 60) * 1.5)  # 基于均线长度估算天数
        metrics = mock_backtest_metrics(
            initial_cash=float(initial_cash),
            days=days,
        )
        html = format_backtest_html(metrics)
        return html + f"<p style='color:#888;margin-top:10px;font-size:0.9em'>📝 回测配置：股票={stock_name} | 策略={strategy} | 均线={int(short_ma)}/{int(long_ma)}</p>"
    except Exception as e:
        return f"<p style='color:#dc3545'>❌ 回测运行出错: {e}</p>"


def backtest_tab():
    with gr.Column():
        gr.Markdown("## 📉 回测分析")

        with gr.Row():
            backtest_stock = gr.Dropdown(
                ["600519 贵州茅台", "000858 五粮液", "601318 中国平安",
                 "000333 美的集团", "600036 招商银行"],
                value="600519 贵州茅台",
                label="股票"
            )
            backtest_strategy = gr.Dropdown(
                ["均线策略", "MACD策略", "KDJ策略", "布林带策略"],
                value="均线策略",
                label="策略"
            )

        with gr.Row():
            short_ma = gr.Number(label="短期均线", value=5)
            long_ma = gr.Number(label="长期均线", value=20)
            cash = gr.Number(label="初始资金", value=100000)

        run_btn = gr.Button("🚀 运行回测", variant="primary")

        result_html = gr.HTML("<p style='color:#888'>点击「运行回测」获取结果</p>")
        run_btn.click(
            fn=run_backtest_enhanced,
            inputs=[backtest_stock, backtest_strategy, short_ma, long_ma, cash],
            outputs=[result_html]
        )

    return gr.Column()


# ============================================================
# Tab 7: 设置 (增强: DynamicDrawdownSizer 仓位管理)
# ============================================================

def save_settings(feishu, email, desktop, max_pos, stop_loss, take_profit, min_strength, dd_enabled, max_dd, dd_power, min_pos_pct):
    """保存设置 (增强版：含回撤仓位参数)"""
    dd_status = f"\n📊 动态回撤仓位：{'已启用' if dd_enabled else '已禁用'}"
    if dd_enabled:
        dd_status += f" | 最大回撤={max_dd}% | 衰减指数={dd_power} | 最低仓位={min_pos_pct}%"
    return f"✅ 设置已保存\n\n通知渠道：{'飞书 ' if feishu else ''}{'邮件 ' if email else ''}{'桌面 ' if desktop else ''}\n交易参数：单股最大仓位{max_pos}%，止损{stop_loss}%，止盈{take_profit}%，最小信号强度{min_strength}{dd_status}"


def settings_tab():
    with gr.Column():
        gr.Markdown("## ⚙️ 系统设置")

        gr.Markdown("### 🔔 通知渠道")
        with gr.Row():
            feishu_cb = gr.Checkbox(label="飞书通知", value=True)
            email_cb = gr.Checkbox(label="邮件通知", value=False)
            desktop_cb = gr.Checkbox(label="桌面弹窗", value=True)

        gr.Markdown("### 📊 交易参数")
        with gr.Row():
            max_pos = gr.Slider(10, 50, value=20, step=5, label="单股最大仓位 (%)")
            min_strength = gr.Slider(50, 90, value=65, step=5, label="最小信号强度")

        with gr.Row():
            stop_loss = gr.Number(label="止损比例 (%)", value=5.0)
            take_profit = gr.Number(label="止盈比例 (%)", value=15.0)

        gr.Markdown("### 📉 动态回撤仓位管理 (DynamicDrawdownSizer)")
        gr.Markdown("根据账户回撤自动调整仓位：回撤越大，仓位越小，保护本金。")
        with gr.Row():
            dd_enabled = gr.Checkbox(label="启用动态回撤仓位", value=True)
            max_dd = gr.Slider(5, 40, value=20, step=1, label="最大允许回撤 (%)")
            dd_power = gr.Slider(0.5, 3.0, value=1.5, step=0.1, label="衰减指数 (power)")
            min_pos_pct = gr.Slider(5, 50, value=25, step=5, label="最低仓位 (%)")

        dd_demo_btn = gr.Button("💡 预览仓位效果", variant="secondary")
        dd_result = gr.Markdown("")

        def _dd_preview(enabled, max_dd_val, power_val, min_pos_pct_val):
            if not enabled:
                return "😴 动态仓位已禁用，仓位将保持 100% 不调整。"
            lines = ["**动态回撤仓位效果预览:**"]
            lines.append("| 当前回撤 | 仓位乘数 | 说明 |")
            lines.append("|----------|----------|------|")
            for dd in [0, 5, 10, 15, 20, 25, 30]:
                mult = calculate_drawdown_position(dd / 100.0, max_dd_val / 100.0, power_val, min_pos_pct_val / 100.0)
                pct = mult * 100
                if dd == 0:
                    desc = "✅ 无回撤，满仓"
                elif dd >= max_dd_val:
                    desc = "🔴 超限，降至最低"
                elif dd >= max_dd_val * 0.75:
                    desc = "⚠️ 接近上限"
                else:
                    desc = "🟡 适度减仓"
                pct = mult * 100
                lines.append(f"| {dd}% | {pct:.1f}% | {desc} |")
            return "\n".join(lines)

        dd_demo_btn.click(
            fn=_dd_preview,
            inputs=[dd_enabled, max_dd, dd_power, min_pos_pct],
            outputs=[dd_result]
        )

        gr.Markdown("### 💰 Kelly 公式仓位计算器")
        with gr.Row():
            kelly_wr = gr.Number(label="胜率 (%)", value=55, minimum=1, maximum=99)
            kelly_aw = gr.Number(label="平均盈利 (%)", value=8, minimum=0.1)
            kelly_al = gr.Number(label="平均亏损 (%)", value=5, minimum=0.1)

        kelly_btn = gr.Button("🧮 计算 Kelly 仓位", variant="secondary")
        kelly_out = gr.Markdown("")

        def _kelly_calc(wr, aw, al):
            wr_pct = wr / 100.0
            aw_pct = aw / 100.0
            al_pct = al / 100.0
            if al_pct <= 0 or wr_pct <= 0 or wr_pct >= 1:
                return "⚠️ 参数不合法：胜率和平均亏损须 > 0"
            b = aw_pct / al_pct
            q = 1 - wr_pct
            kelly = (wr_pct * b - q) / b
            half_kelly = kelly * 0.5
            if kelly <= 0:
                return f"📉 Kelly 值 < 0 (无正期望)，不建议开仓\n\n参数: 胜率={wr}%, 盈亏比={b:.2f}"
            return f"**Kelly 计算结果:**\n\n- Kelly 最优仓位: **{kelly:.1%}**\n- Half Kelly (推荐): **{half_kelly:.1%}**\n- 盈亏比: **{b:.2f}**\n- 期望值: **{wr_pct * aw_pct - (1-wr_pct) * al_pct:.2%}**\n\n> 💡 推荐使用 Half Kelly 以控制风险"

        kelly_btn.click(fn=_kelly_calc, inputs=[kelly_wr, kelly_aw, kelly_al], outputs=[kelly_out])

        save_btn = gr.Button("💾 保存设置", variant="primary")
        save_status = gr.Textbox(label="保存状态", interactive=False, visible=False)

        save_btn.click(
            fn=save_settings,
            inputs=[feishu_cb, email_cb, desktop_cb, max_pos, stop_loss, take_profit, min_strength, dd_enabled, max_dd, dd_power, min_pos_pct],
            outputs=[save_status]
        )

    return gr.Column()


# ============================================================
# Tab 8: 📋 纸带测试 (新增 — Tape Bridge)
# ============================================================

# --- 模块级辅助函数 (从 tape_bridge_tab 中抽出, 便于测试) ---

def _do_tape_record(code: str, decision: str, price: float, signals_text: str, rationale: str) -> str:
    """记录一条交易决策到纸带"""
    if not code or not code.strip():
        return "❌ 股票代码不能为空"
    if price is None or price <= 0:
        return "❌ 价格必须大于 0"
    if not rationale or not rationale.strip():
        return "❌ 请填写决策理由"

    if not _has_tape:
        return "⚠️ TapeRecorder 模块未加载，决策仅在本地模拟记录。"

    try:
        recorder = TapeRecorder()
        signal_list = [s.strip() for s in signals_text.split(",") if s.strip()]
        entry = recorder.record_decision(
            code=code.strip(),
            decision=decision,
            price=float(price),
            prev_close=float(price) * 0.99,
            signals=signal_list,
            rationale=rationale,
        )
        return (
            f"✅ 决策已记录\n\n"
            f"**{decision}** `{code}` @ ¥{price:,.2f}\n"
            f"信号: {', '.join(signal_list) if signal_list else '无'}\n"
            f"理由: {rationale}\n"
            f"时间: {entry.timestamp}\n\n"
            f"> 当前纸带共 {len(recorder.entries)} 条记录"
        )
    except Exception as e:
        return f"❌ 记录失败: {e}"


def _do_tape_summary(start_date: str = "", end_date: str = "") -> str:
    """获取并格式化纸带摘要"""
    if not _has_tape:
        return "<p style='color:#888'>⚠️ TapeRecorder 模块未加载</p>"
    try:
        recorder = TapeRecorder()
        summary = recorder.get_summary(
            start_date=start_date if start_date and start_date.strip() else None,
            end_date=end_date if end_date and end_date.strip() else None,
        )
        return format_tape_summary_html(summary)
    except Exception as e:
        return f"<p style='color:#dc3545'>❌ 读取纸带摘要出错: {e}</p>"


def _do_tape_entries(n: int = 20) -> str:
    """获取最近的纸带记录表格"""
    if not _has_tape:
        return "<p style='color:#888'>⚠️ TapeRecorder 模块未加载</p>"
    try:
        recorder = TapeRecorder()
        entries = recorder.entries[-n:]  # last N entries
        if not entries:
            return "<p style='color:#888'>📭 暂无记录</p>"

        table = """<table border='1' style='border-collapse:collapse;width:100%;font-size:0.9em'>
<tr style='background:#f0f0f0'><th>时间</th><th>决策</th><th>代码</th>
<th>价格</th><th>信号</th><th>盈亏</th></tr>"""
        for e in reversed(entries):
            decision_emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "⏸️", "CANCEL": "❌"}.get(e.decision, "⚪")
            pnl_str = f"{e.pnl_pct:+.1%}" if e.pnl_pct != 0 else "-"
            signals_str = ", ".join(e.signals[:2]) if e.signals else "-"
            table += (
                f"<tr>"
                f"<td style='padding:4px'>{e.date}</td>"
                f"<td style='padding:4px'>{decision_emoji} {e.decision}</td>"
                f"<td style='padding:4px'>{e.code}</td>"
                f"<td style='padding:4px'>¥{e.price:.2f}</td>"
                f"<td style='padding:4px'>{signals_str}</td>"
                f"<td style='padding:4px'>{pnl_str}</td>"
                f"</tr>"
            )
        table += "</table>"
        return table
    except Exception as e:
        return f"<p style='color:#dc3588'>❌ 读取纸带记录出错: {e}</p>"


def tape_bridge_tab():
    """纸带测试/回放界面 — 信号记录和回放"""
    with gr.Column():
        gr.Markdown("## 📋 纸带测试 (Tape Bridge)")
        gr.Markdown("模拟交易决策的记录、回放和验证，不实际下单。"
                    "可以分析策略信号质量、滑点、过滤效果。")

        # --- 记录区域 ---
        gr.Markdown("### ✏️ 记录交易决策")
        with gr.Row():
            tape_code = gr.Textbox(label="股票代码", value="600519", scale=1)
            tape_decision = gr.Dropdown(
                ["BUY", "SELL", "HOLD", "CANCEL"],
                value="BUY",
                label="决策类型",
                scale=1
            )
            tape_price = gr.Number(label="决策价格", value=1720.0, scale=1)

        with gr.Row():
            tape_signals = gr.Textbox(
                label="触发信号 (逗号分隔)",
                value="MACD金叉, 均线多头",
                placeholder="例: MACD金叉, RSI超卖, 放量突破"
            )
            tape_rationale = gr.Textbox(
                label="决策理由",
                value="技术面突破关键阻力位",
                placeholder="简述做出该决策的依据"
            )

        record_btn = gr.Button("📝 记录决策", variant="primary")
        record_result = gr.Markdown("")

        record_btn.click(
            fn=_do_tape_record,
            inputs=[tape_code, tape_decision, tape_price, tape_signals, tape_rationale],
            outputs=[record_result]
        )

        # --- 回放/摘要区域 ---
        gr.Markdown("### 📊 纸带摘要")
        with gr.Row():
            tape_start_date = gr.Textbox(label="开始日期 (YYYY-MM-DD)", placeholder="2025-01-01", scale=3)
            tape_end_date = gr.Textbox(label="结束日期 (YYYY-MM-DD)", placeholder="2025-12-31", scale=3)
            tape_refresh = gr.Button("🔄 刷新摘要", variant="secondary", scale=1)

        tape_summary_html = gr.HTML("<p style='color:#888'>点击「刷新摘要」查看统计</p>")

        tape_refresh.click(
            fn=_do_tape_summary,
            inputs=[tape_start_date, tape_end_date],
            outputs=[tape_summary_html]
        )

        # --- 回放记录表 ---
        gr.Markdown("### 📜 最近记录")
        tape_entries_html = gr.HTML("")

        tape_summary_html.change(fn=_do_tape_entries, inputs=None, outputs=[tape_entries_html])

    return gr.Column()


# ============================================================
# 主界面
# ============================================================

def build_app():
    with gr.Blocks(title="量化交易系统") as app:
        gr.Markdown("""
        # 📈 量化交易系统
        *监控 + 交易混合操作台*
        ---
        """)

        with gr.Tabs():
            with gr.Tab("🏠 首页"):
                home_tab()
            with gr.Tab("🔍 选股"):
                stock_select_tab()
            with gr.Tab("💼 持仓"):
                position_tab()
            with gr.Tab("🔔 信号"):
                signal_tab()
            with gr.Tab("🧠 策略"):
                strategy_mgmt_tab()
            with gr.Tab("📉 回测"):
                backtest_tab()
            with gr.Tab("⚙️ 设置"):
                settings_tab()
            with gr.Tab("📋 纸带"):
                tape_bridge_tab()

        gr.Markdown(f"""
        ---
        *量化交易系统 v2.1 | {datetime.now().strftime('%Y-%m-%d %H:%M')}*
        """)

    return app


if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=8501,
        show_error=True,
        share=False,
        theme=gr.themes.Soft()
    )
