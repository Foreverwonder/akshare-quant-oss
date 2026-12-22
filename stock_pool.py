"""
优质股票池模块
包含蓝筹股、ETF等优质标的
"""

from typing import List, Dict, Optional
from dataclasses import dataclass


@dataclass
class StockInfo:
    """股票信息"""
    code: str
    name: str
    market: str  # 'SH' or 'SZ'
    type: str  # 'blue_chip', 'etf', 'index', 'sector'
    description: str = ""

    def to_dict(self) -> Dict:
        return {
            'code': self.code,
            'name': self.name,
            'market': self.market,
            'type': self.type,
            'description': self.description
        }


class StockPool:
    """
    优质股票池

    包含：
    - 蓝筹股：各行业龙头
    - ETF：指数ETF、行业ETF
    - 指数：主要指数
    """

    # 蓝筹股池 (A股核心资产)
    BLUE_CHIPS = [
        StockInfo('600519', '贵州茅台', 'SH', 'blue_chip', '白酒龙头'),
        StockInfo('000858', '五粮液', 'SZ', 'blue_chip', '白酒老二'),
        StockInfo('600036', '招商银行', 'SH', 'blue_chip', '银行龙头'),
        StockInfo('601318', '中国平安', 'SH', 'blue_chip', '保险龙头'),
        StockInfo('600276', '恒瑞医药', 'SH', 'blue_chip', '医药龙头'),
        StockInfo('300750', '宁德时代', 'SZ', 'blue_chip', '新能源龙头'),
        StockInfo('002475', '立讯精密', 'SZ', 'blue_chip', '消费电子'),
        StockInfo('600900', '长江电力', 'SH', 'blue_chip', '水电龙头'),
        StockInfo('601888', '中国中免', 'SH', 'blue_chip', '免税龙头'),
        StockInfo('002594', '比亚迪', 'SZ', 'blue_chip', '新能源车龙头'),
        StockInfo('600030', '中信证券', 'SH', 'blue_chip', '券商龙头'),
        StockInfo('000333', '美的集团', 'SZ', 'blue_chip', '家电龙头'),
        StockInfo('002415', '海康威视', 'SZ', 'blue_chip', '安防龙头'),
        StockInfo('600585', '海螺水泥', 'SH', 'blue_chip', '水泥龙头'),
        StockInfo('601012', '隆基绿能', 'SH', 'blue_chip', '光伏龙头'),
    ]

    # ETF池 (指数ETF)
    ETFs = [
        # 宽基ETF
        StockInfo('510300', '沪深300ETF', 'SH', 'etf', '沪深300'),
        StockInfo('510500', '中证500ETF', 'SH', 'etf', '中证500'),
        StockInfo('159915', '创业板ETF', 'SZ', 'etf', '创业板'),
        StockInfo('510050', '上证50ETF', 'SH', 'etf', '上证50'),
        StockInfo('588000', '科创50ETF', 'SH', 'etf', '科创50'),

        # 行业ETF
        StockInfo('512760', '芯片ETF', 'SH', 'etf', '半导体芯片'),
        StockInfo('515980', '新能源车ETF', 'SH', 'etf', '新能源汽车'),
        StockInfo('512170', '医疗ETF', 'SH', 'etf', '医疗器械'),
        StockInfo('512800', '银行ETF', 'SH', 'etf', '银行板块'),
        StockInfo('515050', '5GETF', 'SH', 'etf', '5G通信'),
    ]

    # 指数成分
    INDICES = [
        StockInfo('000001', '上证指数', 'SH', 'index', '上证指数'),
        StockInfo('399001', '深证成指', 'SZ', 'index', '深证成指'),
        StockInfo('399006', '创业板指', 'SZ', 'index', '创业板指'),
        StockInfo('000300', '沪深300', 'SH', 'index', '沪深300'),
        StockInfo('000016', '上证50', 'SH', 'index', '上证50'),
    ]

    # 行业龙头
    SECTOR_LEADERS = [
        # 科技
        StockInfo('002230', '科大讯飞', 'SZ', 'sector', 'AI龙头'),
        StockInfo('300059', '东方财富', 'SZ', 'sector', '互联网券商'),
        StockInfo('300124', '汇川技术', 'SZ', 'sector', '工业自动化'),
        # 消费
        StockInfo('000596', '古井贡酒', 'SZ', 'sector', '白酒区域龙头'),
        StockInfo('600887', '伊利股份', 'SH', 'sector', '乳制品龙头'),
        # 医药
        StockInfo('300015', '爱尔眼科', 'SZ', 'sector', '眼科医疗'),
        StockInfo('300760', '迈瑞医疗', 'SZ', 'sector', '医疗器械'),
        # 金融科技
        StockInfo('002142', '宁波银行', 'SZ', 'sector', '银行成长股'),
        StockInfo('600000', '浦发银行', 'SH', 'sector', '股份制银行'),
    ]

    def __init__(self):
        self._all_stocks = []
        self._code_to_stock = {}
        self._initialize()

    def _initialize(self):
        """初始化股票池"""
        all_items = (
            self.BLUE_CHIPS +
            self.ETFs +
            self.INDICES +
            self.SECTOR_LEADERS
        )

        for stock in all_items:
            full_code = f"{stock.market.lower()}{stock.code}"
            self._all_stocks.append(stock)
            self._code_to_stock[full_code] = stock
            # 也用纯代码做key
            self._code_to_stock[stock.code] = stock

    def get_all(self) -> List[StockInfo]:
        """获取所有股票"""
        return self._all_stocks.copy()

    def get_blue_chips(self) -> List[StockInfo]:
        """获取蓝筹股"""
        return self.BLUE_CHIPS.copy()

    def get_etfs(self) -> List[StockInfo]:
        """获取ETF"""
        return self.ETFs.copy()

    def get_indices(self) -> List[StockInfo]:
        """获取指数"""
        return self.INDICES.copy()

    def get_sector_leaders(self) -> List[StockInfo]:
        """获取行业龙头"""
        return self.SECTOR_LEADERS.copy()

    def get_by_type(self, stock_type: str) -> List[StockInfo]:
        """按类型获取"""
        type_map = {
            'blue_chip': self.BLUE_CHIPS,
            'etf': self.ETFs,
            'index': self.INDICES,
            'sector': self.SECTOR_LEADERS,
        }
        return type_map.get(stock_type, []).copy()

    def get_codes(self, stock_type: str = None) -> List[str]:
        """
        获取股票代码列表

        Args:
            stock_type: 股票类型过滤
                - None: 所有股票
                - 'blue_chip': 蓝筹股
                - 'etf': ETF
                - 'index': 指数
                - 'sector': 行业龙头
                - 'tradeable': 可交易(排除指数)

        Returns:
            股票代码列表 (格式: 600519, 000858)
        """
        if stock_type is None:
            stocks = self._all_stocks
        elif stock_type == 'tradeable':
            stocks = self.BLUE_CHIPS + self.ETFs + self.SECTOR_LEADERS
        else:
            stocks = self.get_by_type(stock_type)

        return [s.code for s in stocks]

    def get_full_codes(self, stock_type: str = None) -> List[str]:
        """
        获取完整代码列表 (格式: sh600519, sz000858)
        """
        if stock_type is None:
            stocks = self._all_stocks
        elif stock_type == 'tradeable':
            stocks = self.BLUE_CHIPS + self.ETFs + self.SECTOR_LEADERS
        else:
            stocks = self.get_by_type(stock_type)

        return [f"{s.market.lower()}{s.code}" for s in stocks]

    def get_by_code(self, code: str) -> Optional[StockInfo]:
        """根据代码获取股票信息"""
        return self._code_to_stock.get(code)

    def get_info(self, code: str) -> Dict:
        """获取股票信息字典"""
        stock = self.get_by_code(code)
        return stock.to_dict() if stock else {}

    def print_pool_summary(self):
        """打印股票池汇总"""
        print("\n" + "=" * 60)
        print("优质股票池汇总")
        print("=" * 60)

        for category, name in [
            ('blue_chip', '蓝筹股'),
            ('etf', 'ETF'),
            ('index', '指数'),
            ('sector', '行业龙头'),
        ]:
            stocks = self.get_by_type(category)
            print(f"\n{name} ({len(stocks)}只):")
            for s in stocks:
                print(f"  {s.code} {s.name:10s} - {s.description}")

        print("\n" + "-" * 40)
        print(f"总计: {len(self._all_stocks)} 只")


def get_default_pool() -> StockPool:
    """获取默认股票池"""
    return StockPool()


def get_tradeable_codes() -> List[str]:
    """获取可交易代码列表(排除指数)"""
    pool = StockPool()
    return pool.get_codes('tradeable')


def demo():
    """演示"""
    pool = StockPool()

    # 打印汇总
    pool.print_pool_summary()

    # 演示获取
    print("\n" + "=" * 60)
    print("股票池使用示例")
    print("=" * 60)

    print("\n可交易代码:")
    codes = pool.get_codes('tradeable')
    print(f"  {codes[:5]}...")

    print("\n蓝筹股代码:")
    blue_chip_codes = pool.get_codes('blue_chip')
    print(f"  {blue_chip_codes}")

    print("\nETF代码:")
    etf_codes = pool.get_codes('etf')
    print(f"  {etf_codes}")

    print("\n查询股票信息:")
    info = pool.get_info('600519')
    print(f"  {info}")


if __name__ == '__main__':
    demo()
