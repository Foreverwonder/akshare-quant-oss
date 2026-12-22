# ⚠️ 故障排除指南

> 量化交易系统常见问题与解决方案

---

## 🔧 安装问题

### ImportError: No module named 'akshare' / 'pandas' / 'numpy'
```bash
pip install akshare pandas numpy
```

### pytest 找不到
```bash
pip install pytest
# 确保在 quant_system/ 目录下运行
cd akshare-quant-oss
python -m pytest tests/ -q
```

### Numba 加速不可用
```bash
pip install numba
```
> Numba 是可选依赖。没有它回测仍然可以正常运行，只是速度稍慢。

### Python 版本不兼容
```bash
python --version
```
本系统需要 **Python 3.10+**。如果你的版本过低，请升级。

### 依赖冲突
```bash
# 创建虚拟环境（推荐）
python -m venv venv
.\venv\Scripts\activate  # Windows
source venv/bin/activate # macOS/Linux
pip install akshare pandas numpy pytest
```

---

## 🌐 数据获取问题

### AKShare API 数据获取失败
- **原因：** AKShare 有频率限制，或网络不稳定
- **解决：**
  1. 等待 1-2 分钟后重试
  2. 检查网络连接（能访问 [akshare.website](https://akshare.website) 吗？）
  3. 设置更长的超时时间
  4. 使用缓存：系统会自动缓存已下载的数据

### 回测数据不足
- **原因：** API 返回的历史数据天数不足
- **解决：**
  1. 减少回测天数（默认365天）
  2. 检查股票代码是否正确
  3. 某些新股可能没有足够的历史数据

### API 限速 429 错误
- **原因：** 短时间内请求过多
- **解决：**
  1. 降低请求频率
  2. 使用 `time.sleep()` 在请求间加延迟
  3. 等待几分钟后重试

---

## 📈 回测问题

### 回测结果为空白/零
- **可能原因：**
  1. 股票代码不存在或数据不足
  2. 策略参数设置不合理（如均线周期过长）
- **解决：**
  ```python
  # 先检查数据是否获取成功
  from data.akshare_data import AkshareData
  data = AkshareData().get_history('600519', days=365)
  print(f"获取了 {len(data)} 天数据")
  ```

### 回测速度太慢
- **加速方法：**
  1. 安装 Numba: `pip install numba`
  2. 使用并行回测: `from backtests.parallel_backtest_engine import ParallelBacktestEngine`
  3. 减少回测天数或股票数量

### 收益率异常（过高或过低）
- **检查清单：**
  1. ⚠️ 回测是否使用了未来数据（look-ahead bias）？
  2. ⚠️ 初始资金设置是否合理？
  3. ⚠️ 是否考虑了交易成本（佣金/印花税/滑点）？
  4. ⚠️ 数据是否包含涨跌停异常值？

---

## 🔔 通知配置问题

### 邮件发送失败
```python
# 检查配置
email_config = {
    'smtp_server': 'smtp.qq.com',  # QQ邮箱
    'smtp_port': 465,
    'smtp_user': 'your_email@qq.com',
    'smtp_password': '授权码',  # ⚠️ 不是登录密码，需要去邮箱设置里生成
    'use_ssl': True,
    'to_addrs': ['recipient@example.com']
}
```
> 💡 QQ/163 邮箱需要使用**授权码**，不是邮箱登录密码！

### 飞书 Webhook 不发送
1. 检查 webhook URL 是否正确
2. 确认飞书机器人已添加到目标群
3. 测试连接：
   ```python
   from config_validator import ConfigValidator
   result = ConfigValidator.validate_feishu_webhook(url)
   ```

### 钉钉 Webhook 报错
1. 检查 `access_token` 是否正确
2. 如果启用了加签，确认 `secret` 正确
3. 检查 IP 白名单（如有设置）

### 桌面通知不弹出
- Windows: 确认通知权限已开启
- macOS: 系统偏好设置 → 通知 → 终端/Python → 允许
- Linux: 安装 `libnotify`

---

## 💹 实盘/模拟盘问题

### 模拟盘交易失败
- 检查股票代码是否存在于股票池中
- 确认资金充足（初始资金 > 交易金额）
- 检查交易时间（A股交易日 9:30-15:00）

### 实盘对接券商失败
- 确认券商接口配置文件正确
- 模拟环境下使用 `SimulatedBroker` 测试
- 联系你的券商确认 API 权限

---

## 🏃 性能问题

### 内存占用过高
```python
# 建议：不要一次性载入过多历史数据
# 使用缓存减少重复请求
from data.cache import DataCache
cache = DataCache()
data = cache.get('600519', days=365)
```

### CPU 100%
```python
# 并行回测会占用多核CPU，这是正常的
# 如需限制：减少 ProcessPoolExecutor 的 max_workers
```

---

## 🧪 测试问题

### 部分测试 skipped
```bash
# 查看跳过的测试详情
python -m pytest tests/ -v --tb=short -rs
```

### 测试失败
```bash
# 详细输出
python -m pytest tests/ -v

# 只运行特定测试
python -m pytest tests/test_enhanced_strategy.py -v

# 快速检查（不打印详情）
python -m pytest tests/ -q
```

---

## 📞 获取帮助

如果以上方案都无法解决，请：
1. 检查 [GitHub Issues](../../issues) 是否有相同问题
2. 查看详细日志输出
3. 提供以下信息提问：
   - Python 版本
   - 依赖版本 (`pip list`)
   - 错误日志
   - 复现步骤
