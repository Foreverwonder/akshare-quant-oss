
======================================================================
          量化系统性能基准测试报告
======================================================================
  生成时间: 2026-04-10 14:12:01
  Python:   3.12.10
  Pandas:   2.3.3
  NumPy:    2.4.3
----------------------------------------------------------------------

  📊 回测性能
  ------------------------------------------------------------------
    date_alignment_10s_500d                       17.68ms  (n_stocks=10, n_dates=500)
    multi_stock_5_200d                         17235.63ms  (trade_count=0)
    optimized_engine                           16325.60ms
    original_engine                               43.29ms
    parallel_single_stock_100d                  1184.92ms  (trades=0, time=1.1847095489501953)
    single_stock_100d                           3218.47ms  (runs=3, trade_count=0)
    speedup_original_vs_optimized             -16282.31ms  (speedup=0.00x)

  📡 信号处理
  ------------------------------------------------------------------
    aggregator_batch10                             0.01ms  (dedup_count=10)
    aggregator_batch100                            0.01ms  (dedup_count=100)
    aggregator_batch50                             0.01ms  (dedup_count=50)
    generate_macd                                  0.44ms
    generate_momentum                              0.99ms
    generate_trend                                 0.13ms

  📼 纸带记录
  ------------------------------------------------------------------
    record_latency                                 1.61ms  (total_records=28)

  💾 内存使用
  ------------------------------------------------------------------
    backtest_leak_check                           34.70ms  (unit=KB, first_mb=0.029420852661132812, last_mb=0.0633096694946289)
    indicator_cache_peak                         145.96ms  (unit=KB)
    opt_slices_total_peak                          0.19ms  (unit=MB, slices_mb=33.41)
    vectorized_signal_peak                         0.03ms  (unit=MB, baseline_mb=33.41, saving=100%)

  ⚡ 熔断器
  ------------------------------------------------------------------
    can_buy_latency                                0.00ms  (unit=ms/call)
    update_market_data_latency                     0.00ms  (unit=ms/call)

  📈 指标计算
  ------------------------------------------------------------------
    atr_14                                         0.56ms  (unit=μs, runs=100)
    bollinger                                      0.27ms  (unit=μs, runs=100)
    ema_12                                         0.04ms  (unit=μs, runs=100)
    macd                                           0.28ms  (unit=μs, runs=100)
    rsi_14                                         0.59ms  (unit=μs, runs=100)
    sma_20                                         0.05ms  (unit=μs, runs=100)

  📋 策略注册
  ------------------------------------------------------------------
    get_operation                                  0.00ms  (unit=μs/op)
    register_operation                             0.00ms  (unit=μs/op)

  opt
  ------------------------------------------------------------------
    tapebridge_batch_vs_immediate                  3.45ms  (speedup=27.0x, immediate_ms=93.18)
    vectorized_backtest_3s_200d                   10.69ms  (speedup=3.6x, original_ms=38.43, trades=2)
    vectorized_signal_vs_original                  0.03ms  (speedup=4.4x, original_ms=0.122)

======================================================================