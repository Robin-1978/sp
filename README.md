## 项目简介

sp 是一个基于免费数据（AkShare）的时序研究与原型项目，包含：数据获取、特征工程、预测模型（PyTorch LSTM）、筛选与回测、指标（夏普、最大回撤）及命令行工具。

- 仅用于研究与教学，不构成投资建议。
- 默认遵循本地市场的基础交易假设（T+1、佣金与印花税、滑点）。

## 环境准备

- 已有 conda 环境：`conda activate cuda`（含 CUDA 与 PyTorch）
- 安装依赖：

```bash
pip install -r requirements.txt
```

## 快速开始

- 查看命令：

```bash
python main.py --help
```

- 下载与缓存单个标的历史日线（支持复权）：

```bash
python main.py fetch sh600000 --start 20180101 --adjust qfq  # qfq前复权，hfq后复权，默认不复权
```

- 批量下载与增量更新：

```bash
# symbols.txt 每行一个代码（支持 600000 或 sh600000）
python main.py fetch-batch symbols.txt --adjust qfq --start 20180101
# 默认启用增量更新；如需禁用：
python main.py fetch-batch symbols.txt --no-incremental
```

- 预测未来 3/5 日收益与价格（可注入外部特征）：

```bash
python main.py predict sh600000 --horizons 3 5 --lookback 60 --epochs 10 \
  --adjust qfq --with-sentiment --with-fundamentals --with-policy
```

- 筛选（剔除特殊标的/退市，按动量与流动性打分，支持规模/成交额过滤）：

```bash
python main.py screen --top 20 --min-mktcap 80 --min-amount 80
```

## 特征说明

- 基础技术面：收益率、RSI、MA 金叉、波动率等
- 情绪：上证指数日收益、北向资金净流入标准化
- 财报：ROE、净利润同比（按报告期对齐到日频）
- 政策/宏观：PMI 环比、M2 同比、CPI 同比

## 指标

- 夏普比率与最大回撤可用于评估策略稳定性

## 注意

- AkShare 接口字段偶有变化，如报错请根据 `sp/data/fetch.py` 更新映射。
- 预测模型为教学示例，建议自行扩展交叉验证和风险约束。
