from pathlib import Path


# 工程根目录（包目录的上一级）
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 本地数据缓存目录
DATA_CACHE_DIR = PROJECT_ROOT / "data_cache"
DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)


# 训练与预测相关默认参数
DEFAULT_LOOKBACK_WINDOW = 60  # LSTM输入时间窗口长度
DEFAULT_PREDICTION_HORIZONS = [1, 3, 5]  # 预测未来N个交易日收益


# 市场与交易假设（中国A股）
COMMISSION_RATE = 0.0005       # 双边佣金示例（万5）
STAMP_DUTY_SELL = 0.001        # 卖出印花税（千分之一）
SLIPPAGE_RATE = 0.0005         # 成交滑点假设

# 涨跌停（普通股10%，ST股5%）
LIMIT_UP_RATE = 0.10
LIMIT_UP_RATE_ST = 0.05
LIMIT_DOWN_RATE = -0.10
LIMIT_DOWN_RATE_ST = -0.05


# 指标相关
TRADING_DAYS_PER_YEAR = 252
RISK_FREE_ANNUAL = 0.02


