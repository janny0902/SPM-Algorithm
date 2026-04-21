# --------------------------------------------------------------------------
# SPM-EMA: 계층적 시즌 패턴 + EMA 증분 업데이트 알고리즘
# --------------------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import os
import warnings
from tqdm import tqdm
from datetime import time as dt_time

# 경고 메시지 무시 (분석 로직에 집중하기 위함)
warnings.filterwarnings("ignore")

# --- 설정 및 파라미터 ---
COINS = ["BTC_USDT"] # 분석 대상 코인
TARGET_PERIOD_START = "2026-01-01 00:00:00" # 테스트 시작 시간
TARGET_PERIOD_END = "2026-01-03 23:50:00" # 테스트 종료 시간

# EMA 평활화 계수 (alpha): 0.999는 과거 패턴을 99.9% 신뢰하고, 최신 1분봉 데이터의 0.1%를 반영함
EMA_ALPHA = 0.999

# 계층적 스케일 정의 (장기 패턴부터 단기 패턴까지)
SCALES = [
    {"name": "3Y", "lookback": pd.DateOffset(years=3), "resample": "ME", "season_unit": "month", "pattern_lookback_days": None},
    {"name": "1Y", "lookback": pd.DateOffset(years=1), "resample": "W-SUN", "season_unit": "weekofyear", "pattern_lookback_days": None},
    {"name": "3M", "lookback": pd.DateOffset(months=3), "resample": "D", "season_unit": "dayofweek", "pattern_lookback_days": None},
    {"name": "1M", "lookback": pd.DateOffset(months=1), "resample": "h", "season_unit": "hour", "pattern_lookback_days": None},
    {"name": "6H", "lookback": pd.DateOffset(hours=6), "resample": "10min", "season_unit": "time", "pattern_lookback_days": 7},
    {"name": "1H", "lookback": pd.DateOffset(hours=1), "resample": "1min", "season_unit": "time", "pattern_lookback_days": 3},
    {"name": "30M", "lookback": pd.DateOffset(minutes=30), "resample": "1min", "season_unit": "time", "pattern_lookback_days": 1},
    {"name": "10M", "lookback": pd.DateOffset(minutes=10), "resample": "1min", "season_unit": "time", "pattern_lookback_days": 1},
]

# 각 스케일별 예측 기여도 (가중치 합은 1.0)
WEIGHTS = {
    "3Y": 0.05, "1Y": 0.10, "3M": 0.15, "1M": 0.15,
    "6H": 0.15, "1H": 0.15, "30M": 0.15, "10M": 0.10,
}

def get_season_key(scale: dict, ts: pd.Timestamp) -> int | dt_time:
    """타임스탬프를 해당 스케일의 시즌 분류 키(월, 주, 시간 등)로 변환"""
    if scale["season_unit"] == "month": return ts.month # 월별 키
    if scale["season_unit"] == "weekofyear": return ts.isocalendar().week # 주별 키
    if scale["season_unit"] == "dayofweek": return ts.dayofweek # 요일 키
    if scale["season_unit"] == "hour": return ts.hour # 시간 키
    if scale["season_unit"] == "time": # 세밀한 시간 키 (분/10분 단위)
        resample = scale["resample"]
        if resample == "1min": return ts.floor("1min").time()
        if resample == "10min": return ts.floor("10min").time()
        if resample == "h": return ts.floor("h").time()
        return ts.floor("1min").time()
    return None

def build_initial_patterns(train_prices: pd.Series, current_ts: pd.Timestamp, scales: list) -> dict:
    """학습 데이터를 바탕으로 각 스케일별 초기 중앙값 패턴(Master Pattern) 구축"""
    patterns = {}
    for scale in scales:
        # 각 스케일별 학습 데이터 구간 설정
        if scale["pattern_lookback_days"] is not None:
            start = current_ts - pd.Timedelta(days=scale["pattern_lookback_days"])
        else:
            start = current_ts - scale["lookback"]
        prices = train_prices.loc[start : current_ts - pd.Timedelta(minutes=1)]

        # 설정된 주기(resample)로 리샘플링 후 수익률 계산
        resampled = prices.resample(scale["resample"]).last()
        returns = np.log(resampled / resampled.shift(1)).dropna()
        if len(returns) == 0: patterns[scale["name"]] = {}; continue

        # 시즌별 중앙값(Median) 계산 (이상치에 강한 통계값)
        df = returns.to_frame(name="ret")
        # 스케일별 시즌 키 할당
        if scale["season_unit"] == "month": df["season_key"] = df.index.month
        elif scale["season_unit"] == "weekofyear": df["season_key"] = df.index.isocalendar().week
        elif scale["season_unit"] == "dayofweek": df["season_key"] = df.index.dayofweek
        elif scale["season_unit"] == "hour": df["season_key"] = df.index.hour
        elif scale["season_unit"] == "time": df["season_key"] = df.index.time
        
        # 중앙값을 취하여 최종 패턴 생성
        pattern = df.groupby("season_key")["ret"].median().to_dict()
        patterns[scale["name"]] = pattern
    return patterns

def update_patterns_ema(patterns: dict, scales: list, current_ts: pd.Timestamp, prev_price: float, actual_price: float, alpha: float) -> None:
    """새로운 실시간 데이터가 들어올 때, 기존 패턴을 EMA로 갱신하여 최신화"""
    r = np.log(actual_price / prev_price) if prev_price > 0 else 0.0 # 현재의 수익률 계산
    for scale in scales:
        name = scale["name"]
        key = get_season_key(scale, current_ts)
        if key is None or name not in patterns: continue
        
        # 기존 패턴이 있으면 EMA 공식 적용: New = (Old * Alpha) + (Actual * (1-Alpha))
        if key in patterns[name]:
            patterns[name][key] = alpha * patterns[name][key] + (1 - alpha) * r
        else:
            patterns[name][key] = r # 처음 보는 시즌 키면 신규 데이터 삽입

def get_weighted_signal(patterns: dict, scales: list, current_ts: pd.Timestamp, weights: dict) -> float:
    """각 스케일의 패턴 결과를 가중치에 따라 합산하여 최종 예측 신호 생성"""
    signal = 0.0
    for scale in scales:
        name = scale["name"]
        key = get_season_key(scale, current_ts)
        if key is None: continue
        # 패턴 테이블에서 값 가져오기 (없으면 0)
        hist_ret = patterns.get(name, {}).get(key, 0.0)
        # 가중치 곱하여 더하기
        signal += hist_ret * weights.get(name, 0)
    return signal



def process_6hour_results(buffer: list, coin_name: str, output_dir: str, model_label: str = "SPM-EMA") -> None:
    """6시간마다 예측 성능을 시각화하여 저장"""
    if not buffer: return
    df = pd.DataFrame(buffer).set_index("timestamp")
    start_time, end_time = df.index.min(), df.index.max()
    time_str = start_time.strftime("%Y-%m-%d_%H%M")
    col = "spm_ema"
    rmse = np.sqrt(mean_squared_error(df["actual"], df[col]))
    
    # 그래프 플로팅
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df["actual"], color="black", label="Actual Price", linewidth=2)
    plt.plot(df.index, df[col], color="green", label=f"{model_label} (RMSE: {rmse:.2f})")
    plt.title(f"[{coin_name}] Performance", fontsize=15)
    plt.legend()
    plt.grid(True, alpha=0.3)
    save_path = os.path.join(output_dir, f"{time_str}.png")
    plt.savefig(save_path)
    plt.close()
    print(f"\n[실시간] 그래프 저장 완료: {save_path}")

# --- 메인 실행 흐름 ---
for coin in COINS:
    graph_dir = f"./6hour_graphs_{coin}_ema"
    os.makedirs(graph_dir, exist_ok=True)
    
    # 데이터 로드
    df = pd.read_parquet(f"./crypto_data/{coin}_1m.parquet")
    df_1m = df["Close"].resample("1min").last().dropna()
    test_start_ts = pd.Timestamp(TARGET_PERIOD_START)
    train_prices = df_1m.loc[: test_start_ts - pd.Timedelta(minutes=1)]
    test_data = df_1m.loc[test_start_ts : pd.Timestamp(TARGET_PERIOD_END)]

    # [초기화] 5년치 데이터로 SPM의 뼈대(Pattern Table) 구축
    print("[초기화] 패턴 구축 중...")
    patterns = build_initial_patterns(train_prices, test_start_ts, SCALES)

    all_results, live_buffer = [], []

    # 예측 루프: 1분마다 순차적 예측 및 갱신
    for i in tqdm(range(len(test_data)), desc=f"[{coin}] 예측 진행률"):
        current_ts = test_data.index[i]
        actual_price = test_data.iloc[i]
        prev_actual = test_data.iloc[i - 1] if i > 0 else train_prices.iloc[-1]

        # 6시간마다 시각화 실행
        if live_buffer and i % 360 == 0:
            process_6hour_results(live_buffer, coin, graph_dir)
            live_buffer = []

        # 최종 예측 신호 도출
        weighted_signal = get_weighted_signal(patterns, SCALES, current_ts, WEIGHTS)
        pred = prev_actual * np.exp(weighted_signal) # 현재가 * (1 + 수익률)

        all_results.append({"timestamp": current_ts, "actual": actual_price, "spm_ema": pred})
        live_buffer.append({"timestamp": current_ts, "actual": actual_price, "spm_ema": pred})

        # 실시간 데이터로 패턴 테이블 갱신 (Dynamic Learning)
        update_patterns_ema(patterns, SCALES, current_ts, prev_actual, actual_price, EMA_ALPHA)
        train_prices.loc[current_ts] = actual_price

    # 마지막 그래프 저장
    process_6hour_results(live_buffer, coin, graph_dir)
    print("\n완료.")