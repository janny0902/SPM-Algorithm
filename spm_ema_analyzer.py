# --------------------------------------------------------------------------
# SPM-EMA Analyzer: 실행 및 성능 평가 모듈
# --------------------------------------------------------------------------
# spm_core.py에 정의된 핵심 알고리즘을 사용하여 시뮬레이션을 수행합니다.
# 동적 가중치 변화와 요일별 활성도 적용 결과를 확인합니다.
# --------------------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import os
import warnings
from tqdm import tqdm

# [중요] 핵심 알고리즘 모듈 임포트
from spm_core import SPM_Core

warnings.filterwarnings("ignore")

# --- 설정 ---
COINS = ["BTC_USDT", "ETH_USDT"]
TARGET_PERIOD_START = "2026-01-01 00:00:00"
TARGET_PERIOD_END = "2026-01-03 23:50:00"

def process_6hour_results(buffer: list, coin_name: str, output_dir: str) -> None:
    """
    6시간 단위 그래프 저장.
    시장 상태(Regime)를 그래프 제목에 표시하여 동적 가중치 작동 여부를 확인합니다.
    """
    if not buffer:
        return
    df = pd.DataFrame(buffer).set_index("timestamp")
    start_time = df.index.min()
    end_time = df.index.max()
    time_str = start_time.strftime("%Y-%m-%d_%H%M")
    
    rmse = np.sqrt(mean_squared_error(df["actual"], df["pred"]))
    
    # 가장 빈번하게 나타난 시장 상태(Regime) 확인
    dominant_regime = df["regime"].mode()[0] if not df["regime"].empty else "Unknown"

    # 1분 보정: pred가 1분 선행해 보이므로 x축 +1분 이동하여 actual과 같은 시점에 정렬
    pred_x = df.index + pd.Timedelta(minutes=1)
    
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df["actual"], color="black", label="Actual Price", linewidth=2)
    plt.plot(pred_x, df["pred"].values, color="green", label=f"SPM-EMA (RMSE: {rmse:.2f})", linestyle="-")
    
    plt.title(f"[{coin_name}] {start_time.strftime('%H:%M')}~{end_time.strftime('%H:%M')} | Regime: {dominant_regime}", fontsize=15)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 하단에 요일별 활성도 Multiplier 표시 (텍스트)
    avg_mult = df["act_mult"].mean()
    plt.figtext(0.5, 0.01, f"Avg Day Activity Multiplier: {avg_mult:.3f}", ha="center", fontsize=10, color="blue")

    save_path = os.path.join(output_dir, f"{time_str}.png")
    plt.savefig(save_path)
    plt.close()
    print(f"\n[그래프 저장] {save_path} (Regime: {dominant_regime})")


# --- 메인 ---
for coin in COINS:
    graph_dir = f"./6hour_graphs_{coin}_ema"
    os.makedirs(graph_dir, exist_ok=True)

    print(f"\n{'='*80}\n📊 [{coin}] SPM-EMA 시뮬레이션 (동적 가중치 + 요일 활성도 적용)\n{'='*80}")

    file_path = f"./crypto_data/{coin}_1m.parquet"
    if not os.path.exists(file_path):
        print(f"[{coin}] 데이터 파일 없음: {file_path}")
        continue

    df = pd.read_parquet(file_path)
    df_1m = df["Close"].resample("1min").last().dropna()
    test_start_ts = pd.Timestamp(TARGET_PERIOD_START)
    train_prices = df_1m.loc[: test_start_ts - pd.Timedelta(minutes=1)]
    test_data = df_1m.loc[test_start_ts : pd.Timestamp(TARGET_PERIOD_END)]

    # 1) SPM 모델 초기화 및 학습
    print("[초기화] SPM 모델 생성 및 초기 패턴 학습 중...")
    spm = SPM_Core(ema_alpha=0.999)
    spm.build_initial_patterns(train_prices, test_start_ts)
    print("[초기화] 완료. 예측 루프 시작.")

    all_results = []
    live_buffer = []
    
    # 동적 가중치 계산을 위한 최근 가격 버퍼 (최근 60분)
    recent_prices_buffer = train_prices.iloc[-60:].copy()

    for i in tqdm(range(len(test_data)), desc=f"[{coin}] 예측 진행률"):
        current_ts = test_data.index[i]
        actual_price = test_data.iloc[i]
        prev_actual = test_data.iloc[i - 1] if i > 0 else train_prices.iloc[-1]

        if live_buffer and i % 360 == 0:
            process_6hour_results(live_buffer, coin, graph_dir)
            live_buffer = []

        # 2) 예측 수행 (동적 가중치 내부 자동 계산)
        # recent_prices_buffer를 넘겨주어 시장 상태를 판단하게 함
        pred_result = spm.predict(current_ts, prev_actual, recent_prices_buffer)
        
        pred_price = pred_result["pred_price"]
        regime = pred_result["regime"]
        act_mult = pred_result["activity_multiplier"]

        # 결과 저장
        record = {"timestamp": current_ts, "actual": actual_price, "pred": pred_price, "regime": regime, "act_mult": act_mult}
        all_results.append(record)
        live_buffer.append(record)

        # 3) 실시간 업데이트 (EMA) 및 버퍼 갱신
        spm.update_patterns(current_ts, prev_actual, actual_price)
        
        recent_prices_buffer.loc[current_ts] = actual_price
        if len(recent_prices_buffer) > 60:
            recent_prices_buffer = recent_prices_buffer.iloc[1:]

    process_6hour_results(live_buffer, coin, graph_dir)

    results_df = pd.DataFrame(all_results).set_index("timestamp").dropna()
    if len(results_df) > 1:
        rmse = np.sqrt(mean_squared_error(results_df["actual"], results_df["pred"]))
        print(f"\n{'='*80}\n🏆 [{coin}] SPM-EMA 최종 결과\n{'='*80}")
        print(f"{'모델':<20} | {'RMSE':<15}")
        print("-" * 40)
        print(f"{'SPM-EMA (Dynamic)':<20} | {rmse:<15.4f}")
        print("=" * 80)

print("\n완료.")
