import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error
import time
import os
import pickle
import warnings
from tqdm import tqdm

warnings.filterwarnings("ignore")

# --- Helper Functions ---
def mean_absolute_percentage_error(y_true, y_pred): 
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def get_score(pred, actual, prev):
    if pd.isna(pred) or pd.isna(actual) or pd.isna(prev): return 0
    real_dir = np.sign(float(actual) - float(prev))
    pred_dir = np.sign(float(pred) - float(prev))
    score = 1 if (real_dir == pred_dir and real_dir != 0) else 0
    move = abs(actual - prev)
    if move >= (prev * 0.0001):
        err = abs(pred - actual)
        if err / move <= 0.1: score += 3
        elif err / move <= 0.5: score += 2
    return score

# --- Main Simulation ---
coins = ['BTC_USDT', 'ETH_USDT']
target_period_start = "2026-01-01 00:00:00"
target_period_end = "2026-02-28 23:50:00"

for coin in coins:
    # --- 1. 데이터 및 체크포인트 준비 ---
    file_path = f'./crypto_data/{coin}_1m.parquet'
    checkpoint_path = f'./checkpoint_{coin}.pkl'
    if not os.path.exists(file_path):
        print(f"[{coin}] 데이터 파일이 없습니다. 수집기를 먼저 실행하세요.")
        continue

    print(f"\n{'='*100}\n📊 [{coin}] 시뮬레이션 시작 (기간: {target_period_start} ~ {target_period_end})\n{'='*100}")
    
    df = pd.read_parquet(file_path)
    df_10m = df['Close'].resample('10min').last().dropna()
    df_returns = np.log(df_10m / df_10m.shift(1)).dropna()

    test_start_ts = pd.Timestamp(target_period_start)
    test_end_ts = pd.Timestamp(target_period_end)
    
    # --- 2. 체크포인트 로드 또는 새로 시작 ---
    if os.path.exists(checkpoint_path):
        print(f"[{coin}] 중간 저장된 체크포인트 파일을 로드합니다...")
        with open(checkpoint_path, 'rb') as f:
            state = pickle.load(f)
        start_index = state['last_index'] + 1
        train_returns, test_data = state['train_returns'], state['test_data']
        sarima_train_subset, sarima_params = state['sarima_train_subset'], state['sarima_params']
        spm_train_times, spm_pred_times = state['spm_train_times'], state['spm_pred_times']
        sarima_train_times, sarima_pred_times = state['sarima_train_times'], state['sarima_pred_times']
        actual_prices, spm_preds, sarima_preds, timestamps = state['actual_prices'], state['spm_preds'], state['sarima_preds'], state['timestamps']
    else:
        print(f"[{coin}] 새로운 시뮬레이션을 시작합니다...")
        start_index = 0
        train_returns = df_returns.loc[:test_start_ts - pd.Timedelta(minutes=10)]
        test_data = df_10m.loc[test_start_ts:test_end_ts]
        spm_train_times, spm_pred_times, sarima_train_times, sarima_pred_times = [], [], [], []
        actual_prices, spm_preds, sarima_preds, timestamps = [], [], [], []
        
        # 최초 SARIMA 학습 (Warm Start를 위한 초기 파라미터 생성)
        print(f"[{coin}] SARIMA 모델 초기 학습 중... (시간이 소요됩니다)")
        sarima_train_subset = list(train_returns.iloc[-2000:].values)
        initial_model = SARIMAX(sarima_train_subset, order=(1, 1, 1)).fit(disp=False)
        sarima_params = initial_model.params
    
    if start_index >= len(test_data):
        print(f"[{coin}] 시뮬레이션이 이미 완료되었습니다.")
    else:
        # --- 3. 롤링 예측 시뮬레이션 루프 ---
        print(f"[{coin}] 총 {len(test_data)}개 중 {start_index}번째부터 롤링 예측을 이어갑니다...")
        
        for i in tqdm(range(start_index, len(test_data)), desc=f"[{coin}] 예측 진행률", initial=start_index, total=len(test_data)):
            current_ts = test_data.index[i]
            actual_price = test_data.iloc[i]
            prev_actual = df_10m.loc[current_ts - pd.Timedelta(minutes=10)]

            # (SPM 재학습/예측)
            start_time = time.time(); train_returns_temp = train_returns.to_frame(name='ret'); train_returns_temp['time'] = train_returns_temp.index.time; spm_master_pattern = train_returns_temp.groupby('time')['ret'].median(); spm_train_times.append(time.time() - start_time)
            start_time = time.time(); hist_ret = spm_master_pattern.get(current_ts.time(), 0); pred_spm = prev_actual * np.exp(hist_ret); spm_pred_times.append(time.time() - start_time)

            # (SARIMA 재학습/예측 with Warm Start)
            start_time = time.time(); sarima_model = SARIMAX(sarima_train_subset, order=(1, 1, 1)); sarima_fit = sarima_model.fit(start_params=sarima_params, disp=False); sarima_train_times.append(time.time() - start_time)
            start_time = time.time(); pred_sar_return = sarima_fit.forecast(steps=1)[0]; pred_sar = prev_actual * np.exp(pred_sar_return); sarima_pred_times.append(time.time() - start_time)
            sarima_params = sarima_fit.params # 다음 루프를 위해 파라미터 업데이트

            # (결과 기록 및 학습 데이터 업데이트)
            actual_prices.append(actual_price); spm_preds.append(pred_spm); sarima_preds.append(pred_sar); timestamps.append(current_ts)
            new_return = np.log(actual_price / prev_actual); train_returns[current_ts] = new_return
            sarima_train_subset.append(new_return)
            if len(sarima_train_subset) > 2000: sarima_train_subset.pop(0)

            # (체크포인트 저장)
            if i > 0 and i % 200 == 0:
                state = { 'last_index': i, 'train_returns': train_returns, 'test_data': test_data, 'sarima_train_subset': sarima_train_subset, 'sarima_params': sarima_params, 'spm_train_times': spm_train_times, 'spm_pred_times': spm_pred_times, 'sarima_train_times': sarima_train_times, 'sarima_pred_times': sarima_pred_times, 'actual_prices': actual_prices, 'spm_preds': spm_preds, 'sarima_preds': sarima_preds, 'timestamps': timestamps }
                with open(checkpoint_path, 'wb') as f: pickle.dump(state, f)

    # --- 4. 최종 결과 리포트 ---
    # (NaN 에러 방지) 결과 DataFrame 생성 및 NaN/inf 값 제거
    results_df = pd.DataFrame({'Actual': actual_prices, 'SPM': spm_preds, 'SARIMA': sarima_preds}, index=timestamps).replace([np.inf, -np.inf], np.nan).dropna()
    if len(results_df) == 0: print(f"[{coin}] 유효한 예측 결과가 없습니다. 에러를 확인해주세요."); continue
    
    total_spm_pts = sum(get_score(row['SPM'], row['Actual'], df_10m.loc[row.name - pd.Timedelta(minutes=10)]) for _, row in results_df.iterrows())
    total_sar_pts = sum(get_score(row['SARIMA'], row['Actual'], df_10m.loc[row.name - pd.Timedelta(minutes=10)]) for _, row in results_df.iterrows())
    
    spm_rmse = np.sqrt(mean_squared_error(results_df['Actual'], results_df['SPM'])); sar_rmse = np.sqrt(mean_squared_error(results_df['Actual'], results_df['SARIMA']))
    spm_mae = mean_absolute_error(results_df['Actual'], results_df['SPM']); sar_mae = mean_absolute_error(results_df['Actual'], results_df['SARIMA'])
    spm_mape = mean_absolute_percentage_error(results_df['Actual'], results_df['SPM']); sar_mape = mean_absolute_percentage_error(results_df['Actual'], results_df['SARIMA'])

    print(f"\n\n{'='*80}\n🏆 [{coin}] 최종 성능 평가 결과 (총 {len(results_df)} 스텝)\n{'='*80}"); print(f"{'평가 지표':<18} | {'SPM (제안 모델)':<25} | {'SARIMA (대조군)':<25}"); print("-" * 80)
    print(f"{'방향성 점수':<18} | {total_spm_pts:<25} | {total_sar_pts:<25}"); print(f"{'RMSE':<18} | {spm_rmse:<25.4f} | {sar_rmse:<25.4f}"); print(f"{'MAE':<18} | {spm_mae:<25.4f} | {sar_mae:<25.4f}"); print(f"{'MAPE (%)':<18} | {spm_mape:<25.4f} | {sar_mape:<25.4f}")
    
    print(f"\n\n{'='*80}\n⏱️ [{coin}] 모델별 연산 시간 통계 (초단위)\n{'='*80}"); print(f"{'시간 통계 (초)':<18} | {'SPM (제안 모델)':<25} | {'SARIMA (대조군)':<25}"); print("-" * 80)
    print(f"{'평균 재학습 시간':<18} | {np.mean(spm_train_times):<25.6f} | {np.mean(sarima_train_times):<25.6f}"); print(f"{'최소 재학습 시간':<18} | {np.min(spm_train_times):<25.6f} | {np.min(sarima_train_times):<25.6f}"); print(f"{'최대 재학습 시간':<18} | {np.max(spm_train_times):<25.6f} | {np.max(sarima_train_times):<25.6f}"); print("-" * 80)
    print(f"{'평균 예측 시간':<18} | {np.mean(spm_pred_times):<25.6f} | {np.mean(sarima_pred_times):<25.6f}"); print(f"{'최소 예측 시간':<18} | {np.min(spm_pred_times):<25.6f} | {np.min(sarima_pred_times):<25.6f}"); print(f"{'최대 예측 시간':<18} | {np.max(spm_pred_times):<25.6f} | {np.max(sarima_pred_times):<25.6f}"); print("=" * 80)

    # --- 5. 그래프 생성 ---
    plot_df_daily = results_df.resample('1D').last().dropna()
    plt.figure(figsize=(14, 7)); plt.plot(plot_df_daily.index, plot_df_daily['Actual'], color='black', label='Actual Price', linewidth=2); plt.plot(plot_df_daily.index, plot_df_daily['SPM'], color='red', label=f'SPM (RMSE: {spm_rmse:.2f})', linestyle='--'); plt.plot(plot_df_daily.index, plot_df_daily['SARIMA'], color='blue', label=f'SARIMA (RMSE: {sar_rmse:.2f})', linestyle=':'); plt.title(f"[{coin}] Algorithm Performance Comparison (Jan-Feb 2026, Daily View)", fontsize=15); plt.xlabel("Date"); plt.ylabel("Price (USDT)"); plt.legend(); plt.grid(True, alpha=0.3)
    save_filename = f'result_comparison_{coin}_rolling_optimized.png'; plt.savefig(save_filename); print(f"\n✅ 그래프가 '{save_filename}'로 저장되었습니다.")
    
    # 시뮬레이션 완료 후 체크포인트 파일 삭제
    if os.path.exists(checkpoint_path): os.remove(checkpoint_path)
