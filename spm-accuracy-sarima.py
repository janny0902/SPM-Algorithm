# --------------------------------------------------------------------------
# SPM (Seasonal Pattern Mapping) vs SARIMA 비교 분석 스크립트 (v7.1 - 최종본 상세 주석)
# --------------------------------------------------------------------------
# 작성자: Roo (AI Software Engineer)
# 최종 수정일: 2026-02-28
#
# v7.1 변경사항:
# - SPM 모델이 이전 값을 그대로 예측하던 치명적인 버그 수정.
# - 사용자의 요청에 따라, 모든 주요 코드 라인에 역할/목적을 설명하는 상세 주석 추가.
# --------------------------------------------------------------------------

# --- 1. 라이브러리 임포트 ---
# 주석: 데이터 분석, 모델링, 시각화 등에 필요한 도구들을 불러옵니다.
import pandas as pd  # 데이터프레임(표 형태의 데이터)을 다루기 위한 필수 라이브러리. Excel과 유사한 데이터 구조를 제공.
import numpy as np  # 수치 계산, 특히 배열(행렬) 연산을 위한 라이브러리. Pandas의 기반이 되기도 함.
import matplotlib.pyplot as plt  # 데이터 시각화(그래프)를 위한 라이브러리.
from statsmodels.tsa.statespace.sarimax import SARIMAX  # SARIMA 모델 클래스를 불러옴.
from sklearn.metrics import mean_squared_error, mean_absolute_error  # 모델 성능 평가 지표(RMSE, MAE)를 쉽게 계산해주는 함수.
import time  # 코드의 특정 구간이 실행되는 데 걸리는 시간을 측정하기 위해 사용.
import os  # 운영체제와 상호작용(폴더 생성, 파일 경로 설정, 파일 삭제 등)을 위한 라이브러리.
import pickle  # 파이썬 객체(리스트, 딕셔너리 등)를 형태 그대로 파일에 저장하거나 불러올 때 사용. 체크포인트 기능의 핵심.
import warnings  # 불필요한 경고 메시지를 무시하기 위한 라이브러리.
from tqdm import tqdm  # 반복문의 진행 상황을 시각적으로 보여주는 라이브러리 (진행률 바).
import csv # 텍스트 파일을 콤마(,)로 구분된 형식(CSV)으로 쉽게 쓰고 읽게 해주는 라이브러리.

# 주석: SARIMA 모델의 복잡한 연산 중 발생하는 수렴 실패 등의 경고 메시지를 숨겨서, 터미널 출력을 깔끔하게 유지합니다.
warnings.filterwarnings("ignore")


# --- 2. 보조 함수 정의 ---
# 주석: 코드의 다른 부분에서 반복적으로 사용되는 특정 기능들을 별도의 함수로 미리 만들어 둡니다. 코드의 가독성과 재사용성을 높여줍니다.

def mean_absolute_percentage_error(y_true, y_pred):
    """MAPE(평균 절대 백분율 오차) 계산 함수"""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def get_score(pred, actual, prev):
    """방향성 예측 점수 계산 함수"""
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

def process_daily_results(daily_buffer, coin_name, graph_output_dir):
    """하루치 시뮬레이션 결과를 결산하고 로그 출력 및 그래프를 생성하는 함수"""
    if not daily_buffer: return
    day_str = daily_buffer[0]['timestamp'].strftime('%Y-%m-%d')
    print(f"\n\n--- 🗓️ 일일 결산 ({day_str}) ---")
    daily_df = pd.DataFrame(daily_buffer).set_index('timestamp')
    sarima_failures = daily_df['sarima_pred'].isna().sum()
    print(f"SARIMA 예측 실패: {sarima_failures} / {len(daily_df)} 회")
    valid_daily_df = daily_df.dropna()
    
    if len(valid_daily_df) > 1:
        spm_rmse = np.sqrt(mean_squared_error(valid_daily_df['actual'], valid_daily_df['spm_pred']))
        sar_rmse = np.sqrt(mean_squared_error(valid_daily_df['actual'], valid_daily_df['sarima_pred']))
        print(f"일일 RMSE: SPM={spm_rmse:.2f}, SARIMA={sar_rmse:.2f}")

        plt.figure(figsize=(14, 7))
        plt.plot(valid_daily_df.index, valid_daily_df['actual'], color='black', label='Actual Price', linewidth=1.5, marker='o', markersize=3)
        plt.plot(valid_daily_df.index, valid_daily_df['spm_pred'], color='red', label=f'SPM (RMSE: {spm_rmse:.2f})', linestyle='--', marker='x', markersize=3)
        plt.plot(valid_daily_df.index, valid_daily_df['sarima_pred'], color='blue', label=f'SARIMA (RMSE: {sar_rmse:.2f})', linestyle=':', marker='+', markersize=3)
        plt.title(f"[{coin_name}] 10-Minutely Performance ({day_str})", fontsize=15)
        plt.xlabel("Time")
        plt.ylabel("Price (USDT)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        save_filename = os.path.join(graph_output_dir, f'{day_str}.png')
        plt.savefig(save_filename)
        plt.close()
        print(f"그래프 저장 완료: {save_filename}")
    else:
        print("유효한 데이터가 부족하여 일일 그래프를 생성할 수 없습니다.")
    print("----------------------------------\n")

# --- 3. 시뮬레이션 환경 설정 ---
COINS = ['BTC_USDT', 'ETH_USDT']
TARGET_PERIOD_START = "2026-01-01 00:00:00"
TARGET_PERIOD_END = "2026-02-28 23:50:00"

# --- 4. 메인 시뮬레이션 루프 ---
for coin in COINS:
    # --- 4.1. 파일 및 경로 설정 ---
    file_path = f'./crypto_data/{coin}_1m.parquet'
    checkpoint_path = f'./checkpoint_{coin}.pkl'
    graph_dir = f'./daily_graphs_{coin}'
    log_file_path = f'sarima_failures_{coin}.csv'

    if not os.path.exists(file_path):
        print(f"[{coin}] 데이터 파일이 없습니다."); continue
    os.makedirs(graph_dir, exist_ok=True)
    print(f"\n{'='*100}\n📊 [{coin}] 시뮬레이션 시작\n{'='*100}")
    
    # --- 4.2. 데이터 전처리 ---
    df = pd.read_parquet(file_path)
    df_10m = df['Close'].resample('10min').last().dropna()
    df_returns = np.log(df_10m / df_10m.shift(1)).dropna()
    test_start_ts = pd.Timestamp(TARGET_PERIOD_START)
    
    # --- 4.3. 체크포인트 로드 또는 새로 시작 ---
    if os.path.exists(checkpoint_path):
        print(f"[{coin}] 중간 저장된 체크포인트 파일을 로드합니다...")
        with open(checkpoint_path, 'rb') as f: state = pickle.load(f)
        start_index = state['last_index'] + 1
        train_returns, test_data = state['train_returns'], state['test_data']
        sarima_train_subset, sarima_params = state['sarima_train_subset'], state['sarima_params']
        (spm_train_times, spm_pred_times, sarima_train_times, sarima_pred_times) = state['times']
        (all_results) = state['all_results']
        (failure_reports, success_volatilities) = state['forensics']
    else:
        print(f"[{coin}] 새로운 시뮬레이션을 시작합니다...")
        start_index = 0
        train_returns = df_returns.loc[:test_start_ts - pd.Timedelta(minutes=10)]
        test_data = df_10m.loc[test_start_ts:pd.Timestamp(TARGET_PERIOD_END)]
        spm_train_times, spm_pred_times, sarima_train_times, sarima_pred_times = [], [], [], []
        all_results, failure_reports, success_volatilities = [], [], []
        
        if os.path.exists(log_file_path): os.remove(log_file_path)
        with open(log_file_path, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(['timestamp', 'error_message', 'volatility'])

        print(f"[{coin}] SARIMA 모델 초기 학습 중...")
        sarima_train_subset = list(train_returns.iloc[-2000:].values)
        initial_model = SARIMAX(sarima_train_subset, order=(1, 1, 1)).fit(disp=False)
        sarima_params = initial_model.params
    
    # --- 4.4. 롤링 예측(Rolling Forecast) 시뮬레이션 ---
    if start_index >= len(test_data):
        print(f"[{coin}] 시뮬레이션이 이미 완료되었습니다.")
    else:
        print(f"[{coin}] 총 {len(test_data)}개 중 {start_index}번째부터 롤링 예측을 이어갑니다...")
        daily_results_buffer = []
        
        for i in tqdm(range(start_index, len(test_data)), desc=f"[{coin}] 예측 진행률", initial=start_index, total=len(test_data)):
            current_ts = test_data.index[i]
            
            if daily_results_buffer and current_ts.date() != daily_results_buffer[-1]['timestamp'].date():
                process_daily_results(daily_results_buffer, coin, graph_dir)
                daily_results_buffer = []

            actual_price = test_data.iloc[i]
            prev_actual = df_10m.loc[current_ts - pd.Timedelta(minutes=10)]

            # --- SPM 모델 재학습 ---
            train_start_time = time.time()
            # 주석: 현재까지 누적된 모든 학습용 수익률(train_returns)을 임시 데이터프레임으로 만듭니다.
            train_returns_temp = train_returns.to_frame(name='ret')
            # 주석: 데이터프레임의 인덱스(DatetimeIndex)에서 시간 정보(time)만 추출하여 새로운 'time' 열을 만듭니다.
            train_returns_temp['time'] = train_returns_temp.index.time
            # 주석: 'time' 열을 기준으로 데이터를 그룹화하고(groupby), 각 그룹의 'ret'(수익률) 값들의 중앙값(median)을 계산합니다.
            #      이것이 SPM의 핵심인 '시간대별 역사적 패턴' 테이블입니다.
            spm_master_pattern = train_returns_temp.groupby('time')['ret'].median()
            # 주석: 재학습에 걸린 시간을 기록합니다.
            spm_train_times.append(time.time() - train_start_time)
            
            # --- SPM 모델 예측 ---
            pred_start_time = time.time()
            # 주석: .get(key, default)는 딕셔너리처럼 특정 키(현재 시간)의 값을 가져옵니다. 만약 키가 존재하지 않으면 기본값(0)을 반환합니다.
            hist_ret = spm_master_pattern.get(current_ts.time(), 0)
            # 주석: SPM 예측 공식을 적용합니다. 예측가 = 이전 실제가 * exp(역사적 로그 수익률)
            pred_spm = prev_actual * np.exp(hist_ret)
            # 주석: 예측에 걸린 시간을 기록합니다.
            spm_pred_times.append(time.time() - pred_start_time)

            # (SARIMA)
            sarima_failed = False
            error_message = ""
            train_start_time = time.time()
            try:
                sarima_fit = SARIMAX(sarima_train_subset, order=(1, 1, 1)).fit(start_params=sarima_params, disp=False)
                sarima_train_times.append(time.time() - train_start_time)
                
                pred_start_time = time.time()
                pred_sar_return = sarima_fit.forecast(steps=1)[0]
                pred_sar = prev_actual * np.exp(pred_sar_return)
                sarima_pred_times.append(time.time() - pred_start_time)
                
                if not np.isfinite(pred_sar):
                    sarima_failed = True
                    error_message = "Silent Failure: Forecast returned non-finite value (NaN or inf)"
                else:
                    sarima_params = sarima_fit.params
                    success_volatilities.append(np.std(sarima_train_subset[-20:]))

            except Exception as e:
                sarima_failed = True
                error_message = str(e)
                if 'train_start_time' in locals(): sarima_train_times.append(time.time() - train_start_time)
                sarima_pred_times.append(0)

            if sarima_failed:
                pred_sar = np.nan
                failure_report = {"timestamp": current_ts, "error": error_message, "volatility": np.std(sarima_train_subset[-20:])}
                failure_reports.append(failure_report)
                with open(log_file_path, 'a', newline='', encoding='utf-8') as f:
                    csv.writer(f).writerow([failure_report['timestamp'], failure_report['error'], failure_report['volatility']])

            step_result = {"timestamp": current_ts, "actual": actual_price, "spm_pred": pred_spm, "sarima_pred": pred_sar}
            all_results.append(step_result)
            daily_results_buffer.append(step_result)

            new_return = np.log(actual_price / prev_actual); train_returns.loc[current_ts] = new_return
            sarima_train_subset.append(new_return)
            if len(sarima_train_subset) > 2000: sarima_train_subset.pop(0)

            if i > 0 and i % 200 == 0:
                state = { 'last_index': i, 'train_returns': train_returns, 'test_data': test_data, 'sarima_train_subset': sarima_train_subset, 'sarima_params': sarima_params, 'times': (spm_train_times, spm_pred_times, sarima_train_times, sarima_pred_times), 'all_results': all_results, 'forensics': (failure_reports, success_volatilities) }
                with open(checkpoint_path, 'wb') as f: pickle.dump(state, f)
        
        process_daily_results(daily_results_buffer, coin, graph_dir)

    # --- 4.5. 최종 종합 리포트 ---
    results_df = pd.DataFrame(all_results).set_index('timestamp').replace([np.inf, -np.inf], np.nan).dropna()
    if len(results_df) == 0: print(f"[{coin}] 유효한 예측 결과가 없습니다."); continue
    
    total_spm_pts = sum(get_score(row['spm_pred'], row['actual'], df_10m.loc[row.name - pd.Timedelta(minutes=10)]) for _, row in results_df.iterrows())
    total_sar_pts = sum(get_score(row['sarima_pred'], row['actual'], df_10m.loc[row.name - pd.Timedelta(minutes=10)]) for _, row in results_df.iterrows())
    spm_rmse = np.sqrt(mean_squared_error(results_df['actual'], results_df['spm_pred'])); sar_rmse = np.sqrt(mean_squared_error(results_df['actual'], results_df['sarima_pred']))
    spm_mae = mean_absolute_error(results_df['actual'], results_df['spm_pred']); sar_mae = mean_absolute_error(results_df['actual'], results_df['sarima_pred'])
    spm_mape = mean_absolute_percentage_error(results_df['actual'], results_df['spm_pred']); sar_mape = mean_absolute_percentage_error(results_df['actual'], results_df['sarima_pred'])

    print(f"\n\n{'='*80}\n🏆 [{coin}] 최종 종합 성능 평가 (총 {len(results_df)}/{len(test_data)} 스텝 성공)\n{'='*80}")
    print(f"{'평가 지표':<18} | {'SPM (제안 모델)':<25} | {'SARIMA (대조군)':<25}"); print("-" * 80)
    print(f"{'방향성 점수':<18} | {total_spm_pts:<25} | {total_sar_pts:<25}"); print(f"{'RMSE':<18} | {spm_rmse:<25.4f} | {sar_rmse:<25.4f}"); print(f"{'MAE':<18} | {spm_mae:<25.4f} | {sar_mae:<25.4f}"); print(f"{'MAPE (%)':<18} | {spm_mape:<25.4f} | {sar_mape:<25.4f}")
    
    if spm_train_times:
        print(f"\n\n{'='*80}\n⏱️ [{coin}] 모델별 연산 시간 통계 (초단위)\n{'='*80}"); print(f"{'시간 통계 (초)':<18} | {'SPM (제안 모델)':<25} | {'SARIMA (대조군)':<25}"); print("-" * 80)
        print(f"{'평균 재학습 시간':<18} | {np.mean(spm_train_times):<25.6f} | {np.mean(sarima_train_times):<25.6f}"); print(f"{'최소 재학습 시간':<18} | {np.min(spm_train_times):<25.6f} | {np.min(sarima_train_times):<25.6f}"); print(f"{'최대 재학습 시간':<18} | {np.max(spm_train_times):<25.6f} | {np.max(sarima_train_times):<25.6f}"); print("-" * 80)
        print(f"{'평균 예측 시간':<18} | {np.mean(spm_pred_times):<25.6f} | {np.mean(sarima_pred_times):<25.6f}"); print(f"{'최소 예측 시간':<18} | {np.min(spm_pred_times):<25.6f} | {np.min(sarima_pred_times):<25.6f}"); print(f"{'최대 예측 시간':<18} | {np.max(spm_pred_times):<25.6f} | {np.max(sarima_pred_times):<25.6f}"); print("=" * 80)

    if failure_reports:
        failure_df = pd.DataFrame(failure_reports)
        avg_fail_vol = failure_df['volatility'].mean()
        avg_success_vol = np.mean(success_volatilities) if success_volatilities else 0
        print(f"\n\n{'='*80}\n🕵️ [{coin}] SARIMA 예측 실패 포렌식 분석 결과\n{'='*80}")
        print(f"총 {len(test_data)}번의 예측 중 {len(failure_reports)}번 실패 ({len(failure_reports)/len(test_data)*100:.2f}%)")
        if avg_success_vol > 0:
            print(f"  - 성공 시 평균 변동성(std): {avg_success_vol:.6f}")
            print(f"  - 실패 시 평균 변동성(std): {avg_fail_vol:.6f}")
            print(f"  >> 결론: 실패 시 변동성이 성공 시보다 약 {avg_fail_vol/avg_success_vol:.2f}배 높았습니다.")
        else:
             print(f"  - 실패 시 평균 변동성(std): {avg_fail_vol:.6f}")
        print(f"\n가장 변동성이 높았던 실패 사례 Top 3:")
        top_failures = failure_df.sort_values(by='volatility', ascending=False).head(3)
        for _, row in top_failures.iterrows(): print(f"  - 시간: {row['timestamp']}, 변동성: {row['volatility']:.6f}")
        print("="*80)

    print(f"\n✅ [{coin}] 모든 작업이 완료되었습니다.")
    
    if os.path.exists(checkpoint_path): os.remove(checkpoint_path)
