import pandas as pd
import glob
import time
import os

# 1. 데이터 파일 목록 가져오기
data_dir = './stock_data'
all_files = glob.glob(os.path.join(data_dir, "*.parquet"))

# 데이터가 너무 적으면 테스트가 안 되니 체크
if len(all_files) == 0:
    print("Error: 데이터 파일이 없습니다. 1단계 코드를 먼저 실행해주세요!")
    exit()

print(f"총 {len(all_files)}개의 데이터 파일을 찾았습니다.")
print("CPU 벤치마크 시작... (종목 수가 많으면 시간이 좀 걸립니다)")
print("-" * 50)

# 2. 테스트할 종목 수 구간 설정 (논문 그래프용 X축)
# 가지고 있는 파일 수에 맞춰서 자동으로 조절됩니다.
# 예: 100개 파일이 있다면 -> [10, 30, 50, 100]
max_files = len(all_files)
steps = [10, 50, 100, 500, 1000, 2000]
test_counts = [n for n in steps if n <= max_files]

# 만약 파일이 2000개가 안 되면, 가진 최대 개수도 마지막에 추가
if max_files not in test_counts:
    test_counts.append(max_files)

results = {}

# 3. 벤치마크 루프
for count in test_counts:
    target_files = all_files[:count]
    
    # --- 타이머 시작 ---
    start_time = time.time()
    
    # (A) 데이터 로딩 & 병합 (Memory I/O)
    # Pandas는 보통 데이터를 하나로 합쳐서 처리합니다.
    df_list = []
    for f in target_files:
        df = pd.read_parquet(f)
        # 필요한 컬럼만 추출 (종가)
        df = df[['Close']] 
        # 날짜 인덱스에서 '월-일' 추출 (계절성 분석용)
        df['MMDD'] = df.index.strftime('%m-%d')
        df_list.append(df)
    
    combined_df = pd.concat(df_list)
    
    # (B) 중앙값 연산 (Computation)
    # '월-일'별로 묶어서 중앙값 계산 (SPM의 핵심 로직을 CPU로 구현)
    # 이 부분이 종목이 늘어날수록 엄청 느려집니다.
    spm_result = combined_df.groupby('MMDD')['Close'].median()
    
    # --- 타이머 종료 ---
    end_time = time.time()
    elapsed = end_time - start_time
    
    results[count] = elapsed
    print(f"[CPU] 종목 수: {count:4d}개 | 소요 시간: {elapsed:.4f}초")

print("-" * 50)
print(">>> 결과 요약 (이걸 엑셀에 붙여넣으세요) <<<")
print("종목수,소요시간(초)")
for count, time_sec in results.items():
    print(f"{count},{time_sec:.4f}")