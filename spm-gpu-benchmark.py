import pandas as pd
import numpy as np
import cupy as cp
import glob
import time
import os

# 1. 데이터 준비 (메모리에 미리 다 올려둡니다)
print("데이터를 메모리에 로딩 중... (이건 벤치마크 시간 포함 X)")
data_dir = './stock_data'
all_files = glob.glob(os.path.join(data_dir, "*.parquet"))

# 테스트용 데이터 리스트 (RAM에 적재)
raw_data_list = []
max_len = 0

# 가장 긴 날짜 길이를 찾기 위해 미리 스캔 (행렬 크기 맞추기용)
for f in all_files:
    df = pd.read_parquet(f)
    raw_vals = df['Close'].values
    if len(raw_vals) > max_len:
        max_len = len(raw_vals)
    raw_data_list.append(raw_vals)

print(f"로딩 완료. 총 {len(raw_data_list)}개 종목. (최대 길이: {max_len})")
print("-" * 50)
print("GPU(CuPy) vs CPU(Numpy) 순수 연산 속도 대결 시작")
print("-" * 50)

# 테스트 구간
steps = [10, 50, 100, 500, 1000, 2000]
test_counts = [n for n in steps if n <= len(raw_data_list)]
if len(raw_data_list) not in test_counts:
    test_counts.append(len(raw_data_list))

cpu_results = {}
gpu_results = {}

for count in test_counts:
    # ---------------------------------------------------------
    # [준비] 1차원 리스트들을 2차원 행렬(Matrix)로 변환 (Padding)
    # ---------------------------------------------------------
    # GPU로 보내려면 직사각형 모양(Matrix)이어야 합니다.
    # 길이가 짧은 종목은 끝에 NaN(빈값)을 채워서 길이를 맞춥니다.
    target_list = raw_data_list[:count]
    
    # 2D Numpy 배열 생성 (Rows: 종목수, Cols: 날짜)
    matrix = np.full((count, max_len), np.nan, dtype=np.float32)
    for i, arr in enumerate(target_list):
        matrix[i, :len(arr)] = arr
    
    # ---------------------------------------------------------
    # [Round 1] CPU (Numpy) 연산 측정
    # ---------------------------------------------------------
    start_cpu = time.time()
    
    # CPU로 중앙값 계산 (행 방향)
    cpu_median = np.nanmedian(matrix, axis=0)
    
    end_cpu = time.time()
    cpu_time = end_cpu - start_cpu
    cpu_results[count] = cpu_time
    
    # ---------------------------------------------------------
    # [Round 2] GPU (CuPy) 연산 측정
    # ---------------------------------------------------------
    # 데이터를 GPU 메모리로 전송 (Host -> Device)
    # 이 시간도 포함할지 말지는 논문 전략에 따라 다르지만, 
    # '실시간 처리' 관점에서는 포함하는 게 맞습니다.
    
    start_gpu = time.time()
    
    # 1. GPU로 업로드
    gpu_matrix = cp.asarray(matrix)
    
    # 2. GPU로 중앙값 계산 (여기가 핵심!)
    gpu_median = cp.nanmedian(gpu_matrix, axis=0)
    
    # 3. 결과 대기 (GPU는 비동기라 동기화 필수)
    cp.cuda.Stream.null.synchronize()
    
    end_gpu = time.time()
    gpu_time = end_gpu - start_gpu
    gpu_results[count] = gpu_time

    # 결과 출력
    speedup = cpu_time / gpu_time if gpu_time > 0 else 0
    print(f"종목 {count:4d}개 | CPU: {cpu_time:.4f}초 | GPU: {gpu_time:.4f}초 | 🚀 {speedup:.1f}배 빠름")

print("-" * 50)
print(">>> 최종 결과 요약 (논문용 데이터) <<<")
print("종목수,CPU시간,GPU시간")
for count in test_counts:
    print(f"{count},{cpu_results[count]:.4f},{gpu_results[count]:.4f}")