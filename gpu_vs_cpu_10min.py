import numpy as np
import cupy as cp
import time

def run_benchmark():
    # ==========================================
    # 1. 데이터 설정 (2,634종목 x 1년치 10분봉)
    # ==========================================
    n_stocks = 2634             # 종목 수
    n_days = 250                # 1년 영업일
    bars_per_day = 39           # 10분봉 개수 (09:00~15:30 = 6시간 30분)
    
    total_elements = n_stocks * n_days * bars_per_day
    data_size_mb = (total_elements * 8) / (1024 * 1024) # Float64 기준 용량

    print(f"\n[ 🔥 벤치마크 조건 설정 ]")
    print(f"- 종목 수: {n_stocks:,}개")
    print(f"- 데이터: 10분봉 기준 1년치 ({n_days}일 x {bars_per_day}봉)")
    print(f"- 총 데이터 포인트: {total_elements:,} 행")
    print(f"- 데이터 크기: 약 {data_size_mb:.2f} MB")
    print("="*50)

    # 랜덤 데이터 생성 (CPU 메모리)
    print("1. 🎲 데이터 생성 중 (CPU RAM)...")
    cpu_data = np.random.rand(total_elements).reshape(n_stocks, -1)
    print("   -> 생성 완료!")

    # ==========================================
    # 2. CPU (NumPy) 연산 측정
    # ==========================================
    print("\n2. 🐢 CPU (NumPy) 연산 시작...")
    start_cpu = time.time()
    
    # 복합 연산: (가격 * 1.01) + (가격^2) - 평균
    res_cpu = (cpu_data * 1.01) + (cpu_data ** 2) - np.mean(cpu_data)
    
    end_cpu = time.time()
    time_cpu = end_cpu - start_cpu
    print(f"   -> 완료 시간: {time_cpu:.5f} 초")

    # ==========================================
    # 3. GPU (CuPy) 연산 측정
    # ==========================================
    print("\n3. 🚀 GPU (CuPy) 연산 시작...")
    
    # [중요] Warm-up (첫 실행 오버헤드 제거)
    cp.array([1.0]) * 2.0 
    cp.cuda.Device().synchronize()

    start_gpu = time.time()

    # 1) 데이터 이동 (RAM -> VRAM) : 실제 상황 반영
    gpu_data = cp.asarray(cpu_data)
    
    # 2) 복합 연산 수행
    res_gpu = (gpu_data * 1.01) + (gpu_data ** 2) - cp.mean(gpu_data)
    
    # [중요] 동기화 (연산 끝날 때까지 대기)
    cp.cuda.Device().synchronize()
    
    end_gpu = time.time()
    time_gpu = end_gpu - start_gpu
    print(f"   -> 완료 시간: {time_gpu:.5f} 초 (데이터 이동 시간 포함)")

    # ==========================================
    # 4. 결과 리포트
    # ==========================================
    speedup = time_cpu / time_gpu
    print("\n" + "="*50)
    print(f"📊 [ 최종 결과 리포트 ]")
    print(f"CPU 소요시간 : {time_cpu:.5f} 초")
    print(f"GPU 소요시간 : {time_gpu:.5f} 초")
    print(f"----------------------------------")
    print(f"🏆 GPU가 CPU보다 [ {speedup:.2f} 배 ] 빠릅니다!")
    print("="*50 + "\n")

if __name__ == "__main__":
    run_benchmark()