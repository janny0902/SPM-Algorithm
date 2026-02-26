import FinanceDataReader as fdr
import pandas as pd
import os
from tqdm import tqdm

# 저장할 폴더 생성
if not os.path.exists('./stock_data'):
    os.makedirs('./stock_data')

# 1. 전 종목 리스트 가져오기
print("KRX 전 종목 리스트 다운로드 중...")
krx = fdr.StockListing('KRX')

# [수정된 부분] .head(100)을 제거하고 전체를 가져옵니다.
# 우선순위주(설정액 등)나 스팩(SPAC) 등을 제외하고 '알짜'만 모으고 싶다면
# 거래량이 좀 있는 것들로 필터링해도 되지만, 일단 '양'으로 승부합시다.
target_stocks = krx['Code'] 

print(f"총 {len(target_stocks)}개 전 종목 데이터를 수집합니다. (시간이 좀 걸립니다)")

# 2. 데이터 다운로드 및 저장
success_count = 0

for code in tqdm(target_stocks):
    try:
        # 이미 받아둔 파일이 있으면 건너뛰기 (시간 절약)
        file_path = f'./stock_data/{code}.parquet'
        if os.path.exists(file_path):
            success_count += 1
            continue

        # 2013년부터 10년치 데이터 (데이터가 너무 옛날 것까지 있으면 용량만 차지함)
        df = fdr.DataReader(code, '2013-01-01')
        
        # 거래일수가 500일 미만인 신규 상장주 등은 노이즈만 되니 패스
        if len(df) < 500:
            continue
            
        # Parquet 저장
        df.to_parquet(file_path)
        success_count += 1
        
    except Exception as e:
        # 상장폐지되거나 데이터 없는 종목은 쿨하게 패스
        continue

print(f"수집 완료! 총 {success_count}개 종목 파일이 준비되었습니다.")