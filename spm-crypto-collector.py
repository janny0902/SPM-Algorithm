import ccxt  # 암호화폐 거래소 API 라이브러리
import pandas as pd
import time
import os
from datetime import datetime

# pip install ccxt pandas pyarrow fastparquet

# 1. 설정
symbols = ['BTC/USDT', 'ETH/USDT']  # 비트코인, 이더리움
timeframe = '1m'     # 1분봉
since_date = '2020-01-01 00:00:00'  # 데이터 시작일 (논문을 위해 장기간 수집)
limit = 1000  # 한 번 요청에 가져올 개수

exchange = ccxt.binance()
save_dir = './crypto_data'

if not os.path.exists(save_dir):
    os.makedirs(save_dir)

for symbol in symbols:
    # 타임스탬프 변환
    since = exchange.parse8601(since_date)
    all_candles = []
    
    # 파일명 생성 시 특수문자 제거
    safe_symbol = symbol.replace('/', '_')
    file_path = f"{save_dir}/{safe_symbol}_{timeframe}.parquet"
    
    print(f"[{symbol}] {timeframe} 데이터 수집 시작... ({since_date} ~ 현재)")
    
    while True:
        try:
            # 데이터 요청
            candles = exchange.fetch_ohlcv(symbol, timeframe, since, limit)
            
            if len(candles) == 0:
                break
                
            all_candles += candles
            
            # 마지막 데이터의 시간으로 갱신
            last_time = candles[-1][0]
            since = last_time + 60000  # 1분(60000ms) 더하기
            
            # 진행상황 출력 (10번 요청마다 한 번씩만 출력)
            if len(all_candles) % (limit * 10) == 0:
                last_date_str = datetime.fromtimestamp(last_time / 1000).strftime('%Y-%m-%d %H:%M')
                print(f"[{symbol}] 수집 중... 현재 날짜: {last_date_str} (총 {len(all_candles)}개)")
            
            # 최신 데이터까지 왔으면 종료
            if last_time >= exchange.milliseconds() - 60000:
                break
                
            # API 제한 방지 (잠깐 쉬기)
            time.sleep(0.1)
            
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(5) # 에러나면 5초 쉬었다 다시

    # 저장
    if len(all_candles) > 0:
        df = pd.DataFrame(all_candles, columns=['Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
        df['Datetime'] = pd.to_datetime(df['Timestamp'], unit='ms')
        df.set_index('Datetime', inplace=True)
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
        
        df.to_parquet(file_path)
        print(f"[{symbol}] 수집 완료! 저장 경로: {file_path}")
        print(f"[{symbol}] 총 데이터 개수: {len(df)}개\n")
    else:
        print(f"[{symbol}] 수집된 데이터가 없습니다.\n")
