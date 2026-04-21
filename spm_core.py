# --------------------------------------------------------------------------
# SPM Core Algorithm (spm_core.py)
# --------------------------------------------------------------------------
# 이 파일은 SPM(Seasonal Pattern Mapping)의 핵심 로직을 정의합니다.
# 논문 투고용으로 알고리즘의 각 단계가 명확히 분리되어 있으며,
# 시장 상황에 따른 '동적 가중치(Dynamic Weighting)'와 '요일별 활성도' 분석이 포함됩니다.
# --------------------------------------------------------------------------

import pandas as pd
import numpy as np
from datetime import time as dt_time

class SPM_Core:
    """
    SPM (Seasonal Pattern Mapping) 알고리즘의 핵심 클래스.
    다중 스케일 패턴 학습, 동적 가중치 조정, EMA 기반 적응형 업데이트를 수행합니다.
    """

    def __init__(self, ema_alpha=0.999):
        # EMA 학습률 (0.999: 과거 패턴 99.9% 유지, 신규 데이터 0.1% 반영)
        # 논문에서는 'Adaptive Forgetting Factor'로 기술 가능
        self.ema_alpha = ema_alpha
        
        # 패턴 저장소 (Dictionary 형태)
        self.patterns = {}
        
        # 요일별 시장 활성도(변동성)를 저장하는 테이블
        self.day_activity_map = {} 

        # --- 계층적 스케일 정의 (Hierarchical Scales) ---
        # 논문에서 'Multi-Resolution Time Analysis'로 설명
        self.scales = [
            # [장기] 거시적 경제 흐름 및 계절성
            {"name": "3Y", "lookback": pd.DateOffset(years=3), "resample": "ME", "season_unit": "month"},
            {"name": "1Y", "lookback": pd.DateOffset(years=1), "resample": "W-SUN", "season_unit": "weekofyear"},
            
            # [중기] 요일별 패턴 및 주간 흐름 (사용자 요청: 요일 스케일 명시화)
            {"name": "DayOfWeek", "lookback": pd.DateOffset(months=6), "resample": "D", "season_unit": "dayofweek"},
            
            # [단기] 일중 시간대별 패턴 (Intraday Patterns)
            {"name": "1M", "lookback": pd.DateOffset(months=1), "resample": "h", "season_unit": "hour"},
            {"name": "6H", "lookback": pd.DateOffset(hours=6), "resample": "10min", "season_unit": "time"},
            
            # [초단기] 시장 미시구조 (Market Microstructure)
            {"name": "1H", "lookback": pd.DateOffset(hours=1), "resample": "1min", "season_unit": "time"},
            {"name": "30M", "lookback": pd.DateOffset(minutes=30), "resample": "1min", "season_unit": "time"},
            {"name": "10M", "lookback": pd.DateOffset(minutes=10), "resample": "1min", "season_unit": "time"},
        ]

        # 기본 가중치 (Base Weights) - 초기값
        self.base_weights = {
            "3Y": 0.05, "1Y": 0.10, 
            "DayOfWeek": 0.15, "1M": 0.15, "6H": 0.15, 
            "1H": 0.15, "30M": 0.15, "10M": 0.10
        }

    def _get_season_key(self, scale: dict, ts: pd.Timestamp):
        """
        주어진 타임스탬프(ts)를 해당 스케일의 '시즌 키'로 변환합니다.
        예: 1월 -> 1, 월요일 -> 0, 14시 30분 -> 14:30
        """
        unit = scale["season_unit"]
        if unit == "month": return ts.month
        if unit == "weekofyear": return ts.isocalendar().week
        if unit == "dayofweek": return ts.dayofweek
        if unit == "hour": return ts.hour
        if unit == "time":
            # 리샘플링 단위에 맞춰 시간 키 생성 (예: 10분 단위면 14:34 -> 14:30)
            resample = scale["resample"]
            if resample == "1min": return ts.floor("1min").time()
            if resample == "10min": return ts.floor("10min").time()
            if resample == "h": return ts.floor("h").time()
            return ts.floor("1min").time()
        return None

    def build_initial_patterns(self, train_prices: pd.Series, current_ts: pd.Timestamp):
        """
        [초기화 단계] 과거 데이터를 분석하여 초기 '마스터 패턴'을 생성합니다.
        평균(Mean) 대신 중앙값(Median)을 사용하여 이상치(Outlier)의 영향을 최소화합니다.
        """
        for scale in self.scales:
            # 1. 분석 구간 설정 (Lookback Period)
            start_date = current_ts - scale["lookback"]
            # 현재 시점 직전까지만 사용 (Look-ahead Bias 방지)
            subset = train_prices.loc[start_date : current_ts - pd.Timedelta(minutes=1)]
            
            if subset.empty:
                self.patterns[scale["name"]] = {}
                continue

            # 2. 리샘플링 및 로그 수익률 계산
            resampled = subset.resample(scale["resample"]).last()
            returns = np.log(resampled / resampled.shift(1)).dropna()

            # 3. 시즌 키 생성 및 그룹화
            df = returns.to_frame(name="ret")
            # _get_season_key 로직을 벡터화하여 적용 (속도 최적화)
            if scale["season_unit"] == "month": df["key"] = df.index.month
            elif scale["season_unit"] == "weekofyear": df["key"] = df.index.isocalendar().week
            elif scale["season_unit"] == "dayofweek": df["key"] = df.index.dayofweek
            elif scale["season_unit"] == "hour": df["key"] = df.index.hour
            elif scale["season_unit"] == "time":
                # 시간 추출은 벡터화가 까다로워 map 사용
                df["key"] = df.index.map(lambda x: self._get_season_key(scale, x))
            
            # 4. 중앙값(Median) 계산하여 패턴 저장
            self.patterns[scale["name"]] = df.groupby("key")["ret"].median().to_dict()

        # [추가 기능] 요일별 활성도(변동성) 초기 학습
        # 일별 고가-저가(High-Low) 대신, 여기서는 1분봉 수익률의 절대값 평균을 대용치로 사용
        daily_vol = train_prices.pct_change().abs().groupby(train_prices.index.dayofweek).mean()
        self.day_activity_map = daily_vol.to_dict()

    def get_dynamic_weights(self, recent_prices: pd.Series) -> dict:
        """
        [핵심 알고리즘] 시장 상황(Regime)을 판단하여 스케일별 가중치를 동적으로 조절합니다.
        논문 기여점: 정적 가중치 모델의 한계를 극복하고 시장 적응력(Adaptability) 확보.
        """
        if len(recent_prices) < 60:
            return self.base_weights.copy()

        # 1. 시장 상태 진단 지표 계산 (최근 60분 기준)
        # 변동성 (Volatility): 표준편차
        volatility = recent_prices.pct_change().std()
        # 추세 강도 (Trend Strength): (현재가 - 1시간전가) / 1시간전가 의 절대값
        trend_strength = abs((recent_prices.iloc[-1] - recent_prices.iloc[0]) / recent_prices.iloc[0])

        # 기준값 설정 (이 값들은 하이퍼파라미터로 튜닝 가능)
        # 여기서는 예시로 고정값을 사용하지만, 실제로는 이동평균을 쓰는 것이 좋음
        VOL_THRESHOLD = 0.002  # 0.2% 변동성
        TREND_THRESHOLD = 0.005 # 0.5% 추세

        # 2. 가중치 조정 로직
        weights = self.base_weights.copy()
        
        if volatility > VOL_THRESHOLD:
            # [급변장] 변동성이 클 때는 '최신 정보'가 가장 중요함 -> 단기 스케일 강화
            # 논문 표현: "High-Frequency Regime Adaptation"
            weights["10M"] *= 2.0
            weights["30M"] *= 1.5
            weights["1H"] *= 1.5
            regime = "Volatile (Short-term focus)"
            
        elif trend_strength > TREND_THRESHOLD:
            # [추세장] 상승/하락이 명확할 때는 '추세 지속성'을 반영 -> 중기 스케일 강화
            # 논문 표현: "Trend-Following Regime Adaptation"
            weights["6H"] *= 1.5
            weights["1M"] *= 1.5
            weights["DayOfWeek"] *= 1.2
            regime = "Trending (Mid-term focus)"
            
        else:
            # [횡보장] 특별한 움직임이 없을 때는 '역사적 평균'으로 회귀 -> 장기 스케일 강화
            # 논문 표현: "Mean-Reversion Regime Adaptation"
            weights["3Y"] *= 1.5
            weights["1Y"] *= 1.5
            regime = "Stable (Long-term focus)"

        # 3. 가중치 정규화 (합이 1.0이 되도록 조정)
        total_w = sum(weights.values())
        for k in weights:
            weights[k] /= total_w
            
        return weights, regime

    def get_day_activity_multiplier(self, current_ts: pd.Timestamp) -> float:
        """
        [추가 기능] 현재 요일이 역사적으로 활발한 요일인지 확인하여 예측 강도를 조절합니다.
        활발한 요일(변동성 큼) -> 예측 신호 증폭 (Multiplier > 1.0)
        조용한 요일(변동성 작음) -> 예측 신호 억제 (Multiplier < 1.0)
        """
        day_idx = current_ts.dayofweek
        avg_vol = np.mean(list(self.day_activity_map.values())) if self.day_activity_map else 1.0
        current_day_vol = self.day_activity_map.get(day_idx, avg_vol)
        
        if avg_vol == 0: return 1.0
        
        # 평균 대비 비율 계산 (0.8 ~ 1.2 사이로 클리핑하여 과도한 영향 방지)
        multiplier = current_day_vol / avg_vol
        return np.clip(multiplier, 0.8, 1.2)

    def predict(self, current_ts: pd.Timestamp, prev_price: float, recent_prices: pd.Series) -> dict:
        """
        현재 시점의 가격을 예측합니다.
        1. 동적 가중치 계산
        2. 각 스케일별 패턴 조회 및 가중 합산
        3. 요일별 활성도 반영
        """
        # 1. 동적 가중치 가져오기
        weights, regime = self.get_dynamic_weights(recent_prices)
        
        # 2. 가중 합산 신호(Weighted Signal) 계산
        total_signal = 0.0
        
        for scale in self.scales:
            name = scale["name"]
            key = self._get_season_key(scale, current_ts)
            
            if key is None: continue
            
            # 패턴 테이블에서 역사적 수익률 조회 (없으면 0)
            hist_ret = self.patterns.get(name, {}).get(key, 0.0)
            
            # 가중치 적용하여 합산
            total_signal += hist_ret * weights.get(name, 0)

        # 3. 요일별 활성도(Activity) 반영
        # 활발한 요일이면 신호를 더 강하게(증폭), 아니면 약하게
        activity_mult = self.get_day_activity_multiplier(current_ts)
        final_signal = total_signal * activity_mult
        
        # 4. 최종 가격 예측 (로그 수익률 -> 가격 변환)
        # P_pred = P_prev * exp(Signal)
        pred_price = prev_price * np.exp(final_signal)
        
        return {
            "pred_price": pred_price,
            "regime": regime,
            "weights": weights,
            "activity_multiplier": activity_mult
        }

    def update_patterns(self, current_ts: pd.Timestamp, prev_price: float, actual_price: float):
        """
        [적응형 학습] 실시간 데이터가 들어올 때마다 EMA로 패턴을 미세 조정합니다.
        논문 표현: "Online Learning with Exponential Moving Average"
        """
        if prev_price <= 0: return
        
        # 현재 발생한 실제 로그 수익률
        real_return = np.log(actual_price / prev_price)
        
        # 1. 패턴 테이블 업데이트
        for scale in self.scales:
            name = scale["name"]
            key = self._get_season_key(scale, current_ts)
            
            if key is None: continue
            if name not in self.patterns: self.patterns[name] = {}
            
            # EMA 공식: New_Pattern = (Old * Alpha) + (Real * (1 - Alpha))
            if key in self.patterns[name]:
                old_val = self.patterns[name][key]
                self.patterns[name][key] = (old_val * self.ema_alpha) + (real_return * (1 - self.ema_alpha))
            else:
                # 처음 겪는 시간대라면 신규 등록
                self.patterns[name][key] = real_return

        # 2. 요일별 활성도 맵 업데이트 (미세하게 반영)
        # 현재 변동성(절대값 수익률)을 해당 요일 통계에 반영
        day_idx = current_ts.dayofweek
        current_vol = abs(real_return)
        if day_idx in self.day_activity_map:
            # 활성도는 천천히 변하므로 alpha를 더 높게(0.9999) 잡거나 동일하게 사용
            self.day_activity_map[day_idx] = (self.day_activity_map[day_idx] * 0.999) + (current_vol * 0.001)
        else:
            self.day_activity_map[day_idx] = current_vol