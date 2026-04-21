# SPM-Algorithm

이 저장소는 SPM(Statistical Pattern Mining) 관련 알고리즘과 분석 도구를 제공합니다. 주로 암호화폐 및 주식 데이터의 패턴 분석, 벤치마크, 데이터 수집, 성능 비교 등을 위한 다양한 Python 스크립트가 포함되어 있습니다.

## 주요 파일 및 폴더

- **spm_core.py**: SPM 알고리즘의 핵심 로직 구현 파일
- **spm_ema_analyzer.py**: EMA(지수이동평균) 기반 SPM 분석 도구
- **spm_ensemble_analyzer.py**: 앙상블 기법을 활용한 SPM 분석 도구
- **spm-accuracy-sarima.py**: SARIMA 모델을 활용한 SPM 정확도 분석
- **spm-cpu-benchmark.py**: CPU 기반 SPM 벤치마크 스크립트
- **spm-gpu-benchmark.py**: GPU 기반 SPM 벤치마크 스크립트
- **spm-crypto-collector.py**: 암호화폐 데이터 수집 스크립트
- **spm-datacollection.py**: 데이터 수집 및 전처리 스크립트
- **gpu_vs_cpu_10min.py**: GPU와 CPU 성능 비교 실험 스크립트
- **SPM-algorism.md**: SPM 알고리즘 설명 문서
- **crypto_data/**, **stock_data/**: 수집된 데이터 저장 폴더
- **6hour_graphs_*/**, **daily_graphs_*/**: 분석 결과 그래프 저장 폴더

## 설치 및 실행 방법

1. Python 3.x 환경을 준비합니다.
2. 필요한 패키지를 설치합니다. (예: `pip install -r requirements.txt`)
3. 각 스크립트는 독립적으로 실행할 수 있습니다. 예시:

```bash
python spm_core.py
python spm_ema_analyzer.py
```

## 기여 방법

1. 이슈를 등록하거나 Pull Request를 통해 기여할 수 있습니다.
2. 코드 스타일 및 문서화에 신경써 주세요.

## 라이선스

MIT License

---
문의: janny0902@gmail.com
