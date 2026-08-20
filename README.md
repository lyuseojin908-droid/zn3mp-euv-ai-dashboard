# Zn–3MP EUV Resist AI Dashboard

## 실행
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud 배포
1. GitHub에 이 폴더의 `app.py`, `requirements.txt` 업로드
2. https://share.streamlit.io 접속
3. GitHub 저장소 선택
4. Main file path를 `app.py`로 지정
5. Deploy

## 주의
일부 학습 데이터는 논문 Figure 2에서 읽은 근사값입니다.
예측 결과는 후속 실험 후보를 좁히기 위한 탐색용이며 실험 검증 전 최적조건으로 확정하면 안 됩니다.
