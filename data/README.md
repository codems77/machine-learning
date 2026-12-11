# 데이터 준비

사용 권한이 있는 음식 배달 데이터 CSV를 `data/train.csv`에 저장하세요. 원본은 저장소에 없으며, 정확한 원본 URL 및 라이선스는 확인되지 않았습니다. 원본 노트북에는 약 45,593개 행의 데이터가 나타나지만, 전처리 후 표본 수는 분석별로 다릅니다.

## 필수 열

회귀:
- Restaurant_latitude, Restaurant_longitude
- Delivery_location_latitude, Delivery_location_longitude
- Delivery_person_Age, Delivery_person_Ratings, Vehicle_condition
- Road_traffic_density, Weatherconditions
- Time_taken(min): 실제 배달 시간(분), 예: `(min) 24`

군집화:
- Delivery_person_Age, Delivery_person_Ratings, Vehicle_condition
- Time_taken(min), Road_traffic_density, Weatherconditions (사후 분석)

CSV는 UTF-8을 가정합니다. 개인정보나 원본 데이터 파일은 공개 저장소에 추가하지 마세요.
