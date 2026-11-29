# AI Hub 정면 사진 피부 참고 점수

2026-11-29 평가에서 두 평가군을 모두 통과한 항목은 사진 왼쪽 볼의 탄력 실측 지표 R2였다. R2 추정값에 100을 곱해 반올림한 값을 `photo_skin_index`로 반환한다. 사진 왼쪽은 보는 사람 기준이다. 수분과 다른 탄력 부위는 공통 기준을 통과하지 못했다.

기존 공식 가중치는 라벨의 부위 좌표와 BGR 전처리를 사용해도 볼 수분을 과소 추정했다. 좌우 평균 절대 오차는 실측 눈금으로 각각 46.08, 45.44였다. 이마 탄력은 타일 결과를 더하면 107장 중 7장이 실측 범위를 벗어났다. 재학습은 단일 부위 크롭과 노출 정규화를 사용했다.

[AI Hub 한국인 피부상태 측정 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=71645)의 스마트폰 정면 사진과 기기 실측값을 사용했다. 학습 559명, 설정 선택 128명, 별도 평가 171명, 공식 검증 107명 사이에 중복 참가자나 동일 이미지 파일이 없었다. ResNet-18 영상 인코더는 고정하고 부위별 수분·탄력 회귀 헤드를 학습했다.

| 100점 출력 평가 | 점수 산출 | 실측 대비 평균 절대 오차 | 고정 중앙값 대비 오차 감소 | 모의 조명 점수 차이의 최댓값 (조건별 90백분위) |
|---|---:|---:|---:|---:|
| 별도 평가 | 169/171 | 6.16점 | 12.6% | 2점 |
| 공식 검증 | 107/107 | 6.80점 | 11.4% | 2점 |

통과 기준은 두 평가군에서 모두 50명 이상, 산출률 90% 이상, 평균 절대 오차 10점 이하, 고정 중앙값 대비 10% 이상 개선 및 개선의 95% 신뢰구간 하한이 0보다 큰 경우다. JPEG 업로드를 근사해 노출 ±0.5 EV와 한쪽 그림자 −0.75 EV를 적용했다. 조명별 기존 산출 유지율은 90% 이상, 점수 차이의 90백분위는 5점 이하여야 한다. 다른 조명에서 다시 촬영한 반복 사진의 재현성은 검증 범위 밖이다.

## 재현과 서버 설정

AI Hub에서 승인받은 Training과 Validation 사진 ZIP·라벨 ZIP을 로컬에서 사용한다. 기존 PyTorch·torchvision 환경에 `requirements-skin-appearance.txt`를 설치하고 ResNet-18 `resnet18-f37072fd.pth`와 MediaPipe Face Landmarker `face_landmarker.task`를 준비한다. 저장소 루트에서 아래 명령을 실행한다. 실행 경로는 자신의 파일 경로로 바꾼다.

```text
python -m scripts.aihub_71645.audit_regression VS.zip VL.zip old-audit.json --model-root official-models
python -m scripts.aihub_71645.train_skin_measurements TS.zip TL.zip VS.zip VL.zip --encoder resnet18-f37072fd.pth --landmarker face_landmarker.task --output outputs/skin-index-run
python -m scripts.aihub_71645.export_skin_index outputs/skin-index-run --encoder resnet18-f37072fd.pth --landmarker face_landmarker.task
python -m scripts.aihub_71645.check_serving_index TS.zip TL.zip VS.zip VL.zip outputs/skin-index-run
```

원인 재현 명령의 `official-models`에는 공식 ResNet-50 회귀 가중치를 `regression/<부위 번호>/state_dict.bin` 구조로 둔다. 마지막 명령은 실제 서버 점수 형식과 동일한 정수 출력으로 통과 여부를 확인한다.

검증을 통과한 `app-model` 폴더를 `SKIN_INDEX_DIR`로 지정하면 인증된 `POST /infer/disease`가 `{"points": 63, "version": "aihub-71645-cheek-r2-v1"}` 형식의 선택 필드를 반환한다. 점수를 만들 수 없으면 분류 응답은 반환하고 사진 점수는 비워 둔다.
