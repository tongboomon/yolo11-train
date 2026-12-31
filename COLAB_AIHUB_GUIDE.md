# Google Colab GPU + AI-Hub YOLO11 과제 가이드

## 1. AI-Hub 데이터를 구글 드라이브로 바로 다운받아도 되나요?

**가능은 하지만, 전체 원본을 구글 드라이브에 직접 받는 것은 추천하지 않습니다.**
- 무료 Google Drive 용량은 **15GB 제한**이 있고, AI-Hub 데이터셋은 수십~수백 GB인 경우가 많습니다.
- Google Drive에 수많은 이미지 파일을 풀어 놓고 학습하면 **파일 I/O 속도가 매우 느려** GPU가 놀게 됩니다.

### 추천 방식 (Colab 노트북에 이미 반영됨)
1. **`aihubshell` + `-filekey`** 옵션으로 필요한 **작은 조각 파일 1~2개만 Colab 로컬 디스크(`/content/aihub_raw`)** 에 직접 다운로드
2. Colab 안에서 JSON → YOLO `.txt` 변환 및 **`train 1000 / val 1000 / test 1000`** 샘플링
3. 샘플링된 작은 데이터셋 zip(`yolo_dataset_3000.zip`)과 학습 결과(`best.pt`, 그래프, 추론 이미지)만 **Google Drive(`MyDrive/yolo11_assignment`)** 에 백업

---

## 2. 과제용 AI-Hub 추천 객체탐지(바운딩박스) 데이터셋

`train 1000 / val 1000 / test 1000` (총 3,000장) 규모로 깔끔하게 실습하기 좋은 데이터셋입니다.

1. **생활 폐기물 이미지 데이터**
   - 플라스틱, 캔, 비닐 등 바운딩박스(`BOX`) 라벨이 명확하고 분리수거 주제로 과제 발표/제출하기 좋습니다.
2. **한국형 객체인식 비전 데이터**
   - 사람, 탈것, 동물, 가구 등 범용 클래스가 다양하게 라벨링되어 있어 YOLO 기본 개념과 잘 맞습니다.
3. **동일 객체 인식 오류 방지 데이터**
   - 문구류, 욕실용품, 화장품 등 일상 사물 바운딩박스 품질이 높아 학습이 잘 됩니다.
4. **지능형 교통 체계(ITS) / 도로 주행 객체 데이터**
   - 차량, 보행자, 신호등, 표지판 탐지 등 실전 주제가 필요할 때 적합합니다.

---

## 3. AI-Hub 사전 준비 (웹사이트에서 5분)

1. [AI-Hub](https://www.aihub.or.kr/) 로그인
2. 원하는 데이터셋 상세페이지에서 **다운로드 승인 신청** (승인 완료 후 다운로드 가능)
3. 상세페이지 URL 끝의 **`dataSetSn=숫자`** 메모 → 노트북의 `DATASET_KEY`에 입력
4. AI-Hub **오픈API / 마이페이지**에서 **API Key 발급**
5. *(보안 권장)* Google Colab 왼쪽 **열쇠 아이콘(Secrets)** 에 이름 `AIHUB_API_KEY`로 등록

---

## 4. Colab 실행 순서

1. [Google Colab](https://colab.research.google.com/) 접속 → **노트북 업로드** → `yolo11_aihub_colab.ipynb` 선택
2. 상단 메뉴: **`런타임 > 런타임 유형 변경 > T4 GPU`** 선택 후 저장
3. 셀을 위에서부터 순서대로 실행:
   - **1~2번 셀**: GPU 확인, `ultralytics` 설치, Google Drive 마운트
   - **3번 셀 (Part 1)**: `coco8`으로 수업 내용 기본 학습·검증·추론 확인
   - **4번 셀 (Part 2-A)**: `DATASET_KEY` 입력 후 `FILE_KEYS=[]`로 목록 조회 → 필요한 이미지/라벨 `filekey`를 `FILE_KEYS`에 넣어 재실행
   - **5번 셀 (Part 2-B)**: 이미지·JSON 수량 및 샘플 JSON 구조 확인
   - **6번 셀 (Part 2-C)**: YOLO `.txt` 변환 + `train 1000 / val 1000 / test 1000` 분할 + `data.yaml` 생성 + Drive zip 백업
   - **7번 셀 (Part 2-D)**: 바운딩 박스 위치 시각화 검수 *(박스가 틀어져 있으면 6번 셀의 `BBOX_FORMAT`을 `"xywh"` / `"xyxy"`로 변경)*
   - **8번 셀 (Part 2-E)**: YOLO11 GPU 학습 및 Drive 자동 백업
   - **9번 셀 (Part 2-F)**: `test` 1,000장 최종 평가 및 추론 이미지 6장 저장

---

## 5. 과제 제출물 체크리스트

Google Drive의 `MyDrive/yolo11_assignment/` 폴더에서 바로 챙길 수 있습니다.
- `runs/aihub_yolo11n/weights/best.pt` — 최종 학습 모델 가중치
- `runs/aihub_yolo11n/results.png` — Epoch별 Loss 및 mAP 학습 곡선
- `runs/aihub_yolo11n/confusion_matrix.png` — 클래스별 혼동 행렬
- 9번 셀 출력값 — `test` 1,000장 **Precision / Recall / mAP50 / mAP50-95**
- `test_predictions/` — 테스트 이미지 탐지 결과 예시 6장
- 실행 완료된 `yolo11_aihub_colab.ipynb` *(제출 전 API Key가 코드에 하드코딩되지 않았는지 확인)*
