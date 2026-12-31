# YOLO11 학습 프로젝트 (VS Code)

Ultralytics YOLO11과 VS Code 환경에서 바로 학습·추론을 테스트할 수 있도록 구성한 프로젝트입니다.

## 1. VS Code에서 폴더 열기

터미널에서 아래 명령어를 실행하거나 VS Code 메뉴(`File > Open Folder...`)에서 이 폴더를 엽니다.

```powershell
code "C:\Users\kjh55\.gemini\antigravity\scratch\yolo11-train"
```

## 2. `.venv` 인터프리터 선택 확인

`.vscode/settings.json`에 가상환경 경로가 기본 설정되어 있지만, VS Code가 인식했는지 확인하세요.

1. `Ctrl + Shift + P` 입력
2. `Python: Select Interpreter` 검색 및 실행
3. `.venv\Scripts\python.exe` 선택

## 3. 학습 및 추론 실행

### 방법 A: VS Code 디버그/실행 (`F5`)
- 왼쪽 `Run and Debug` 패널에서 아래 항목 선택 후 `F5`:
  - `YOLO11 학습 실행 (train.py)`
  - `YOLO11 추론 테스트 (predict.py)`

### 방법 B: 터미널에서 직접 실행
```powershell
# 학습 (기본: coco8 샘플 데이터셋, 3 epochs)
.\.venv\Scripts\python.exe train.py

# 추론 테스트
.\.venv\Scripts\python.exe predict.py
```

실행 결과는 아래 폴더에 저장됩니다.
- 학습 가중치: `runs/detect/yolo11n_coco8/weights/best.pt`
- 추론 이미지: `runs/detect/predict_test/`

## 4. 커스텀 데이터셋으로 전환하기

`train.py`의 `data="coco8.yaml"`을 본인 데이터셋의 `data.yaml` 경로로 바꾸고 `epochs`, `imgsz`, `batch`를 늘려주세요.

```yaml
# 예시: my_dataset/data.yaml
path: ./my_dataset
train: images/train
val: images/val

names:
  0: class_a
  1: class_b
```

```python
results = model.train(
    data="my_dataset/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    device=device,
    workers=0,
    project="runs/detect",
    name="yolo11n_custom",
    exist_ok=True,
)
```

## 5. NVIDIA GPU(CUDA) 환경으로 전환하기

현재 환경에서 CUDA가 비활성화된 경우 PyTorch CPU 버전으로 실행됩니다.
추후 NVIDIA GPU 드라이버와 CUDA 환경에서 실행할 때는 [PyTorch 공식 설치 페이지](https://pytorch.org/get-started/locally/)에서 본인의 CUDA 버전에 맞는 명령어로 `torch`, `torchvision`을 설치하면 `train.py`가 자동으로 GPU(`device=0`)를 선택합니다.

```powershell
# 예시 (CUDA 12.6 기준 - 실제 환경에 맞게 공식 사이트 명령어 사용)
.\.venv\Scripts\python.exe -m pip install --upgrade --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
```
