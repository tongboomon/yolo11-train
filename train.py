from pathlib import Path
import sys
import torch
from ultralytics import YOLO


if __name__ == "__main__":
    device = 0 if torch.cuda.is_available() else "cpu"

    print(f"Python 버전: {sys.version.split()[0]}")
    print(f"PyTorch 버전: {torch.__version__}")
    print(f"CUDA 사용 가능: {torch.cuda.is_available()} (선택 디바이스: {device})")

    # 사전 학습된 YOLO11 nano 모델 로드
    model = YOLO("yolo11n.pt")

    # 빠른 동작 확인용 샘플 학습 (coco8)
    # 실제 학습 시 아래 값을 환경에 맞게 늘려 사용하세요:
    #   - epochs=50 (또는 100 이상)
    #   - imgsz=640
    #   - batch=16 (VRAM/RAM 부족 시 8 또는 4로 조정)
    # 커스텀 데이터셋 학습 시:
    #   - data="coco8.yaml" 대신 data="path/to/data.yaml" 지정
    project_dir = Path(__file__).resolve().parent / "runs" / "detect"
    results = model.train(
        data="coco8.yaml",
        epochs=3,
        imgsz=320,
        batch=4,
        device=device,
        workers=0,  # Windows 환경에서 PyTorch DataLoader 멀티프로세싱 오류 방지
        project=str(project_dir),
        name="yolo11n_coco8",
        exist_ok=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    print(f"학습 완료! best.pt 경로: {best_weights}")
