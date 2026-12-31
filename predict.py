from collections import Counter
from pathlib import Path
from ultralytics import YOLO
from ultralytics.utils import SETTINGS


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent / "runs" / "detect"
    best_path = project_dir / "yolo11n_coco8" / "weights" / "best.pt"
    model_path = best_path if best_path.exists() else Path("yolo11n.pt")
    print(f"사용 모델: {model_path}")

    model = YOLO(str(model_path))

    # coco8 검증 이미지 디렉토리 탐색
    candidates = [
        Path("datasets/coco8/images/val"),
        Path(SETTINGS["datasets_dir"]) / "coco8/images/val",
    ]
    sample_dir = None
    for candidate in candidates:
        if candidate.exists() and any(candidate.glob("*.jpg")):
            sample_dir = candidate
            break

    if sample_dir is None:
        raise FileNotFoundError(
            "coco8 검증 이미지를 찾을 수 없습니다. 먼저 train.py를 실행해 데이터셋을 다운로드하세요."
        )

    print(f"추론 대상 폴더: {sample_dir}")
    results = model.predict(
        source=str(sample_dir),
        save=True,
        project=str(project_dir),
        name="predict_test",
        exist_ok=True,
    )

    for r in results:
        image_name = Path(r.path).name
        if r.boxes is None or len(r.boxes) == 0:
            print(f"- {image_name}: 탐지된 객체 없음")
            continue
        cls_ids = [int(c) for c in r.boxes.cls.tolist()]
        counts = Counter(model.names[i] for i in cls_ids)
        summary = ", ".join(f"{name}({cnt})" for name, cnt in counts.items())
        print(f"- {image_name}: 총 {len(cls_ids)}개 탐지 -> {summary}")

    if results:
        print(f"추론 결과 저장 폴더: {results[0].save_dir}")
