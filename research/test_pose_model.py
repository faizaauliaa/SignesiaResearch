from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = Path("models/pose_landmarker_lite.task")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model tidak ditemukan: {MODEL_PATH.resolve()}"
    )

base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH.resolve())
)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1
)

with vision.PoseLandmarker.create_from_options(options) as pose:
    print("Model Pose berhasil dimuat.")
    print("MediaPipe PoseLandmarker siap digunakan.")