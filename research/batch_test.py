import cv2
import csv
import os
import mediapipe as mp

# Folder input dan model
DATASET_DIR = "dataset/data/dataset"
HAND_MODEL_PATH = "models/hand_landmarker.task"
POSE_MODEL_PATH = "models/pose_landmarker_lite.task"

# Folder output
OUTPUT_DIR = "research/batch_test"
POSE_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "pose")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(POSE_OUTPUT_DIR, exist_ok=True)

videos = [
    "a.mp4",
    "abjad.mp4",
    "acak.mp4",
    "adab.mp4",
    "adaptasi.mp4"
]

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions


def create_hand_landmarker():
    options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=HAND_MODEL_PATH
        ),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    return HandLandmarker.create_from_options(options)


def create_pose_landmarker():
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=POSE_MODEL_PATH
        ),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    return PoseLandmarker.create_from_options(options)


for video_name in videos:
    video_path = os.path.join(DATASET_DIR, video_name)

    if not os.path.exists(video_path):
        print(f"[SKIP] {video_name} tidak ditemukan")
        continue

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"[GAGAL] Video tidak dapat dibuka: {video_name}")
        cap.release()
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    base_name = os.path.splitext(video_name)[0]

    # CSV tangan: mempertahankan lokasi dan format lama
    hand_output_path = os.path.join(
        OUTPUT_DIR, f"{base_name}.csv"
    )

    # CSV Pose: disimpan terpisah
    pose_output_path = os.path.join(
        POSE_OUTPUT_DIR, f"{base_name}_pose.csv"
    )

    frame_number = 0
    hand_detected_frames = 0
    pose_detected_frames = 0
    total_hand_landmarks = 0
    total_pose_landmarks = 0

    try:
        with open(
            hand_output_path, "w", newline="", encoding="utf-8"
        ) as hand_file, open(
            pose_output_path, "w", newline="", encoding="utf-8"
        ) as pose_file:

            hand_writer = csv.writer(hand_file)
            pose_writer = csv.writer(pose_file)

            hand_writer.writerow([
                "frame", "timestamp_ms", "hand",
                "landmark", "x", "y", "z"
            ])

            pose_writer.writerow([
                "frame", "timestamp_ms", "landmark",
                "x", "y", "z", "visibility", "presence"
            ])

            # Kedua detektor memproses video yang sama
            with create_hand_landmarker() as hand_detector, \
                 create_pose_landmarker() as pose_detector:

                while True:
                    success, frame = cap.read()

                    if not success:
                        break

                    rgb_frame = cv2.cvtColor(
                        frame, cv2.COLOR_BGR2RGB
                    )

                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb_frame
                    )

                    # Timestamp dibuat meningkat pada setiap frame
                    if fps > 0:
                        timestamp_ms = int(
                            frame_number * 1000 / fps
                        )
                    else:
                        timestamp_ms = frame_number

                    # Deteksi tangan
                    hand_result = hand_detector.detect_for_video(
                        mp_image, timestamp_ms
                    )

                    if hand_result.hand_landmarks:
                        hand_detected_frames += 1

                        for hand_index, landmarks in enumerate(
                            hand_result.hand_landmarks
                        ):
                            hand_label = "Unknown"

                            if (
                                hand_result.handedness
                                and hand_index < len(
                                    hand_result.handedness
                                )
                                and hand_result.handedness[hand_index]
                            ):
                                hand_label = (
                                    hand_result.handedness[
                                        hand_index
                                    ][0].category_name
                                )

                            for landmark_index, landmark in enumerate(
                                landmarks
                            ):
                                hand_writer.writerow([
                                    frame_number,
                                    timestamp_ms,
                                    hand_label,
                                    landmark_index,
                                    landmark.x,
                                    landmark.y,
                                    landmark.z
                                ])

                                total_hand_landmarks += 1

                    # Deteksi tubuh
                    pose_result = pose_detector.detect_for_video(
                        mp_image, timestamp_ms
                    )

                    if pose_result.pose_landmarks:
                        pose_detected_frames += 1

                        landmarks = pose_result.pose_landmarks[0]

                        for landmark_index, landmark in enumerate(
                            landmarks
                        ):
                            visibility = getattr(
                                landmark, "visibility", None
                            )
                            presence = getattr(
                                landmark, "presence", None
                            )

                            pose_writer.writerow([
                                frame_number,
                                timestamp_ms,
                                landmark_index,
                                landmark.x,
                                landmark.y,
                                landmark.z,
                                visibility,
                                presence
                            ])

                            total_pose_landmarks += 1

                    frame_number += 1

    except Exception as error:
        print(f"[ERROR] {video_name}: {error}")

    finally:
        cap.release()

    print(f"\nVideo: {video_name}")
    print(f"Total frame: {frame_number} dari {total_frames}")
    print(f"Frame dengan tangan terdeteksi: {hand_detected_frames}")
    print(f"Jumlah landmark tangan: {total_hand_landmarks}")
    print(f"Frame dengan Pose terdeteksi: {pose_detected_frames}")
    print(f"Jumlah landmark Pose: {total_pose_landmarks}")
    print(f"CSV tangan: {hand_output_path}")
    print(f"CSV Pose: {pose_output_path}")

print("\nEkstraksi upper body selesai.")
