from pathlib import Path
import cv2


def extract_frames(video_path: str, output_dir: str, every_n_frames: int = 30) -> list[str]:
    video_file = Path(video_path)
    output_folder = Path(output_dir)

    if not video_file.exists():
        raise ValueError(f"Fichier vidéo introuvable : {video_file}")

    output_folder.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_file))

    if not cap.isOpened():
        raise ValueError(f"Impossible d'ouvrir la vidéo : {video_file}")

    saved_frames = []
    frame_index = 0
    saved_index = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        if frame_index % every_n_frames == 0:
            frame_name = f"{video_file.stem}_frame_{saved_index:03d}.jpg"
            frame_path = output_folder / frame_name

            cv2.imwrite(str(frame_path), frame)
            saved_frames.append(str(frame_path))
            saved_index += 1

        frame_index += 1

    cap.release()

    if len(saved_frames) == 0:
        raise ValueError("La vidéo a été ouverte, mais aucune frame n'a pu être extraite.")

    return saved_frames