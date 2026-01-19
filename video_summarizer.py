
import argparse
import cv2
from ultralytics import YOLO
from moviepy.editor import VideoFileClip, concatenate_videoclips
from scenedetect import detect, ContentDetector
from tqdm import tqdm
import os


def summarize_video(video_path, output_path, person_threshold=3, min_scene_duration=2.0):
    """
    Summarizes a video by extracting group dance scenes.

    Args:
        video_path (str): Path to the input video file.
        output_path (str): Path to save the summarized video file.
        person_threshold (int): Minimum number of people to detect for a scene to be considered a group scene.
        min_scene_duration (float): Minimum duration in seconds for a scene to be included in the summary.
    """
    # Load the YOLOv8 model
    model = YOLO("models/yolov8n.pt")

    # Open the video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Process video and detect persons
    person_counts = []
    with tqdm(total=frame_count, desc="Detecting persons") as pbar:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame, verbose=False)
            person_count = 0
            for detection in results[0].boxes:
                if detection.cls == 0:  # Class 0 is 'person' in COCO
                    person_count += 1
            person_counts.append(person_count)
            pbar.update(1)

    cap.release()

    # Identify scenes with enough people
    scenes = []
    in_scene = False
    start_frame = 0
    for i, count in enumerate(person_counts):
        if count >= person_threshold and not in_scene:
            start_frame = i
            in_scene = True
        elif count < person_threshold and in_scene:
            end_frame = i
            in_scene = False
            if (end_frame - start_frame) / fps >= min_scene_duration:
                scenes.append((start_frame / fps, end_frame / fps))

    if in_scene:
        end_frame = len(person_counts)
        if (end_frame - start_frame) / fps >= min_scene_duration:
            scenes.append((start_frame / fps, end_frame / fps))

    print(f"Found {len(scenes)} scenes matching the criteria.")

    if not scenes:
        print("No scenes found matching the criteria. No output video will be generated.")
        return

    # Extract and concatenate scenes
    video = VideoFileClip(video_path)
    subclips = []
    for start_time, end_time in scenes:
        subclips.append(video.subclip(start_time, end_time))

    final_clip = concatenate_videoclips(subclips)
    final_clip.write_videofile(output_path, codec="libx264", audio_codec="aac")

    print(f"Summarized video saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video Summarization using YOLOv8")
    parser.add_argument("--input", type=str, required=True, help="Path to the input video file.")
    parser.add_argument("--output", type=str, required=True, help="Path to the output video file.")
    parser.add_argument("--person_threshold", type=int, default=3, help="Minimum number of people to detect for a group scene.")
    parser.add_argument("--min_scene_duration", type=float, default=2.0, help="Minimum duration in seconds for a scene.")
    args = parser.parse_args()

    summarize_video(args.input, args.output, args.person_threshold, args.min_scene_duration)
