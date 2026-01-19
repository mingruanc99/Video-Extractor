# Video Group Scene Summarizer

A smart video condensation tool that automatically detects and extracts "group scenes" (multiple people appearing together) from raw footage. This project is particularly useful for creating highlights from K-pop music videos, surveillance footage, or sports events where group activity is the focus.

## Overview

Manually searching for specific group segments in long videos is time-consuming. This system automates the process using computer vision. It analyzes video frames, detects the number of people using **YOLOv8**, and stitches together only the scenes that meet your specified criteria (e.g., "at least 5 people dancing for 3 seconds").

## Features

* **Automated Detection:** Uses YOLOv8 (Nano model) for fast and accurate person detection.
* **Customizable Thresholds:** You decide what counts as a "group" (e.g., 3 people or 8 people) and the minimum scene length.
* **Smart Stitching:** Automatically cuts and merges relevant clips into a seamless summary video.
* **CLI Support:** Easy-to-use command line interface for batch processing.

## ⚙️ Algorithm Pipeline

The system follows a 5-step pipeline:
1.  **Frame Extraction:** Reads video frame-by-frame using `OpenCV`.
2.  **Object Detection:** Identifies "person" objects in each frame using `YOLOv8`.
3.  **Scene Identification:** Groups consecutive frames where the person count meets the `person_threshold`.
4.  **Filtering:** Discards scenes shorter than `min_scene_duration`.
5.  **Synthesis:** Cuts and merges valid segments using `MoviePy` to export the final MP4.

## 🛠️ Installation

### Prerequisites
* Python 3.x
* CUDA (Optional, for faster GPU processing)

### Install Dependencies
Run the following command to install the required libraries:

```
pip install opencv-python ultralytics moviepy tqdm
```
### Usage
Run the video_summarizer.py script via command line.
Command
```
python video_summarizer.py --input "path/to/video.mp4" --output "summary.mp4"
```
# References
YOLOv8: Ultralytics GitHub

Video Editing: MoviePy Documentation

Image Processing: OpenCV
