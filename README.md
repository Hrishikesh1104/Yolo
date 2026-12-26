# Vehicle Detection and Traffic Analytics from Drone Footage

This project detects, tracks and counts vehicles in drone videos of dense Indian traffic. It fine-tunes and compares YOLOv9, YOLOv10 and YOLO11 models on the JATAYU aerial dataset, then uses the best one to measure traffic flow, density, paths and estimated speeds.

It was my B.Tech project at IIT Guwahati (August 2025 – May 2026), supervised by Prof. Akhilesh Kumar Maurya.

**Best model:** YOLO11s at 1024×1024, with **63.1% mAP@50** and **46.6% mAP@50-95** on the test set, at **14.3 ms per frame**.

## The problem

Traffic studies need to know how many vehicles use a road, what type they are and how they move. Drones can film a whole road at once, but the footage is hard for a detector:

- **Vehicles are tiny.** A motorcycle may be only a few pixels wide.
- **Traffic is mixed.** Auto-rickshaws and tractor-trolleys are common in India but missing from standard datasets such as COCO.
- **Vehicles are seen from above,** while most pre-trained models learned from ground-level photos.

## Pipeline

```mermaid
flowchart LR
    A[JATAYU dataset] --> B[Clean labels: 7 classes]
    B --> C[Fine-tune YOLOv9, v10 and 11]
    C --> D[Compare on the test set]
    D --> E[Best model: YOLO11s]
    F[Drone video] --> G[Detect and track with ByteTrack]
    E --> G
    G --> H[Vehicle counts]
    G --> I[Live heatmap]
    G --> J[Trajectory CSV]
    J --> K[Paths]
    J --> L[Density over time]
    J --> M[Speed estimates]
    J --> N[Cumulative heatmap]
```

## Dataset

The labels were reduced to 7 vehicle classes and renumbered with `clean_dataset.py`. The test set has 1,223 images that were not used for training.

| ID | Class | ID | Class |
|---|---|---|---|
| 0 | Auto-rickshaw | 4 | Motorcycle |
| 1 | Bicycle | 5 | Tractor-trolley |
| 2 | Bus | 6 | Truck |
| 3 | Car | | |

The dataset and trained weights are not included in this repository.

## Models

All training ran on a laptop-class GPU, an RTX 3050 Ti with 4 GB of memory, which limited the batch size.

| Model | Image size | Batch | Max epochs | Script |
|---|---|---|---|---|
| YOLOv9t | 640 | 8 | 100 | `train_yolov9.py` |
| YOLOv10s | 640 | 8 | 100 | `train_yolov10.py` |
| YOLO11n | 640 | 4 | 80 | `train_yolov11.py` |
| YOLOv9s | 1024 | 4 | 100 | `train_final_v9s.py` |
| **YOLO11s** | **1024** | **4** | **100** | `train_compare_v11s.py` |

YOLOv9s and YOLO11s used the same settings, so the two can be compared directly. Raising the image size from 640 to 1024 gives small vehicles more pixels, which matters most for motorcycles and cars.

## Results

**YOLO11s on the test set**

| Metric | Result |
|---|---|
| mAP@50 | 63.1% |
| mAP@50-95 | 46.6% |
| Speed | 14.3 ms per frame, 42% faster than YOLOv9s |

| Class | mAP@50 |
|---|---|
| Tractor-trolley | 96.7% |
| Car | 60.9% |
| Motorcycle | 31.5% |

Large vehicles are detected reliably. Motorcycles are still the hardest class because they are so small in the frame.

**Before fine-tuning,** the COCO pre-trained models scored about 0.2% mAP@50 (`newer_yolo_baselines.csv`). This number should not be read as their true detection ability. COCO and this dataset number their classes differently, so most correct detections were counted under the wrong class. It only shows that the models cannot be used on this dataset without fine-tuning.

## Traffic analytics

| Output | Script |
|---|---|
| Vehicles crossing a line | `generate_counter.py` |
| Vehicles entering and leaving a zone, plus the trajectory CSV | `advanced_flow.py` |
| Vehicle paths, coloured by class | `trajectory_graph.py` |
| Number of vehicles over time | `time_series_density.py` |
| Speed by vehicle class | `velocity_estimation.py` |
| Heatmap video | `generate_heatmap.py` |
| Single heatmap image | `cumulative_heatmap.py` |

Tracking uses ByteTrack with custom settings (`custom_bytetrack.yaml`). It accepts lower-confidence detections and remembers lost vehicles for 90 frames instead of 30, so small vehicles keep the same ID for longer.

## Getting started

**1. Install**

```bash
git clone https://github.com/Hrishikesh1104/Yolo.git
cd Yolo
pip install ultralytics opencv-python pandas matplotlib seaborn tabulate
```

An NVIDIA GPU with CUDA is recommended, because the scripts use `device='0'`.

**2. Set your paths**

The scripts use paths from the original machine, such as `D:/BTP/JATAYU/Jatayu/data.yaml` and `D:/BTP/test_traffic.mp4`. Change them to match your computer. A sample video, `test_traffic.mp4`, is included.

**3. Prepare the dataset**

```bash
python clean_dataset.py
```

This writes the new labels to `labels_clean` and leaves the originals unchanged. YOLO reads only a folder named `labels`, so rename the original to `labels_old` and `labels_clean` to `labels` in the train, valid and test folders. Then set the 7 class names in `data.yaml`, in the order shown above.

**4. Train and test**

```bash
python train_compare_v11s.py
python v11s_quantitative_eval.py
```

**5. Run the analytics**

```bash
python advanced_flow.py          # run this first, it creates the trajectory CSV
python trajectory_graph.py
python time_series_density.py
python velocity_estimation.py
python cumulative_heatmap.py
```

Results are saved in `runs/track/`.

## Folder structure

```
Yolo/
├── clean_dataset.py             label cleaning
├── baseline_eval.py             pre-trained model scores
├── yolov7_eval.py               YOLOv7 pre-trained score
├── train_*.py                   training scripts
├── resume_v11s.py               continues an interrupted training run
├── test_*.py                    evaluation on the test set
├── v11s_quantitative_eval.py    final evaluation of YOLO11s
├── run_tracking.py              tracking with YOLOv9t
├── run_final_tracking.py        tracking with YOLOv9s
├── custom_bytetrack.yaml        tracker settings
├── newer_yolo_baselines.csv     pre-trained model scores
├── test_traffic.mp4             sample drone video (30 seconds)
└── analytics scripts            listed under Traffic analytics
```

## Limitations

- **Speeds are estimates.** They assume 1 pixel equals 5 cm (`GSD_METERS` in `velocity_estimation.py`). Set this from the drone's height and camera for real measurements.
- **Speeds use a straight line** between a vehicle's first and last position, so turning vehicles appear slower than they are.
- **Motorcycle detection is still weak** at 31.5% mAP@50.
- **Analytics were developed on one short video,** so other roads and camera heights need checking.

## Future work

- Repeat the baseline with matching class numbers for a fair comparison
- Cut frames into smaller tiles before detection to find more motorcycles
- Calibrate speeds using a known distance on the road

## Tech stack

Python, PyTorch, Ultralytics YOLO, ByteTrack, OpenCV, Pandas, NumPy, Matplotlib, Seaborn

## License

This project is intended for academic and research purposes only.
