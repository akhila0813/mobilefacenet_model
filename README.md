# MobileFaceNet Face Recognition Evaluation on VGGFace2

## Overview
This project provides a comprehensive evaluation suite for the **MobileFaceNet** architecture using the **VGGFace2** dataset. It includes a performance-optimized data loader and an evaluation pipeline that measures industry-standard metrics for both face verification and identification.

## Key Performance Metrics
The evaluation was conducted on the VGGFace2 test set, yielding high-performance results that demonstrate the robustness of the MobileFaceNet model:

| Metric | Result |
| :--- | :--- |
| **Verification Accuracy** | **92.93%** |
| **Verification AUC** | **0.9305** |
| **Rank-1 Identification** | **94.44%** |
| **Rank-5 Identification** | **98.15%** |

### Reliability (TAR @ FAR)
| False Accept Rate (FAR) | True Accept Rate (TAR) |
| :--- | :--- |
| FAR = 10% | 97.43% |
| FAR = 1.0% | 85.12% |
| FAR = 0.1% | 27.54% |

## Project Structure
- `vgg_protocol_eval.py`: The main entry point for the **Manager's Protocol** (1 vs 999 comparison).
- `vgg_dataset.py`: Optimized data loader for VGGFace2 (lazy loading).
- `manager_protocol_report.txt`: Automatically generated summary report including Rank-1 and Match/Reject Gap analysis.
- `vgg_subset/`: Folder containing the sampled 100 person IDs (10 images each).
- `subset_list.txt`: List file mapping images to the subset structure.

## Setup and Installation
### Prerequisites
- Python 3.8+
- PyTorch
- OpenCV
- InsightFace (`pip install insightface`)
- Scikit-learn (`pip install scikit-learn`)

### Data Configuration
Update the following paths in `vgg_protocol_eval.py` to match your local environment:
- `SUBSET_ROOT`: Path to the `vgg_subset` directory.
- `SUBSET_LIST`: Path to `subset_list.txt`.

## Usage
To execute the evaluation and generate the professional report:
```bash
python vgg_protocol_eval.py
```

## Methodology (Manager's Protocol)
- **Model**: MobileFaceNet backbone (via InsightFace `buffalo_s` pack).
- **Core Logic**: "Leave-One-Out" identification. Each of the 1,000 images is compared against all other 999 images.
- **Decision Rule**: The highest cosine similarity score determines the model's prediction.
- **Verification Analysis**: Calculates the gap between the **Accepted Match** (highest similarity) and the **Highest Rejected Match** (different person) to demonstrate confidence.
- **Preprocessing**: Automatic face detection and facial landmark-based alignment.

---
*Authorized for internal review and submission.*
