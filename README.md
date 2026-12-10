# AutoVision AI (Vehicle Make & Model Recognition and Detection)

**AutoVision AI** is an end-to-end computer vision application that detects vehicles in images, videos, and live camera streams, then recognizes each vehicle's make and model across 19 custom classes. Its two-stage deep-learning pipeline combines **Ultralytics YOLO26n** for vehicle localization with a fine-tuned **ResNet50 classifier built using PyTorch and torchvision** for fine-grained make-and-model recognition.

The model-development workflow brings together transfer learning, image preprocessing and augmentation, staged fine-tuning, and validation-based checkpoint selection. **OpenCV** supports image and video processing, while **FastAPI** exposes REST and WebSocket inference endpoints. A **React + Vite** dashboard connects these capabilities through an interactive interface, bringing the complete workflow—from dataset preparation and model evaluation to API engineering and cloud deployment—into one applied AI project.

## Model results

| Validation metric | Reported result |
|---|---:|
| Validation accuracy (Top-1) | **97.92%** |
| Validation macro F1-score | **0.9767** |
| Top-5 accuracy | **99.54%** |

**Try the live application:** [Launch AutoVision AI](https://autovision-ai.netlify.app/)

**Core stack:** Python 3.11 · PyTorch · torchvision · Ultralytics · OpenCV · FastAPI · React · Vite · Docker · Render · Netlify

## Table of contents

- [Overview](#overview)
- [Key features](#key-features)
- [System architecture](#system-architecture)
- [Technology stack](#technology-stack)
- [Supported vehicle classes](#supported-vehicle-classes)
- [Repository structure](#repository-structure)
- [Notebook workflow](#notebook-workflow)
- [Dataset and preprocessing](#dataset-and-preprocessing)
- [Models and training](#models-and-training)
- [Results and evaluation](#results-and-evaluation)
- [Local setup](#local-setup)
- [API reference](#api-reference)
- [Deployment](#deployment)
- [Future improvements](#future-improvements)
- [Contributing](#contributing)
- [Keep learning and connect](#keep-learning-and-connect)

## Overview

AutoVision AI addresses a two-part vehicle-recognition problem: locating vehicles in an image or video frame, then identifying the make and model of each detected vehicle. A classification model alone does not locate vehicles in a scene, while a generic object detector does not distinguish the project's custom make/model labels.

The application separates these tasks into two inference stages. YOLO26n proposes vehicle bounding boxes for the supported COCO vehicle categories. Each valid crop is then passed to the fine-tuned ResNet50 classifier, which predicts one of 19 vehicle classes. The FastAPI service returns annotated media and structured detection records for the React dashboard.

The project is intended for computer-vision experimentation and vehicle-scene analysis, with daytime and nighttime imagery represented in the custom image dataset. End-to-end night-scene performance depends on both the pretrained detector and the classifier and should be evaluated on an appropriately labelled test set.

## Key features

- **Two-stage vehicle recognition:** YOLO26n vehicle detection followed by ResNet50 make/model classification.
- **19 custom vehicle classes:** a fixed class mapping shared by training and inference.
- **Image analysis:** upload an image and receive an annotated result, detection records, vehicle crops, and a JSON report.
- **Video analysis:** process supported videos up to 60 seconds and return an annotated MP4 with timestamped detection events.
- **Live camera inference:** capture browser-camera frames and send JPEG data to the backend through a WebSocket connection.
- **Confidence filtering:** only show make/model predictions when the ResNet50 top-1 softmax score is at least 0.70 (70%).
- **Separate confidence scores:** keep detector confidence and classifier confidence as distinct values.
- **Timestamped records:** include local detection timestamps using the `Asia/Karachi` timezone and video timestamps where applicable.
- **Interactive dashboard:** switch between image, video, and live-camera modes; review detections and browse the supported vehicle categories.
- **Reproducible development notebooks:** dataset setup, EDA, preprocessing, training, evaluation, and inference/testing workflows.

## System architecture

### Runtime architecture

```mermaid
flowchart TD
    USER[User / Browser] --> WEB[React + Vite frontend<br/>Netlify]
    WEB -->|REST: image and video| API[FastAPI backend<br/>Render]
    WEB -->|WebSocket: JPEG frames| API
    API --> DET[YOLO26n detector]
    DET --> BOX[Vehicle bounding boxes]
    BOX --> CROP[Crop each detected vehicle]
    CROP --> CLS[Fine-tuned ResNet50<br/>19-class classifier]
    CLS --> THRESH[Apply 0.70 classifier threshold]
    THRESH --> OUT[Detection records and annotations]
    OUT --> STORE[Local outputs directory]
    STORE --> WEB
```

### Model development workflow

```mermaid
flowchart TD
    DATA[19-class image dataset] --> SETUP[dataset_setup]
    SETUP --> EDA[eda]
    EDA --> PREP[preprocessing_and_augmentation]
    PREP --> TRAIN[training]
    TRAIN --> EVAL[evaluation_and_results]
    TRAIN --> TEST[testing / inference]
    TEST --> API[FastAPI service]
    API --> UI[React frontend]
```

### Component responsibilities

| Component | Responsibility |
|---|---|
| Google Colab notebooks | Dataset verification, EDA, preprocessing, classifier training, evaluation, and inference/testing experiments. |
| ResNet50 | Classifies each detected vehicle crop into one of the 19 project classes. |
| YOLO26n | Proposes bounding boxes for supported COCO vehicle categories: car, bus, and truck. |
| FastAPI | Provides image/video REST endpoints, a live WebSocket endpoint, health status, and generated output files. |
| React + Vite | Provides the user interface for uploads, camera capture, and displaying results. |
| Docker + Docker Hub | Packages and distributes the backend container image. |
| Render | Hosts the FastAPI backend. |
| Netlify | Builds and hosts the static frontend. |

## Technology stack

| Area | Technologies |
|---|---|
| Programming languages | Python 3.11, JavaScript (ES modules) |
| Deep learning | PyTorch, torchvision, TensorFlow (`tf.data` image pipeline in the training workflow) |
| Classification model | Torchvision ResNet50 with ImageNet-pretrained initialization |
| Object detection | Ultralytics YOLO26n pretrained detector |
| Computer vision | OpenCV, Pillow, NumPy |
| Data analysis and metrics | pandas, Matplotlib, scikit-learn |
| Backend | FastAPI, Uvicorn, `python-multipart`, WebSocket, StaticFiles |
| Frontend | React 18, Vite 6, lucide-react |
| Containerization | Docker, Docker Compose |
| Deployment | Docker Hub, Render, Netlify |

## Supported vehicle classes

The classifier predicts one of the following 19 labels. Class spelling and capitalization are preserved to match the model's class mapping.

| # | Class | # | Class |
|---:|---|---:|---|
| 1 | `Daiatsu_Core` | 11 | `Suzuki_Mehran` |
| 2 | `Daiatsu_Mira` | 12 | `Suzuki_swift` |
| 3 | `Honda_City_aspire` | 13 | `Suzuki_wagonR_2015` |
| 4 | `Honda_civic_2007` | 14 | `Toyota_Aqua` |
| 5 | `Honda_civic_2018` | 15 | `Toyota_corolla_2007` |
| 6 | `Suzuki_alto_2007` | 16 | `Toyota_corolla_2011` |
| 7 | `Suzuki_alto_2019` | 17 | `Toyota_corolla_2016` |
| 8 | `Suzuki_cultus_2018` | 18 | `Toyota_Hiace_2012` |
| 9 | `Suzuki_cultus_2019` | 19 | `Toyota_Passo` |
| 10 | `Suzuki_highroof` | | |

## Repository structure

The following is the recommended consolidated GitHub repository layout. It uses the folder names requested for this project and keeps the backend's runtime model directory named `models` (plural), as required by `fastapi/app/config.py`.

```text
AutoVision-AI/
├── README.md
│
├── model/
│   └── resnet50_best.pth          # Canonical fine-tuned ResNet50 checkpoint
│
├── fastapi/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── inference.py
│   │   └── main.py
│   ├── models/                    # Runtime model assets loaded by the API
│   │   ├── resnet50_best.pth      # Runtime copy of the root model checkpoint
│   │   ├── yolo26n.pt
│   │   ├── class_mapping.json
│   │   └── resnet50_model_config.json
│   ├── outputs/                  # Generated by the API at runtime
│   ├── .env.example
│   ├── .dockerignore
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── main.jsx
│   │   └── styles.css
│   ├── index.html
│   ├── .env.example
│   ├── .env.production
│   ├── netlify.toml
│   └── package.json
│
├── notebook/
│   ├── 00_Project_Setup_and_Dataset_Verification.ipynb
│   ├── 01_Complete_EDA.ipynb
│   ├── 02_Data_Preprocessing_and_Augmentation.ipynb
│   ├── 03_ResNet50_Training.ipynb
│   ├── 04_ResNet50_Complete_Evaluation.ipynb
│   └── 05_Vehicle_Detection_and_OpenCV_Inference.ipynb
│
└── results/
    ├── dataset_setup/
    ├── eda/
    ├── preprocessing_and_augmentation/
    ├── training/
    └── evaluation_and_results/
```

**Model artifact placement:** keep the canonical trained classifier checkpoint at `model/resnet50_best.pth` in the repository root. The current FastAPI implementation loads model assets from `fastapi/models/`, so copy the checkpoint there as `fastapi/models/resnet50_best.pth` before running or building the backend image. That runtime directory must also contain `yolo26n.pt`; `class_mapping.json` and `resnet50_model_config.json` may be included to validate class ordering and preprocessing configuration.

**Results organization:** store exported artifacts from each notebook in its matching `results/` subdirectory: `dataset_setup/`, `eda/`, `preprocessing_and_augmentation/`, `training/`, and `evaluation_and_results/`. The `testing` notebook does not have a matching results folder in this layout.

## Notebook workflow

The notebooks are designed to run in Google Colab and use Google Drive to persist datasets, manifests, checkpoints, and exported results.

| Workflow name | Notebook file | Purpose |
|---|---|---|
| `dataset_setup` | `00_Project_Setup_and_Dataset_Verification.ipynb` | Checks the dataset structure and expected class folders, scans readable images, and creates a consistent class mapping and image manifest. |
| `eda` | `01_Complete_EDA.ipynb` | Explores class distribution, image properties, brightness/contrast, sharpness, and duplicate or near-duplicate candidates. |
| `preprocessing_and_augmentation` | `02_Data_Preprocessing_and_Augmentation.ipynb` | Creates duplicate-aware train/validation/test manifests, resizes and normalizes images, and applies training-only augmentation. |
| `training` | `03_ResNet50_Training.ipynb` | Fine-tunes the ImageNet-initialized ResNet50 classifier and saves the best validation-selected checkpoint. |
| `evaluation_and_results` | `04_ResNet50_Complete_Evaluation.ipynb` | Evaluates the selected checkpoint on the held-out test manifest and exports classification metrics, confusion matrices, confidence diagnostics, and misclassified examples. |
| `testing` | `05_Vehicle_Detection_and_OpenCV_Inference.ipynb` | Combines YOLO26n detection and ResNet50 classification for image, video, and camera-frame inference experiments. |

## Dataset and preprocessing

### Dataset organization

The notebooks expect an image-folder dataset with one directory per make/model category. The configured dataset folder in the setup workflow is `final fyp ds`; update the dataset path in the notebook if your Google Drive location differs.

```text
final fyp ds/
├── Daiatsu_Core/
├── Daiatsu_Mira/
├── Honda_City_aspire/
├── Honda_civic_2007/
├── Honda_civic_2018/
├── Suzuki_alto_2007/
├── Suzuki_alto_2019/
├── Suzuki_cultus_2018/
├── Suzuki_cultus_2019/
├── Suzuki_highroof/
├── Suzuki_Mehran/
├── Suzuki_swift/
├── Suzuki_wagonR_2015/
├── Toyota_Aqua/
├── Toyota_corolla_2007/
├── Toyota_corolla_2011/
├── Toyota_corolla_2016/
├── Toyota_Hiace_2012/
└── Toyota_Passo/
```

The supplied repository artifacts do not include the original image dataset or a verified public download URL. Dataset size and per-class image counts should be taken from the executed dataset setup and EDA outputs.

### Preprocessing

- Images are converted to RGB and resized to **256 × 256**.
- The target split is **70% training, 15% validation, and 15% test**.
- Duplicate-aware grouping is used when constructing the splits to reduce leakage from repeated images.
- Training transforms include horizontal flipping, small affine changes, color jitter, occasional darker-image augmentation, and occasional Gaussian blur.
- Validation and test inputs use deterministic resizing, tensor conversion, and ImageNet normalization; random augmentation is reserved for training.
- ImageNet normalization uses mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
- Brightness thresholds are exploratory indicators. They are not treated as ground-truth day/night labels without manual verification.

## Models and training

### YOLO26n vehicle detector

The inference pipeline loads `yolo26n.pt` through Ultralytics. It filters predictions to the following COCO class IDs:

| COCO class ID | Category |
|---:|---|
| `2` | Car |
| `5` | Bus |
| `7` | Truck |

| Detector setting | Value |
|---|---:|
| Confidence threshold | `0.20` |
| IoU threshold | `0.50` |
| Input image size | `640` |

YOLO26n is used as a pretrained detector; it is not the project's custom 19-class classifier. Detector confidence is recorded separately from ResNet50 classification confidence.

### ResNet50 classifier

The classifier is based on `torchvision.models.resnet50`, initialized from ImageNet-pretrained weights during training. Its final fully connected layer is replaced with 19 output units. The training workflow uses staged fine-tuning: classifier head, `layer4` plus the head, and then full-network fine-tuning.

| Classifier setting | Value |
|---|---|
| Architecture | ResNet50 |
| Number of output classes | 19 |
| Input size | 256 × 256 RGB |
| Normalization mean | `[0.485, 0.456, 0.406]` |
| Normalization standard deviation | `[0.229, 0.224, 0.225]` |
| Inference acceptance threshold | `0.70` |

The training workflow includes AdamW optimization, label smoothing, class weighting, gradient clipping, learning-rate scheduling, early stopping, and mixed precision when CUDA is available. The selected checkpoint is chosen using validation macro F1, with validation accuracy used as a tie-breaker. The held-out test split is reserved for evaluation and is not used for model selection.

**Confidence interpretation:** `classification_confidence` is the maximum ResNet50 softmax score for the predicted class. It is not necessarily a calibrated probability and should not be interpreted as a guarantee of correctness. The 70% threshold is an inference filter.

## Results and evaluation

The project reports the following validation metrics for the selected ResNet50 checkpoint:

| Metric | Result |
|---|---:|
| Validation accuracy (Top-1) | **97.92%** |
| Validation macro F1-score | **0.9767** |
| Top-5 accuracy | **99.54%** |

These values describe validation performance. Keep them separate from held-out test metrics when reporting model performance. The evaluation notebook is designed to produce held-out test accuracy, Top-5 accuracy, balanced accuracy, macro/micro/weighted precision and recall, F1 scores, per-class metrics, confusion matrices, confidence diagnostics, and misclassification exports. Day/night/dusk subgroup metrics should only be reported when the corresponding test images have verified lighting labels.

The reported classifier metrics measure make/model classification on the evaluation data. They do not represent detector mAP, bounding-box localization accuracy, multi-object tracking accuracy, or an end-to-end detection benchmark.

## Local setup

The backend and frontend run as separate applications. Start each in its own terminal.

### Prerequisites

- Python 3.11
- Node.js and npm compatible with Vite 6
- Git
- The model assets listed below
- A webcam and browser permission for live-camera testing

### 1. Clone the repository

```bash
git clone https://github.com/haseebchaudhary-dev/AutoVision-AI.git
cd AutoVision-AI
```

Replace the repository URL and folder name with your actual GitHub repository details.

### 2. Configure model files

Keep the trained classifier checkpoint in the repository-level `model/` directory:

```text
model/resnet50_best.pth
```

The backend runtime expects a copy in `fastapi/models/`. From the repository root, prepare that directory as follows.

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force fastapi\models
Copy-Item model\resnet50_best.pth fastapi\models\resnet50_best.pth
```

macOS / Linux:

```bash
mkdir -p fastapi/models
cp model/resnet50_best.pth fastapi/models/resnet50_best.pth
```

Place the remaining backend model assets in `fastapi/models/`:

| File | Requirement | Purpose |
|---|---|---|
| `resnet50_best.pth` | Required | Runtime copy of the fine-tuned 19-class ResNet50 checkpoint. |
| `yolo26n.pt` | Required | Pretrained YOLO26n detection weights. |
| `class_mapping.json` | Optional but recommended | Confirms the class-name ordering expected by the API. |
| `resnet50_model_config.json` | Optional | Supplies input-size and normalization configuration; API defaults are used if absent. |

The backend validates the checkpoint structure and expected 19-class order during startup. The model weight files are not included in the source archives and must be supplied before running or building the API image.

### 3. Install and run the FastAPI backend

On Windows PowerShell:

```powershell
cd fastapi
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

On macOS or Linux:

```bash
cd fastapi
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The API loads both models during startup. Confirm that the health endpoint responds:

- API root: <http://127.0.0.1:8000/>
- Health: <http://127.0.0.1:8000/health>
- Swagger UI: <http://127.0.0.1:8000/docs>
- OpenAPI schema: <http://127.0.0.1:8000/openapi.json>

### 4. Install and run the React frontend

Open a second terminal from the repository root:

```bash
cd frontend
npm install
```

Create `.env.local` in `frontend/` for local development:

```dotenv
VITE_API_BASE_URL=http://127.0.0.1:8000
VITE_WS_URL=ws://127.0.0.1:8000/api/v1/live
```

Start the development server:

```bash
npm run dev
```

Open <http://localhost:5173>. Use `localhost` or HTTPS for camera access; browsers generally block camera access from plain-HTTP LAN/IP addresses.

### 5. Run an inference test

1. Start FastAPI and confirm `/health` reports `model_loaded: true`.
2. Start Vite and open the dashboard.
3. Select image or video analysis, choose a supported media file, and start detection.
4. For live inference, select the live-camera mode, allow camera access, and start the stream.

## API reference

The FastAPI service is deployed at `https://autovision-ai-k8ms.onrender.com`.

- API root: <https://autovision-ai-k8ms.onrender.com/>
- Health: <https://autovision-ai-k8ms.onrender.com/health>
- Swagger UI: <https://autovision-ai-k8ms.onrender.com/docs>
- OpenAPI JSON: <https://autovision-ai-k8ms.onrender.com/openapi.json>

### Endpoint summary

| Method | Endpoint | Request | Description |
|---|---|---|---|
| `GET` | `/` | None | Returns the API name and documentation/health paths. |
| `GET` | `/health` | None | Reports service status, whether the inference engine is loaded, and the classifier threshold. |
| `POST` | `/api/v1/detect/image` | `multipart/form-data`, field `file` | Detects and classifies vehicles in an image. |
| `POST` | `/api/v1/detect/video` | `multipart/form-data`, field `file` | Processes a video of up to 60 seconds. |
| `WS` | `/api/v1/live` | Binary JPEG messages | Processes browser-camera frames and returns detections plus an annotated JPEG. |
| `GET` | `/outputs/{path}` | None | Serves generated annotated media, crops, and JSON reports. |

### Health check

```bash
curl http://127.0.0.1:8000/health
```

Example response:

```json
{
  "status": "ok",
  "model_loaded": true,
  "classification_threshold": 0.7
}
```

### Image detection

Request:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/detect/image" \
  -F "file=@vehicle.jpg"
```

The request uses `multipart/form-data` with the upload field named `file`. The API checks the image content type and attempts to decode the uploaded bytes with OpenCV.

Response shape:

```json
{
  "run_id": "image_<generated-id>",
  "source": "vehicle.jpg",
  "detection_count": 1,
  "annotated_image_url": "/outputs/image_<generated-id>/annotated.jpg",
  "detections": [
    {
      "make_model": "Toyota_corolla_2016",
      "classification_confidence": 0.91,
      "detector_confidence": 0.87,
      "detection_time": "<ISO-8601 timestamp, Asia/Karachi>",
      "video_timestamp_seconds": null,
      "bbox_xyxy": [120, 80, 620, 430],
      "crop_url": "/outputs/image_<generated-id>/vehicle_001_Toyota_corolla_2016.jpg"
    }
  ],
  "report_url": "/outputs/image_<generated-id>/detections.json"
}
```

### Video detection

Request:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/detect/video" \
  -F "file=@traffic_clip.mp4"
```

The API accepts `.mp4`, `.mov`, `.avi`, `.mkv`, and `.webm` files up to 60 seconds long. It samples frames at an interval based on the video's frame rate (approximately two inference samples per second for typical frame rates), annotates the processed frames, and writes an MP4 output.

Response shape:

```json
{
  "run_id": "video_<generated-id>",
  "duration_seconds": 18.4,
  "detection_events": 2,
  "annotated_video_url": "/outputs/video_<generated-id>/annotated.mp4",
  "detections": [
    {
      "make_model": "Honda_civic_2018",
      "classification_confidence": 0.88,
      "detector_confidence": 0.83,
      "detection_time": "<ISO-8601 timestamp, Asia/Karachi>",
      "video_timestamp_seconds": 3.0,
      "bbox_xyxy": [90, 70, 550, 390],
      "crop_url": "/outputs/video_<generated-id>/vehicle_001_Honda_civic_2018.jpg"
    }
  ],
  "report_url": "/outputs/video_<generated-id>/detections.json"
}
```

The same physical vehicle may appear in multiple sampled-frame records. The current API does not assign persistent tracking IDs or merge records across frames.

### Live camera WebSocket

Local endpoint:

```text
ws://127.0.0.1:8000/api/v1/live
```

Deployed endpoint:

```text
wss://autovision-ai-k8ms.onrender.com/api/v1/live
```

The browser captures a frame, encodes it as JPEG, and sends the JPEG bytes as a binary WebSocket message. The server responds with a JSON message containing detections and an annotated JPEG encoded as Base64.

Example response:

```json
{
  "detections": [
    {
      "make_model": "Suzuki_alto_2019",
      "classification_confidence": 0.86,
      "detector_confidence": 0.80,
      "detection_time": "<ISO-8601 timestamp, Asia/Karachi>",
      "video_timestamp_seconds": null,
      "bbox_xyxy": [50, 40, 300, 250],
      "crop_url": "/outputs/live/vehicle_001_Suzuki_alto_2019.jpg"
    }
  ],
  "annotated_jpeg_base64": "<base64-encoded-jpeg>"
}
```

The live endpoint processes each received frame independently. It does not implement persistent vehicle tracking or multi-frame confirmation.

### Error handling

The API raises HTTP errors for invalid or undecodable image uploads, unsupported video extensions, videos that cannot be opened, and videos longer than 60 seconds. Common status codes include `400` for invalid media and `413` for videos exceeding the duration limit. Missing or incompatible required model files prevent the inference engine from loading at application startup.

## Deployment

### Backend: Docker Hub and Render

The backend is packaged as a Docker image and is deployed as a Render web service. The Dockerfile uses Python 3.11, installs the system libraries needed by OpenCV and PyTorch, installs `requirements.txt`, copies the FastAPI application and model directory, and starts Uvicorn on port `8000`.

The published Docker Hub repository is [**`haseeb8184/autovision-ai`**](https://hub.docker.com/r/haseeb8184/autovision-ai). The `latest` tag is referenced in the commands below.

Pull the published backend image:

```bash
docker pull haseeb8184/autovision-ai:latest
```

To build and push an updated image from the `fastapi/` directory (after placing the required assets in `fastapi/models/`):

```bash
docker build -t haseeb8184/autovision-ai:latest .
docker push haseeb8184/autovision-ai:latest
```

To run the pulled image locally and expose the API on port `8000`:

```bash
docker run -d --name autovision-ai-api -p 8000:8000 -v "${PWD}/outputs:/app/outputs" haseeb8184/autovision-ai:latest
```

The backend image name follows the Docker Hub namespace/repository format: `haseeb8184/autovision-ai`; the colon separates the image tag (`latest`).

Configure the Render web service to use the updated image and expose port `8000`. The current API base URL is:

<https://autovision-ai-k8ms.onrender.com>

The backend writes generated media and JSON reports to its local `outputs/` directory. Treat this as runtime storage; generated files may not be durable across container replacement or restart unless persistent storage is configured.

### Frontend: Netlify

The React application is built with Vite and deployed on Netlify. The repository includes `netlify.toml` with the production build settings:

```toml
[build]
  command = "npm run build"
  publish = "dist"

[[redirects]]
  from = "/*"
  to = "/index.html"
  status = 200
```

Set the following Netlify environment variables for the production build:

```dotenv
VITE_API_BASE_URL=https://autovision-ai-k8ms.onrender.com
VITE_WS_URL=wss://autovision-ai-k8ms.onrender.com/api/v1/live
```

After changing build environment variables, trigger a new Netlify deployment. The deployed frontend is available at:

<https://autovision-ai.netlify.app/>

**CORS configuration:** the supplied FastAPI starter currently configures wildcard CORS origins. Before using the service with a production audience, restrict `allow_origins` in `fastapi/app/main.py` to the deployed Netlify origin and any required local development origin, then rebuild and redeploy the backend.

## Future improvements

- Fine-tune and evaluate the vehicle detector on domain-specific daytime and nighttime vehicle images.
- Add persistent multi-object tracking and event de-duplication across video and live-camera frames.
- Add probability calibration and confidence-threshold analysis by vehicle class and lighting condition.
- Move generated media from ephemeral local storage to persistent object storage and introduce retention controls.
- Add authentication, upload-size limits, structured logging, and automated backend/frontend tests.

## Contributing

Contributions are welcome. For a focused change:

1. Fork the repository and create a feature branch.
2. Keep model class ordering and preprocessing consistent across training and inference.
3. Add or update tests and documentation for behavior changes.
4. Run the relevant notebook, backend, or frontend checks before opening a pull request.
5. Describe the change, validation performed, and any impact on model artifacts or API contracts.

Do not commit datasets, model checkpoints, generated video outputs, credentials, or private environment files unless repository storage and access have been intentionally configured for them.

## Keep learning and connect

Computer Vision and Deep Learning continue to evolve, creating new opportunities to build smarter systems and solve real-world problems. If you're looking to **upgrade your knowledge, strengthen your hands-on skills, and stay current with developments in Computer Vision and Deep Learning, you're in the right place**. Explore the project, experiment with the live application, and use it as a practical starting point for your own ideas and implementations.

**Ready to explore? [Try AutoVision AI](https://autovision-ai.netlify.app/)**

For technical discussions, knowledge sharing, collaboration, or project opportunities, you're welcome to connect.

### Author

**Haseeb Chaudhary**

- **GitHub:** [haseebchaudhary-dev](https://github.com/haseebchaudhary-dev)
- **Email:** [haseebchaudhary.dev@gmail.com](mailto:haseebchaudhary.dev@gmail.com)
