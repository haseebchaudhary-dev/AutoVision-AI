from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = MODEL_DIR / "resnet50_best.pth"
DETECTOR_PATH = MODEL_DIR / "yolo26n.pt"
CLASS_MAPPING_PATH = MODEL_DIR / "class_mapping.json"
MODEL_CONFIG_PATH = MODEL_DIR / "resnet50_model_config.json"

CLASS_NAMES = [
    "Daiatsu_Core", "Daiatsu_Mira", "Honda_City_aspire",
    "Honda_civic_2007", "Honda_civic_2018", "Suzuki_alto_2007",
    "Suzuki_alto_2019", "Suzuki_cultus_2018", "Suzuki_cultus_2019",
    "Suzuki_highroof", "Suzuki_Mehran", "Suzuki_swift",
    "Suzuki_wagonR_2015", "Toyota_Aqua", "Toyota_corolla_2007",
    "Toyota_corolla_2011", "Toyota_corolla_2016", "Toyota_Hiace_2012",
    "Toyota_Passo",
]
CLASSIFICATION_CONFIDENCE_THRESHOLD = 0.70
DETECTOR_CONFIDENCE_THRESHOLD = 0.40
DETECTOR_IOU = 0.50
DETECTOR_IMAGE_SIZE = 640
MAX_VIDEO_SECONDS = 60
IMAGE_SIZE = (256, 256)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
TIMEZONE = "Asia/Karachi"
ALLOWED_DETECTOR_CLASSES = [2, 5, 7]  
