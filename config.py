from pathlib import Path

BASE_DIR = Path(__file__).parent

# Point these paths to your trained weights when they are ready.
DAMAGE_MODEL_PATH = BASE_DIR / "models" / "parcel-damage.pt"
COUNT_MODEL_PATH = BASE_DIR / "models" / "parcel-count.pt"
HELMET_MODEL_PATH = BASE_DIR / "models" / "helmet-detection.pt"
VEHICLE_MODEL_PATH = BASE_DIR / "models" / "vehicle-classify.pt"

CONFIDENCE_THRESHOLD = 0.25

# Keep batch requests bounded to avoid processing too many images at once.
MAX_BATCH_SIZE = 20

