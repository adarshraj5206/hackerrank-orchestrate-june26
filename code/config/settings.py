import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATASET_DIR = BASE_DIR / "dataset"
IMAGES_DIR = DATASET_DIR / "images"

# Input Files
CLAIMS_CSV = DATASET_DIR / "claims.csv"
SAMPLE_CLAIMS_CSV = DATASET_DIR / "sample_claims.csv"
USER_HISTORY_CSV = DATASET_DIR / "user_history.csv"
EVIDENCE_REQUIREMENTS_CSV = DATASET_DIR / "evidence_requirements.csv"

# Output Files
OUTPUT_CSV = BASE_DIR / "output.csv"
EVALUATION_DIR = BASE_DIR / "code" / "evaluation"
EVALUATION_REPORT = EVALUATION_DIR / "evaluation_report.md"

# VLM API Configuration
# Default based on available key, override via environment
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", os.environ.get("GOOGLE_API_KEY", ""))

# Preferred VLM provider ('openai' or 'gemini')
VLM_PROVIDER = os.environ.get(
    "VLM_PROVIDER", 
    "gemini" if GEMINI_API_KEY else "openai"
)

# Model mappings
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")

# API Parameter Defaults
TEMPERATURE = 0.0
MAX_TOKENS = 1200
TIMEOUT = 30.0
MAX_RETRIES = 4

# Allowed values according to schema
ALLOWED_CLAIM_STATUS = ["supported", "contradicted", "not_enough_information"]

ALLOWED_ISSUE_TYPES = [
    "dent", "scratch", "crack", "glass_shatter", "broken_part",
    "missing_part", "torn_packaging", "crushed_packaging",
    "water_damage", "stain", "none", "unknown"
]

ALLOWED_CAR_PARTS = [
    "front_bumper", "rear_bumper", "door", "hood", "windshield",
    "side_mirror", "headlight", "taillight", "fender", "quarter_panel",
    "body", "unknown"
]

ALLOWED_LAPTOP_PARTS = [
    "screen", "keyboard", "trackpad", "hinge", "lid", "corner",
    "port", "base", "body", "unknown"
]

ALLOWED_PACKAGE_PARTS = [
    "box", "package_corner", "package_side", "seal", "label",
    "contents", "item", "unknown"
]

ALLOWED_RISK_FLAGS = [
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required"
]

ALLOWED_SEVERITY = ["none", "low", "medium", "high", "unknown"]
