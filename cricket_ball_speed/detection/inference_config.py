"""
Centralized 1280x1280 Inference Configuration for Cricket Ball Speed Detection.
Single source of truth shared across BallDetector, TiledInferenceEngine,
StumpsDetector, PitchDetector, Main Pipeline, and FastAPI backend.
"""

from dataclasses import dataclass
from typing import Dict, Any, Tuple, List

PRODUCTION_INFERENCE_SIZE: int = 1280
PRODUCTION_INPUT_SIZE: Tuple[int, int] = (PRODUCTION_INFERENCE_SIZE, PRODUCTION_INFERENCE_SIZE)
DEFAULT_BALL_MODEL_PATH: str = "models/ball.pt"
DEFAULT_BALL_CLASS_IDS: List[int] = [0]
DEFAULT_TILE_OVERLAP: float = 0.20


@dataclass(frozen=True)
class InferenceConfig:
    """Resolved production inference parameters locked to 1280x1280."""
    model_path: str = DEFAULT_BALL_MODEL_PATH
    model_architecture: str = "YOLO11m"
    imgsz: int = PRODUCTION_INFERENCE_SIZE
    input_size: Tuple[int, int] = PRODUCTION_INPUT_SIZE
    ball_class_id: int = 0
    ball_classes: Tuple[int, ...] = (0,)
    device: str = "auto"
    use_fp16_if_supported: bool = False
    tiled_enabled: bool = False
    tile_width: int = PRODUCTION_INFERENCE_SIZE
    tile_height: int = PRODUCTION_INFERENCE_SIZE
    overlap_ratio_x: float = DEFAULT_TILE_OVERLAP
    overlap_ratio_y: float = DEFAULT_TILE_OVERLAP
    tile_min_conf: float = 0.12
    merge_iou_threshold: float = 0.35
    merge_method: str = "wbf"


def coerce_1280_size(value: Any) -> int:
    """
    Validates that any configured inference dimension equals 1280.
    Raises ValueError if an unsupported 640 setting is injected into production.
    """
    if isinstance(value, (list, tuple)) and len(value) >= 1:
        dim = int(value[0])
    elif value is None:
        dim = PRODUCTION_INFERENCE_SIZE
    else:
        dim = int(value)
    if dim != PRODUCTION_INFERENCE_SIZE:
        raise ValueError(
            f"Unsupported inference size {dim}: production YOLO11m pipeline requires {PRODUCTION_INFERENCE_SIZE}x{PRODUCTION_INFERENCE_SIZE}."
        )
    return PRODUCTION_INFERENCE_SIZE


def load_inference_config(model_config: Dict[str, Any]) -> InferenceConfig:
    """Builds a validated InferenceConfig from model_config.yaml dictionary."""
    models = model_config.get("models", {}) if isinstance(model_config, dict) else {}
    ball_cfg = models.get("ball", {})
    inf_cfg = model_config.get("inference", {}) if isinstance(model_config, dict) else {}
    tiled_cfg = inf_cfg.get("tiled_inference", {})

    imgsz = coerce_1280_size(inf_cfg.get("imgsz", ball_cfg.get("input_size", PRODUCTION_INFERENCE_SIZE)))
    classes = tuple(int(c) for c in ball_cfg.get("classes", DEFAULT_BALL_CLASS_IDS)) or (0,)

    return InferenceConfig(
        model_path=str(ball_cfg.get("path", DEFAULT_BALL_MODEL_PATH)),
        model_architecture=str(ball_cfg.get("architecture", "YOLO11m")),
        imgsz=imgsz,
        input_size=(imgsz, imgsz),
        ball_class_id=classes[0],
        ball_classes=classes,
        device=str(inf_cfg.get("device", "auto")),
        use_fp16_if_supported=bool(inf_cfg.get("half_precision", False)),
        tiled_enabled=bool(tiled_cfg.get("enabled", False)),
        tile_width=int(tiled_cfg.get("tile_width", imgsz)),
        tile_height=int(tiled_cfg.get("tile_height", imgsz)),
        overlap_ratio_x=float(tiled_cfg.get("overlap_ratio_x", DEFAULT_TILE_OVERLAP)),
        overlap_ratio_y=float(tiled_cfg.get("overlap_ratio_y", DEFAULT_TILE_OVERLAP)),
        tile_min_conf=float(tiled_cfg.get("tile_min_conf", 0.12)),
        merge_iou_threshold=float(tiled_cfg.get("merge_iou_threshold", 0.35)),
        merge_method=str(tiled_cfg.get("merge_method", "wbf")),
    )
