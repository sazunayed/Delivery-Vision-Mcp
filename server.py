#MCP server for delivery-focused YOLO computer vision tools

from pathlib import Path

from mcp.server.fastmcp import FastMCP
from ultralytics import YOLO
from PIL import Image

import config

mcp = FastMCP("DeliveryVision")

# Load each model only when a tool needs it so the server starts quickly.
_models: dict[str, YOLO] = {}


def _get_model(name: str, path: Path) -> YOLO:
    #Load and cache a model, with a clear error if its weights are missing.
    if name not in _models:
        if not path.exists():
            raise FileNotFoundError(
                f"No weights found at {path}. Train a model for this task "
                "and drop the .pt file there, or point config.py at one."
            )
        _models[name] = YOLO(str(path))
    return _models[name]


def _validate_image(image_path: str) -> Path:
    #Check that the path exists and points to a readable image.
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    try:
        with Image.open(path) as img:
            img.verify()
    except Exception as e:
        raise ValueError(f"File at {image_path} is not a valid image: {e}")
    return path


def _safe_run(fn, *args, **kwargs) -> str:
    #Run a tool and return a clean error message if something goes wrong.
    try:
        return fn(*args, **kwargs)
    except FileNotFoundError as e:
        return f"Setup error: {e}"
    except ValueError as e:
        return f"Input error: {e}"
    except Exception as e:
        return f"Unexpected error while processing: {e}"


def _damage_severity(model: YOLO, image_path: str, boxes) -> tuple[str, list[str]]:
    #Estimate damage severity from detection confidence and affected area.
    with Image.open(image_path) as img:
        image_area = img.width * img.height

    findings = []
    max_conf = 0.0
    damaged_area = 0.0
    for box in boxes:
        cls_name = model.names[int(box.cls)]
        conf = float(box.conf)
        max_conf = max(max_conf, conf)
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        damaged_area += max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))
        findings.append(f"- {cls_name}: {conf:.2f} confidence")

    area_pct = min(100.0, (damaged_area / image_area) * 100) if image_area else 0.0

    # Balance model confidence with the amount of damage visible in the frame.
    score = (max_conf * 0.6) + (min(area_pct, 100) / 100 * 0.4)
    if score >= 0.6:
        severity = "High"
    elif score >= 0.3:
        severity = "Moderate"
    else:
        severity = "Low"

    findings.append(f"- Damaged area: ~{area_pct:.1f}% of frame")
    return severity, findings


@mcp.tool()
def detect_package_damage(image_path: str) -> str:
    #Detect and classify damage on a package or parcel image.
    def _run():
        path = _validate_image(image_path)
        model = _get_model("damage", config.DAMAGE_MODEL_PATH)
        results = model.predict(str(path), conf=config.CONFIDENCE_THRESHOLD)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return "No damage detected. Package appears intact."
        severity, findings = _damage_severity(model, str(path), boxes)
        return f"Damage detected (severity: {severity}):\n" + "\n".join(findings)

    return _safe_run(_run)


@mcp.tool()
def detect_damage_batch(image_paths: list[str]) -> str:
    #Run damage detection across several images and summarize the results.
    def _run():
        paths = image_paths[: config.MAX_BATCH_SIZE]
        skipped = len(image_paths) - len(paths)

        lines = []
        damaged_count = 0
        for p in paths:
            result = detect_package_damage(p)
            is_damaged = "Damage detected" in result
            damaged_count += int(is_damaged)
            tag = "DAMAGED" if is_damaged else "OK"
            lines.append(f"[{tag}] {p}")

        summary = (
            f"{damaged_count}/{len(paths)} parcels flagged as damaged.\n\n"
            + "\n".join(lines)
        )
        if skipped:
            summary += f"\n\n({skipped} image(s) skipped, batch limit is {config.MAX_BATCH_SIZE})"
        return summary

    return _safe_run(_run)


@mcp.tool()
def count_parcels(image_path: str) -> str:
    #Count the parcels or boxes visible in an image.
    def _run():
        path = _validate_image(image_path)
        model = _get_model("count", config.COUNT_MODEL_PATH)
        results = model.predict(str(path), conf=config.CONFIDENCE_THRESHOLD)
        boxes = results[0].boxes
        count = 0 if boxes is None else len(boxes)
        return f"{count} parcel(s) detected in the image."

    return _safe_run(_run)


@mcp.tool()
def verify_helmet(image_path: str) -> str:
    #Check whether a rider in an image is wearing a helmet.
    def _run():
        path = _validate_image(image_path)
        model = _get_model("helmet", config.HELMET_MODEL_PATH)
        results = model.predict(str(path), conf=config.CONFIDENCE_THRESHOLD)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return "No rider or helmet detected in the image."

        labels = [model.names[int(b.cls)] for b in boxes]
        has_helmet = any("helmet" in l.lower() and "no" not in l.lower() for l in labels)
        no_helmet = any("no" in l.lower() and "helmet" in l.lower() for l in labels)

        if has_helmet and not no_helmet:
            return "Compliant: rider is wearing a helmet."
        if no_helmet:
            return "Non-compliant: rider is not wearing a helmet."
        return f"Inconclusive. Detected labels: {', '.join(labels)}"

    return _safe_run(_run)


@mcp.tool()
def classify_vehicle_type(image_path: str) -> str:
    #Classify the vehicle type visible in an image.
    def _run():
        path = _validate_image(image_path)
        model = _get_model("vehicle", config.VEHICLE_MODEL_PATH)
        results = model.predict(str(path), conf=config.CONFIDENCE_THRESHOLD)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return "No vehicle detected in the image."
        best = max(boxes, key=lambda b: float(b.conf))
        label = model.names[int(best.cls)]
        conf = float(best.conf)
        return f"Vehicle type: {label} ({conf:.2f} confidence)"

    return _safe_run(_run)


@mcp.tool()
def list_available_tools() -> str:
    #List the available vision tools and model status.
    tool_lines = [
        "- detect_package_damage(image_path): damage type + severity",
        "- detect_damage_batch(image_paths): batch damage check, up to "
        f"{config.MAX_BATCH_SIZE} images",
        "- count_parcels(image_path): counts boxes/parcels in an image",
        "- verify_helmet(image_path): rider helmet compliance check",
        "- classify_vehicle_type(image_path): bike/CNG/car/rickshaw classification",
    ]
    model_paths = {
        "damage": config.DAMAGE_MODEL_PATH,
        "count": config.COUNT_MODEL_PATH,
        "helmet": config.HELMET_MODEL_PATH,
        "vehicle": config.VEHICLE_MODEL_PATH,
    }
    status_lines = [
        f"- {name}: {'ready' if p.exists() else 'missing weights at ' + str(p)}"
        for name, p in model_paths.items()
    ]
    return (
        "Available tools:\n" + "\n".join(tool_lines)
        + "\n\nModel status:\n" + "\n".join(status_lines)
    )


if __name__ == "__main__":
    mcp.run()
