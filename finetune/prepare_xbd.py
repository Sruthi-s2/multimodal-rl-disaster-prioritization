import json
import csv
from pathlib import Path


def prepare_xbd_pairs(xbd_root: str, output_csv: str, max_samples: int = None):
    """Parse xBD dataset, generate paired text reports, and write labels.csv."""
    from finetune.settings import XBD_DAMAGE_TO_PRIORITY, LABELS_CSV

    xbd_root = Path(xbd_root)
    output_csv = Path(output_csv) if output_csv else LABELS_CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    splits = ["train", "tier3", "test"]
    rows = []

    for split in splits:
        images_dir = xbd_root / split / "images"
        labels_dir = xbd_root / split / "labels"

        if not images_dir.exists():
            continue

        for img_path in sorted(images_dir.glob("*_post_disaster.png")):
            stem = img_path.stem
            json_path = labels_dir / f"{stem}.json"

            if not json_path.exists():
                continue

            damage_label = _extract_dominant_damage(json_path)
            priority = XBD_DAMAGE_TO_PRIORITY.get(damage_label, "request_more_info")
            event_id = stem.split("_post_disaster")[0]
            text = _generate_report_text(damage_label, event_id)

            rows.append({
                "image_file": str(img_path),
                "text": text,
                "priority": priority,
                "damage_level": damage_label,
                "split": split,
            })

            if max_samples and len(rows) >= max_samples:
                break

        if max_samples and len(rows) >= max_samples:
            break

    _write_csv(rows, output_csv)
    print(f"Prepared {len(rows)} paired samples → {output_csv}")
    _print_distribution(rows)
    return rows


def _extract_dominant_damage(json_path: Path) -> str:
    with open(json_path) as f:
        data = json.load(f)

    damage_counts = {}
    for feature in data.get("features", {}).get("xy", []):
        props = feature.get("properties", {})
        label = props.get("subtype", "no-damage")
        damage_counts[label] = damage_counts.get(label, 0) + 1

    if not damage_counts:
        return "no-damage"

    severity_order = ["destroyed", "major-damage", "minor-damage", "no-damage", "un-classified"]
    for level in severity_order:
        if damage_counts.get(level, 0) > 0:
            return level

    return max(damage_counts, key=damage_counts.get)


def _generate_report_text(damage_label: str, event_id: str) -> str:
    disaster_type = _infer_disaster_type(event_id)

    templates = {
        "destroyed": (
            f"Catastrophic {disaster_type} event recorded. Widespread structural collapse and "
            f"total infrastructure destruction observed across the affected zone. "
            f"Multiple buildings completely destroyed. Immediate emergency response required."
        ),
        "major-damage": (
            f"Severe {disaster_type} damage detected. Significant structural failures and "
            f"major infrastructure disruption reported. Several buildings heavily damaged. "
            f"Urgent response and rescue operations needed."
        ),
        "minor-damage": (
            f"Moderate {disaster_type} impact observed. Partial structural damage and localized "
            f"infrastructure disruption identified. Limited building damage reported. "
            f"Monitoring and assessment recommended."
        ),
        "no-damage": (
            f"Minimal {disaster_type} impact detected. No significant structural damage or "
            f"infrastructure disruption observed. Area appears largely intact. "
            f"Standard monitoring protocols advised."
        ),
        "un-classified": (
            f"Damage assessment inconclusive for {disaster_type} event. "
            f"Insufficient data to determine severity level. Further analysis required."
        ),
    }

    return templates.get(damage_label, templates["un-classified"])


def _infer_disaster_type(event_id: str) -> str:
    event_id_lower = event_id.lower()
    if any(k in event_id_lower for k in ["hurricane", "cyclone", "matthew", "michael", "florence", "harvey", "irma"]):
        return "hurricane"
    if any(k in event_id_lower for k in ["flood", "flooding"]):
        return "flood"
    if any(k in event_id_lower for k in ["fire", "wildfire"]):
        return "wildfire"
    if any(k in event_id_lower for k in ["earthquake", "quake", "palu", "mexico"]):
        return "earthquake"
    if any(k in event_id_lower for k in ["tornado"]):
        return "tornado"
    if any(k in event_id_lower for k in ["tsunami"]):
        return "tsunami"
    if any(k in event_id_lower for k in ["volcano"]):
        return "volcano"
    return "disaster"


def _write_csv(rows: list, output_csv: Path):
    fieldnames = ["image_file", "text", "priority", "damage_level", "split"]
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _print_distribution(rows: list):
    from collections import Counter
    dist = Counter(r["priority"] for r in rows)
    for label, count in sorted(dist.items()):
        print(f"  {label}: {count}")
