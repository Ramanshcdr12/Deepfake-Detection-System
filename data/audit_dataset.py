import argparse
import json
import os
import random
import sys
from pathlib import Path

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from data.preprocess import FaceExtractor


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".mp4", ".avi", ".mov"}


def infer_label_from_path(file_path):
    parts = {part.lower() for part in Path(file_path).parts}
    if "fake" in parts or "deepfake" in parts:
        return 1.0
    if "real" in parts or "legit" in parts:
        return 0.0
    raise ValueError(
        f"Could not infer label from path '{file_path}'. Expected parent folder names like real/ or fake/."
    )


def infer_group_id(file_path):
    path = Path(file_path)
    stem = path.stem.lower()
    lead_token = stem.split("_")[0].split("-")[0]
    parent = path.parent.name.lower()
    return f"{parent}:{lead_token}"


def scan_dataset(data_dir):
    records = []
    for root, _, file_names in os.walk(data_dir):
        for filename in file_names:
            extension = Path(filename).suffix.lower()
            if extension not in VALID_EXTENSIONS:
                continue

            full_path = os.path.join(root, filename)
            try:
                label = infer_label_from_path(full_path)
            except ValueError:
                label = None

            records.append(
                {
                    "path": full_path,
                    "label": label,
                    "group_id": infer_group_id(full_path),
                    "extension": extension,
                }
            )
    return sorted(records, key=lambda item: item["path"])


def save_preview(image, output_path):
    image.save(output_path)


def audit_face_detection(records, sample_size, output_dir):
    extractor = FaceExtractor()
    output_dir.mkdir(parents=True, exist_ok=True)

    image_records = [record for record in records if record["extension"] in {".jpg", ".jpeg", ".png"}]
    sampled = random.sample(image_records, min(sample_size, len(image_records)))

    success = 0
    previews = []
    for index, record in enumerate(sampled):
        image = Image.open(record["path"]).convert("RGB")
        face = extractor.extract_face_from_image(image)
        face_found = face is not None
        success += int(face_found)

        preview_path = output_dir / f"sample_{index + 1}_{'face' if face_found else 'fallback'}.png"
        save_preview(face if face_found else image.resize((224, 224)), preview_path)
        previews.append(
            {
                "source": record["path"],
                "label": record["label"],
                "face_detected": face_found,
                "preview": str(preview_path),
            }
        )

    return {
        "sampled_images": len(sampled),
        "face_detection_success_rate": (success / len(sampled)) if sampled else 0.0,
        "previews": previews,
    }


def build_summary(records):
    total = len(records)
    labeled = [record for record in records if record["label"] is not None]
    unlabeled = [record["path"] for record in records if record["label"] is None]
    real_count = sum(1 for record in labeled if record["label"] == 0.0)
    fake_count = sum(1 for record in labeled if record["label"] == 1.0)
    group_count = len({record["group_id"] for record in labeled})

    return {
        "total_files": total,
        "labeled_files": len(labeled),
        "unlabeled_files": len(unlabeled),
        "real_count": real_count,
        "fake_count": fake_count,
        "label_mapping": {"REAL": 0, "FAKE": 1},
        "real_to_fake_ratio": round(real_count / max(fake_count, 1), 4),
        "unique_group_ids": group_count,
        "unlabeled_examples": unlabeled[:20],
    }


def main():
    parser = argparse.ArgumentParser(description="Audit deepfake dataset structure and face extraction quality.")
    parser.add_argument("--data_dir", type=str, default="./dataset", help="Dataset root with real/ and fake/ folders.")
    parser.add_argument("--sample_size", type=int, default=24, help="Number of images to sample for face detection audit.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/metrics/dataset_audit",
        help="Directory for audit report and preview crops.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    records = scan_dataset(args.data_dir)
    summary = build_summary(records)
    face_audit = audit_face_detection(records, args.sample_size, output_dir / "previews")

    report = {
        "summary": summary,
        "face_audit": face_audit,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "audit_report.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(json.dumps(report["summary"], indent=2))
    print(f"Face detection success rate: {face_audit['face_detection_success_rate']:.2%}")
    print(f"Audit report saved to {report_path}")


if __name__ == "__main__":
    main()
