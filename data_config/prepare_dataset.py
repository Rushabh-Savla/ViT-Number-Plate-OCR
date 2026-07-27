from pathlib import Path
from collections import Counter
import csv
import hashlib
import re

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"

OUTPUT = (
    ROOT
    / "data_config"
    / "master.csv"
)

REPORT = (
    ROOT
    / "data_config"
    / "dataset_report.txt"
)

EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


def normalize(text):

    text = text.strip().upper()

    text = re.sub(
        r"[^A-Z0-9]",
        "",
        text
    )

    return text


def image_hash(path):

    hasher = hashlib.md5()

    with open(path, "rb") as file:

        while True:

            chunk = file.read(
                1024 * 1024
            )

            if not chunk:
                break

            hasher.update(chunk)

    return hasher.hexdigest()


def unique_name(
    source,
    image_path
):

    key = (
        f"{source}/"
        f"{image_path.name}"
    )

    digest = hashlib.sha1(
        key.encode("utf-8")
    ).hexdigest()[:10]

    safe_source = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        source
    )

    return (
        f"{safe_source}"
        f"__{image_path.stem}"
        f"__{digest}"
        f"{image_path.suffix.lower()}"
    )


def main():

    rows = []

    stats = Counter()

    plate_counts = Counter()

    image_hashes = Counter()

    sources = sorted(
        path
        for path in DATA.iterdir()
        if path.is_dir()
    )

    stats["source_folders"] = len(
        sources
    )

    for source_path in sources:

        source = source_path.name

        image_dir = (
            source_path
            / "image"
        )

        first_dir = (
            source_path
            / "1st_line_label"
        )

        second_dir = (
            source_path
            / "2nd_line_label"
        )

        if not image_dir.exists():

            stats[
                "sources_without_image_dir"
            ] += 1

            continue

        images = sorted(
            path
            for path in image_dir.iterdir()
            if (
                path.is_file()
                and path.suffix.lower()
                in EXTENSIONS
            )
        )

        for image_path in images:

            stats[
                "total_images"
            ] += 1

            stem = image_path.stem

            first_path = (
                first_dir
                / f"{stem}.txt"
            )

            second_path = (
                second_dir
                / f"{stem}.txt"
            )

            if not first_path.exists():

                stats[
                    "missing_first_label"
                ] += 1

                continue

            if not second_path.exists():

                stats[
                    "missing_second_label"
                ] += 1

                continue

            first = normalize(
                first_path.read_text(
                    encoding="utf-8",
                    errors="ignore"
                )
            )

            second = normalize(
                second_path.read_text(
                    encoding="utf-8",
                    errors="ignore"
                )
            )

            if not first:

                stats[
                    "empty_first_label"
                ] += 1

            if not second:

                stats[
                    "empty_second_label"
                ] += 1

            label = (
                first
                + second
            )

            if not label:

                stats[
                    "empty_complete_label"
                ] += 1

                continue

            try:

                with Image.open(
                    image_path
                ) as image:

                    image.verify()

            except Exception:

                stats[
                    "corrupt_image"
                ] += 1

                continue

            digest = image_hash(
                image_path
            )

            new_name = unique_name(
                source,
                image_path
            )

            relative_path = (
                image_path
                .relative_to(ROOT)
                .as_posix()
            )

            rows.append(
                {
                    "id": len(rows) + 1,

                    "image": (
                        relative_path
                    ),

                    "unique_name": (
                        new_name
                    ),

                    "label": label,

                    "first_line": (
                        first
                    ),

                    "second_line": (
                        second
                    ),

                    "source": (
                        source
                    ),

                    "original_name": (
                        image_path.name
                    ),

                    "image_hash": (
                        digest
                    ),

                    "label_length": (
                        len(label)
                    )
                }
            )

            plate_counts[
                label
            ] += 1

            image_hashes[
                digest
            ] += 1

            stats[
                "valid_samples"
            ] += 1

    repeated_plates = sum(
        1
        for count
        in plate_counts.values()
        if count > 1
    )

    repeated_plate_images = sum(
        count
        for count
        in plate_counts.values()
        if count > 1
    )

    duplicate_hash_groups = sum(
        1
        for count
        in image_hashes.values()
        if count > 1
    )

    duplicate_hash_images = sum(
        count
        for count
        in image_hashes.values()
        if count > 1
    )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = [
        "id",
        "image",
        "unique_name",
        "label",
        "first_line",
        "second_line",
        "source",
        "original_name",
        "image_hash",
        "label_length"
    ]

    with open(
        OUTPUT,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(
            rows
        )

    report_lines = [

        "ANPR DATASET PREPARATION REPORT",

        "=" * 60,

        (
            f"Source folders           : "
            f"{stats['source_folders']}"
        ),

        (
            f"Total images             : "
            f"{stats['total_images']}"
        ),

        (
            f"Valid samples            : "
            f"{stats['valid_samples']}"
        ),

        (
            f"Unique plate labels      : "
            f"{len(plate_counts)}"
        ),

        (
            f"Missing first labels     : "
            f"{stats['missing_first_label']}"
        ),

        (
            f"Missing second labels    : "
            f"{stats['missing_second_label']}"
        ),

        (
            f"Empty first labels       : "
            f"{stats['empty_first_label']}"
        ),

        (
            f"Empty second labels      : "
            f"{stats['empty_second_label']}"
        ),

        (
            f"Empty complete labels    : "
            f"{stats['empty_complete_label']}"
        ),

        (
            f"Corrupt images           : "
            f"{stats['corrupt_image']}"
        ),

        (
            f"Repeated plate identities: "
            f"{repeated_plates}"
        ),

        (
            f"Images in repeated plates: "
            f"{repeated_plate_images}"
        ),

        (
            f"Exact duplicate groups   : "
            f"{duplicate_hash_groups}"
        ),

        (
            f"Images in duplicate groups: "
            f"{duplicate_hash_images}"
        )
    ]

    REPORT.write_text(
        "\n".join(
            report_lines
        ),
        encoding="utf-8"
    )

    print(
        "\n"
        + "\n".join(
            report_lines
        )
    )

    print(
        f"\nMaster CSV:"
        f"\n{OUTPUT}"
    )

    print(
        f"\nReport:"
        f"\n{REPORT}"
    )


if __name__ == "__main__":
    main()