from pathlib import Path
from collections import defaultdict, Counter
import csv
import random


ROOT = Path(__file__).resolve().parents[1]

MASTER = (
    ROOT
    / "data_config"
    / "master.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data_config"
)

SEED = 42

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10


def read_master():

    with open(
        MASTER,
        newline="",
        encoding="utf-8"
    ) as file:

        return list(
            csv.DictReader(file)
        )


def write_csv(
    path,
    rows,
    fields
):

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(rows)


def main():

    rows = read_master()

    if not rows:

        raise RuntimeError(
            "master.csv contains no samples."
        )

    # ---------------------------------------------
    # Group all images belonging to the same plate.
    #
    # This prevents the same registration number
    # from appearing in multiple splits.
    # ---------------------------------------------

    groups = defaultdict(list)

    for row in rows:

        groups[
            row["label"]
        ].append(row)

    labels = list(
        groups.keys()
    )

    random.seed(SEED)

    random.shuffle(
        labels
    )

    total_labels = len(labels)

    train_count = int(
        total_labels
        * TRAIN_RATIO
    )

    val_count = int(
        total_labels
        * VAL_RATIO
    )

    train_labels = set(
        labels[
            :train_count
        ]
    )

    val_labels = set(
        labels[
            train_count:
            train_count + val_count
        ]
    )

    test_labels = set(
        labels[
            train_count + val_count:
        ]
    )

    train_rows = []
    val_rows = []
    test_rows = []

    for label, samples in groups.items():

        if label in train_labels:

            split = "train"
            target = train_rows

        elif label in val_labels:

            split = "val"
            target = val_rows

        else:

            split = "test"
            target = test_rows

        for row in samples:

            row = dict(row)

            row["split"] = split

            target.append(row)

    # ---------------------------------------------
    # Deterministic row order
    # ---------------------------------------------

    train_rows.sort(
        key=lambda row: (
            row["source"],
            row["original_name"]
        )
    )

    val_rows.sort(
        key=lambda row: (
            row["source"],
            row["original_name"]
        )
    )

    test_rows.sort(
        key=lambda row: (
            row["source"],
            row["original_name"]
        )
    )

    fields = list(
        rows[0].keys()
    )

    if "split" not in fields:

        fields.append(
            "split"
        )

    write_csv(
        OUTPUT_DIR / "train.csv",
        train_rows,
        fields
    )

    write_csv(
        OUTPUT_DIR / "val.csv",
        val_rows,
        fields
    )

    write_csv(
        OUTPUT_DIR / "test.csv",
        test_rows,
        fields
    )

    # ---------------------------------------------
    # Leakage verification
    # ---------------------------------------------

    train_plate_set = {
        row["label"]
        for row in train_rows
    }

    val_plate_set = {
        row["label"]
        for row in val_rows
    }

    test_plate_set = {
        row["label"]
        for row in test_rows
    }

    train_val_overlap = (
        train_plate_set
        & val_plate_set
    )

    train_test_overlap = (
        train_plate_set
        & test_plate_set
    )

    val_test_overlap = (
        val_plate_set
        & test_plate_set
    )

    # ---------------------------------------------
    # Image path overlap verification
    # ---------------------------------------------

    train_images = {
        row["image"]
        for row in train_rows
    }

    val_images = {
        row["image"]
        for row in val_rows
    }

    test_images = {
        row["image"]
        for row in test_rows
    }

    image_overlap = (
        len(
            train_images
            & val_images
        )
        +
        len(
            train_images
            & test_images
        )
        +
        len(
            val_images
            & test_images
        )
    )

    # ---------------------------------------------
    # Source distribution
    # ---------------------------------------------

    train_sources = Counter(
        row["source"]
        for row in train_rows
    )

    val_sources = Counter(
        row["source"]
        for row in val_rows
    )

    test_sources = Counter(
        row["source"]
        for row in test_rows
    )

    print(
        "\n"
        + "=" * 65
    )

    print(
        "ANPR DATASET SPLIT REPORT"
    )

    print(
        "=" * 65
    )

    print(
        f"Random seed             : "
        f"{SEED}"
    )

    print(
        f"Total samples           : "
        f"{len(rows)}"
    )

    print(
        f"Unique plate identities : "
        f"{total_labels}"
    )

    print()

    print(
        f"Train samples           : "
        f"{len(train_rows)}"
    )

    print(
        f"Train unique plates     : "
        f"{len(train_plate_set)}"
    )

    print()

    print(
        f"Validation samples      : "
        f"{len(val_rows)}"
    )

    print(
        f"Validation unique plates: "
        f"{len(val_plate_set)}"
    )

    print()

    print(
        f"Test samples            : "
        f"{len(test_rows)}"
    )

    print(
        f"Test unique plates      : "
        f"{len(test_plate_set)}"
    )

    print(
        "\nLEAKAGE CHECK"
    )

    print(
        "-" * 65
    )

    print(
        f"Train ↔ Val plate overlap : "
        f"{len(train_val_overlap)}"
    )

    print(
        f"Train ↔ Test overlap      : "
        f"{len(train_test_overlap)}"
    )

    print(
        f"Val ↔ Test overlap        : "
        f"{len(val_test_overlap)}"
    )

    print(
        f"Image path overlap        : "
        f"{image_overlap}"
    )

    print(
        "\nSOURCE COVERAGE"
    )

    print(
        "-" * 65
    )

    print(
        f"Train sources           : "
        f"{len(train_sources)}"
    )

    print(
        f"Validation sources      : "
        f"{len(val_sources)}"
    )

    print(
        f"Test sources            : "
        f"{len(test_sources)}"
    )

    print(
        "=" * 65
    )

    # ---------------------------------------------
    # Hard failure if leakage exists
    # ---------------------------------------------

    if (
        train_val_overlap
        or train_test_overlap
        or val_test_overlap
        or image_overlap
    ):

        raise RuntimeError(
            "DATA LEAKAGE DETECTED."
        )

    print(
        "\nSplit verification PASSED."
    )

    print(
        "\nCreated:"
    )

    print(
        OUTPUT_DIR / "train.csv"
    )

    print(
        OUTPUT_DIR / "val.csv"
    )

    print(
        OUTPUT_DIR / "test.csv"
    )


if __name__ == "__main__":
    main()