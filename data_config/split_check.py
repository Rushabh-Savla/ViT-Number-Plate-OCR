from pathlib import Path
from collections import Counter
import csv
import string


ROOT = Path(__file__).resolve().parents[1]

CONFIG = ROOT / "data_config"

FILES = {
    "Train": CONFIG / "train.csv",
    "Validation": CONFIG / "val.csv",
    "Test": CONFIG / "test.csv"
}

EXPECTED = set(
    string.ascii_uppercase
    + string.digits
)

MAX_LABEL_LENGTH = 12


def load(path):

    with open(
        path,
        newline="",
        encoding="utf-8"
    ) as file:

        return list(
            csv.DictReader(file)
        )


def ctc_required(label):

    required = len(label)

    for index in range(
        1,
        len(label)
    ):

        if (
            label[index]
            == label[index - 1]
        ):

            required += 1

    return required


def main():

    all_chars = set()

    split_chars = {}

    total_long_labels = 0

    print(
        "=" * 70
    )

    print(
        "ANPR SPLIT / CTC COMPATIBILITY CHECK"
    )

    print(
        "=" * 70
    )

    for name, path in FILES.items():

        rows = load(path)

        characters = Counter()

        lengths = Counter()

        ctc_lengths = Counter()

        max_label = ""

        max_ctc_label = ""

        max_ctc = 0

        long_labels = []

        for row in rows:

            label = row[
                "label"
            ].strip().upper()

            if len(label) > MAX_LABEL_LENGTH:

                long_labels.append(
                    (
                        row["image"],
                        label,
                        len(label)
                    )
                )

            characters.update(
                label
            )

            lengths[
                len(label)
            ] += 1

            required = ctc_required(
                label
            )

            ctc_lengths[
                required
            ] += 1

            if (
                len(label)
                > len(max_label)
            ):

                max_label = label

            if required > max_ctc:

                max_ctc = required

                max_ctc_label = label

        chars = set(
            characters.keys()
        )

        split_chars[
            name
        ] = chars

        all_chars.update(
            chars
        )

        unsupported = (
            chars
            - EXPECTED
        )

        print(
            f"\n{name.upper()}"
        )

        print(
            "-" * 70
        )

        print(
            f"Samples              : "
            f"{len(rows)}"
        )

        print(
            f"Characters present   : "
            f"{''.join(sorted(chars))}"
        )

        print(
            f"Character count      : "
            f"{len(chars)}"
        )

        print(
            f"Unsupported chars    : "
            f"{sorted(unsupported)}"
        )

        print(
            f"Min label length     : "
            f"{min(lengths)}"
        )

        print(
            f"Max label length     : "
            f"{max(lengths)}"
        )

        print(
            f"Longest label        : "
            f"{max_label}"
        )

        print(
            f"Labels > {MAX_LABEL_LENGTH:<2} chars : "
            f"{len(long_labels)}"
        )

        print(
            f"Max CTC requirement  : "
            f"{max_ctc}"
        )

        print(
            f"CTC max label        : "
            f"{max_ctc_label}"
        )

        if long_labels:

            print(
                "\nLabels exceeding maximum length:"
            )

            print(
                "-" * 70
            )

            for image, label, length in long_labels[:20]:

                print(
                    f"{length:2d} | {label} | {image}"
                )

            if len(long_labels) > 20:

                print(
                    f"... and {len(long_labels)-20} more"
                )

        total_long_labels += len(long_labels)

    print(
        "\n"
        + "=" * 70
    )

    print(
        "GLOBAL VOCABULARY"
    )

    print(
        "=" * 70
    )

    print(
        "Characters:"
    )

    print(
        "".join(
            sorted(all_chars)
        )
    )

    print(
        f"\nUnique characters: "
        f"{len(all_chars)}"
    )

    unsupported = (
        all_chars
        - EXPECTED
    )

    print(
        f"Unsupported characters: "
        f"{sorted(unsupported)}"
    )

    # ---------------------------------------------
    # Check whether Val/Test contain characters
    # never observed during training.
    # ---------------------------------------------

    unseen_val = (
        split_chars["Validation"]
        - split_chars["Train"]
    )

    unseen_test = (
        split_chars["Test"]
        - split_chars["Train"]
    )

    print(
        "\nUNSEEN CHARACTER CHECK"
    )

    print(
        "-" * 70
    )

    print(
        f"Val chars absent from Train : "
        f"{sorted(unseen_val)}"
    )

    print(
        f"Test chars absent from Train: "
        f"{sorted(unseen_test)}"
    )

    if unsupported:

        raise RuntimeError(
            "Unsupported characters detected."
        )

    if unseen_val or unseen_test:

        raise RuntimeError(
            "Validation/Test contain characters "
            "not represented in training."
        )

    if total_long_labels:

        raise RuntimeError(
            f"{total_long_labels} labels exceed "
            f"{MAX_LABEL_LENGTH} characters."
        )

    print(
        "\nVocabulary verification PASSED."
    )


if __name__ == "__main__":
    main()