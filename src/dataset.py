from pathlib import Path
import csv

from PIL import Image
from torch.utils.data import Dataset


class ANPRDataset(Dataset):

    def __init__(
        self,
        csv_path,
        root,
        vocab,
        transform=None,
        augment=None,
        max_ctc_length=None
    ):

        self.root = Path(root)
        self.vocab = vocab
        self.transform = transform
        self.augment = augment
        self.samples = []

        csv_path = Path(csv_path)

        if not csv_path.exists():

            raise FileNotFoundError(
                f"CSV not found: {csv_path}"
            )

        with open(
            csv_path,
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            required_columns = {
                "image",
                "label"
            }

            if not required_columns.issubset(
                reader.fieldnames or []
            ):

                raise ValueError(
                    "CSV must contain 'image' "
                    "and 'label' columns."
                )

            for row in reader:

                image_path = (
                    row["image"].strip()
                )

                label = (
                    row["label"]
                    .strip()
                    .upper()
                )

                if not image_path:
                    continue

                if not label:
                    continue

                encoded = vocab.encode(
                    label
                )

                # Ensure encoding did not silently
                # remove unsupported characters.

                if len(encoded) != len(label):

                    raise ValueError(
                        "Unsupported character found "
                        f"in label: {label}"
                    )

                # CTC requires an additional timestep
                # between consecutive identical chars.
                #
                # Example:
                # AA requires A-blank-A internally.

                required = len(encoded)

                for index in range(
                    1,
                    len(encoded)
                ):

                    if (
                        encoded[index]
                        == encoded[index - 1]
                    ):

                        required += 1

                if (
                    max_ctc_length is not None
                    and required > max_ctc_length
                ):

                    continue

                self.samples.append(
                    {
                        "image": image_path,
                        "label": label,
                        "encoded": encoded,
                        "ctc_length": required
                    }
                )

        if not self.samples:

            raise RuntimeError(
                f"No valid samples found in {csv_path}"
            )

    def __len__(self):

        return len(
            self.samples
        )

    def __getitem__(
        self,
        index
    ):

        sample = self.samples[
            index
        ]

        image_path = (
            self.root
            / sample["image"]
        )

        if not image_path.exists():

            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = Image.open(
            image_path
        ).convert(
            "RGB"
        )

        # Training augmentation occurs
        # before resize/padding.

        if self.augment is not None:

            image = self.augment(
                image
            )

        if self.transform is not None:

            image = self.transform(
                image
            )

        label = list(
            sample["encoded"]
        )

        return (
            image,
            label
        )