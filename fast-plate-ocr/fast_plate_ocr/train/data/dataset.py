"""
Thread-safe PyDataset implementation for OCR license plate recognition.
"""

import math
import os
import warnings
from pathlib import Path
import albumentations as A
import numpy as np
from keras.src.trainers.data_adapters.py_dataset_adapter import PyDataset
from fast_plate_ocr.core.process import read_and_resize_plate_image
from fast_plate_ocr.train.data.annotations import read_annotations_csv
from fast_plate_ocr.train.model.config import PlateConfig
from fast_plate_ocr.train.utilities import utils


class PlateRecognitionPyDataset(PyDataset):
    """
    Thread-safe PyDataset for OCR license plate recognition using index mapping.
    """

    def __init__(
        self,
        annotations_file: str | os.PathLike,
        plate_config: PlateConfig,
        batch_size: int,
        transform: A.Compose | None = None,
        shuffle: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._printed = False
        annotations = read_annotations_csv(annotations_file)
        root = Path(__file__).resolve().parents[4]

        annotations["image_path"] = annotations["image_path"].apply(
            lambda x: str((root / x).resolve())
        )

        assert (annotations["plate_text"].str.len() <= plate_config.max_plate_slots).all(), (
            "Plate text length exceeds max_plate_slots."
        )

        self.annotations = annotations
        self.plate_config = plate_config
        self.transform = transform
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(self.annotations))

        has_plate_region_col = "plate_region" in self.annotations.columns
        regions_defined = self.plate_config.has_region_recognition
        self.region_recognition = has_plate_region_col and regions_defined

        if has_plate_region_col and not regions_defined:
            warnings.warn(
                "plate_region column found in annotations, but plate_config.plate_regions "
                "is empty. Region labels will be ignored.",
                stacklevel=2,
            )

        if self.region_recognition:
            if not self.plate_config.plate_regions:
                raise ValueError("plate_regions must be defined when region recognition is enabled.")
            if self.annotations["plate_region"].isna().any():
                raise ValueError("NaN values found in 'plate_region' column.")
            missing = set(self.annotations["plate_region"].unique()) - set(self.plate_config.plate_regions)
            if missing:
                raise ValueError(f"Region labels in CSV not in plate_regions config: {sorted(missing)}")

            self.region_to_idx = {c: i for i, c in enumerate(self.plate_config.plate_regions)}
            self.num_regions = len(self.plate_config.plate_regions)
            self._region_eye = np.eye(self.num_regions, dtype=np.float32)

        self._shuffle_indices()

    def _shuffle_indices(self) -> None:
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self) -> int:
        return math.ceil(len(self.annotations) / self.batch_size)

    def __getitem__(self, idx: int):
        low = idx * self.batch_size
        high = min(low + self.batch_size, len(self.annotations))
        batch_indices = self.indices[low:high]
        batch_df = self.annotations.iloc[batch_indices]

        batch_x, batch_y_plate = [], []
        region_idx = (
            batch_df["plate_region"].map(self.region_to_idx).to_numpy(dtype=np.int32, copy=False)
            if self.region_recognition
            else None
        )

        for row in batch_df.itertuples(index=False):
            x = read_and_resize_plate_image(
                image_path=str(row.image_path),
                img_height=self.plate_config.img_height,
                img_width=self.plate_config.img_width,
                image_color_mode=self.plate_config.image_color_mode,
                keep_aspect_ratio=self.plate_config.keep_aspect_ratio,
                interpolation_method=self.plate_config.interpolation,
                padding_color=self.plate_config.padding_color,
            )
            y_plate = utils.target_transform(
                plate_text=str(row.plate_text),
                max_plate_slots=self.plate_config.max_plate_slots,
                alphabet=self.plate_config.alphabet,
                pad_char=self.plate_config.pad_char,
            )

            if not self._printed:
                print("=" * 80)
                print("Ground Truth :", row.plate_text)
                print("Encoded Index:", np.argmax(y_plate, axis=-1))
                print("=" * 80)
                self._printed = True
            
            if self.transform:
                x = self.transform(image=x)["image"]

            batch_x.append(x)
            batch_y_plate.append(y_plate)

        batch_x_np = np.array(batch_x, dtype=np.float32)
        batch_y_plate_np = np.array(batch_y_plate, dtype=np.float32)

        if self.region_recognition:
            assert region_idx is not None
            batch_y_region_np = self._region_eye[region_idx]
            y_dict = {"plate": batch_y_plate_np, "region": batch_y_region_np}
        else:
            y_dict = {"plate": batch_y_plate_np}

        return batch_x_np, y_dict

    def on_epoch_begin(self) -> None:
        self._shuffle_indices()