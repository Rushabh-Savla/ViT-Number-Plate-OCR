"""
Helpers to load annotations CSV files used for OCR training workflows.
"""

import os
import warnings

import pandas as pd


ALLOWED_COLUMNS = {
    "image_path",
    "plate_text",
    "plate_region",
}


def read_annotations_csv(
    annotations_file: str | os.PathLike,
) -> pd.DataFrame:

    annotations = pd.read_csv(annotations_file)

    # ------------------------------------------------------------------
    # Compatibility with ViT_NPR V1 dataset
    # ------------------------------------------------------------------

    if "image" in annotations.columns and "image_path" not in annotations.columns:
        annotations.rename(
            columns={
                "image": "image_path"
            },
            inplace=True,
        )

    if "label" in annotations.columns and "plate_text" not in annotations.columns:
        annotations.rename(
            columns={
                "label": "plate_text"
            },
            inplace=True,
        )

    # ------------------------------------------------------------------

    required = {
        "image_path",
        "plate_text",
    }

    missing = required - set(
        annotations.columns
    )

    if missing:

        raise ValueError(
            f"Missing required column(s): {sorted(missing)}"
        )

    annotations["plate_text"] = (
        annotations["plate_text"]
        .fillna("")
        .astype(str)
        .str.upper()
        .str.strip()
    )

    annotations["image_path"] = (
        annotations["image_path"]
        .astype(str)
        .str.strip()
    )

    unexpected_columns = sorted(
        set(annotations.columns)
        - ALLOWED_COLUMNS
    )

    if unexpected_columns:

        warnings.warn(
            f"Ignoring additional columns in "
            f"{annotations_file}: "
            f"{unexpected_columns}",
            stacklevel=2,
        )

    return annotations