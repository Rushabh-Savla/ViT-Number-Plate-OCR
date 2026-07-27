import random

import numpy as np

from PIL import (
    Image,
    ImageEnhance,
    ImageFilter
)


class OCRAugment:

    def __init__(
        self,
        probability=0.5
    ):

        self.probability = probability

    def brightness(
        self,
        image
    ):

        factor = random.uniform(
            0.70,
            1.30
        )

        return ImageEnhance.Brightness(
            image
        ).enhance(factor)

    def contrast(
        self,
        image
    ):

        factor = random.uniform(
            0.70,
            1.35
        )

        return ImageEnhance.Contrast(
            image
        ).enhance(factor)

    def sharpness(
        self,
        image
    ):

        factor = random.uniform(
            0.60,
            1.60
        )

        return ImageEnhance.Sharpness(
            image
        ).enhance(factor)

    def blur(
        self,
        image
    ):

        radius = random.uniform(
            0.1,
            1.0
        )

        return image.filter(

            ImageFilter.GaussianBlur(
                radius=radius
            )

        )

    def rotate(
        self,
        image
    ):

        angle = random.uniform(
            -4.0,
            4.0
        )

        return image.rotate(
            angle,
            resample=Image.Resampling.BICUBIC,
            expand=False,
            fillcolor=(0, 0, 0)
        )

    def scale(
        self,
        image
    ):

        width, height = image.size

        factor = random.uniform(
            0.75,
            1.0
        )

        new_width = max(
            2,
            int(width * factor)
        )

        new_height = max(
            2,
            int(height * factor)
        )

        image = image.resize(
            (
                new_width,
                new_height
            ),
            Image.Resampling.BILINEAR
        )

        image = image.resize(
            (
                width,
                height
            ),
            Image.Resampling.BICUBIC
        )

        return image

    def noise(
        self,
        image
    ):

        array = np.asarray(
            image
        ).astype(
            np.float32
        )

        sigma = random.uniform(
            2.0,
            8.0
        )

        noise = np.random.normal(
            0.0,
            sigma,
            array.shape
        )

        array = array + noise

        array = np.clip(
            array,
            0,
            255
        )

        array = array.astype(
            np.uint8
        )

        return Image.fromarray(
            array
        )

    def __call__(
        self,
        image
    ):

        # ------------------------------------------
        # Photometric augmentation
        # ------------------------------------------

        if random.random() < self.probability:

            image = self.brightness(
                image
            )

        if random.random() < self.probability:

            image = self.contrast(
                image
            )

        # ------------------------------------------
        # Sharpness variation
        # ------------------------------------------

        if random.random() < 0.30:

            image = self.sharpness(
                image
            )

        # ------------------------------------------
        # Mild blur
        # ------------------------------------------

        if random.random() < 0.20:

            image = self.blur(
                image
            )

        # ------------------------------------------
        # Small rotation
        # ------------------------------------------

        if random.random() < 0.25:

            image = self.rotate(
                image
            )

        # ------------------------------------------
        # Resolution degradation
        #
        # Simulates low-resolution / compressed
        # external OCR images.
        # ------------------------------------------

        if random.random() < 0.20:

            image = self.scale(
                image
            )

        # ------------------------------------------
        # Mild sensor/compression-like noise
        # ------------------------------------------

        if random.random() < 0.20:

            image = self.noise(
                image
            )

        return image