from PIL import Image

import torch
from torchvision.transforms import functional as F


class ResizePad:

    def __init__(
        self,
        height=64,
        width=256,
        fill=0
    ):

        self.height = height
        self.width = width
        self.fill = fill

    def __call__(self, image):

        original_width, original_height = image.size

        if original_width <= 0 or original_height <= 0:
            raise ValueError(
                f"Invalid image size: {image.size}"
            )

        scale = min(
            self.width / original_width,
            self.height / original_height
        )

        new_width = max(
            1,
            min(
                self.width,
                int(round(original_width * scale))
            )
        )

        new_height = max(
            1,
            min(
                self.height,
                int(round(original_height * scale))
            )
        )

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.BICUBIC
        )

        canvas = Image.new(
            "RGB",
            (self.width, self.height),
            color=(
                self.fill,
                self.fill,
                self.fill
            )
        )

        top = (
            self.height - new_height
        ) // 2

        canvas.paste(
            image,
            (0, top)
        )

        tensor = F.to_tensor(canvas)

        return tensor