from pathlib import Path
import argparse
import sys

import torch
from PIL import Image


# ==================================================
# PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

SRC = ROOT / "prediction"

sys.path.insert(
    0,
    str(SRC)
)


from models.model import OCRModel
from resize import ResizePad
from vocab import Vocabulary


# ==================================================
# MODEL CONFIGURATION
# Must match V1 training exactly
# ==================================================

MODEL_PATH = (
    ROOT
    / "model_checkpoint"
    / "best_model_v1.pth"
)

IMAGE_HEIGHT = 64
IMAGE_WIDTH = 256

EMBED_DIM = 384
DEPTH = 6
NUM_HEADS = 8
MLP_DIM = 768

TRANSFORMER_DROPOUT = 0.1
ATTENTION_DROPOUT = 0.1
DROP_PATH = 0.075

SEQUENCE_HIDDEN = 256
SEQUENCE_LAYERS = 2
SEQUENCE_DROPOUT = 0.2

HEAD_HIDDEN = 256
HEAD_DROPOUT = 0.1


# ==================================================
# ARGUMENTS
# ==================================================

def get_args():

    parser = argparse.ArgumentParser(
        description=(
            "ViT OCR V1 - ANPR "
            "single-image prediction"
        )
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help=(
            "Path to cropped number-plate image"
        )
    )

    return parser.parse_args()


# ==================================================
# CTC DECODE WITH CONFIDENCE
# ==================================================

def decode_prediction(
    logits,
    vocab
):

    # logits:
    # [1, T, C]

    probabilities = torch.softmax(
        logits,
        dim=-1
    )

    max_probs, indices = (
        probabilities.max(
            dim=-1
        )
    )

    indices = indices.squeeze(0)

    max_probs = max_probs.squeeze(0)

    probabilities = (
        probabilities.squeeze(0)
    )

    characters = []

    character_scores = []

    previous = None

    for timestep in range(
        len(indices)
    ):

        index = int(
            indices[timestep].item()
        )

        probability = float(
            max_probs[timestep].item()
        )

        # ------------------------------------------
        # CTC blank
        # ------------------------------------------

        if index == 0:

            previous = None

            continue

        # ------------------------------------------
        # New character
        # ------------------------------------------

        if index != previous:

            character = (
                vocab.idx2char[index]
            )

            characters.append(
                character
            )

            character_scores.append(
                probability
            )

        else:

            # --------------------------------------
            # Same character repeated across
            # consecutive CTC timesteps.
            #
            # Retain strongest probability.
            # --------------------------------------

            if character_scores:

                character_scores[-1] = max(
                    character_scores[-1],
                    probability
                )

        previous = index

    prediction = "".join(
        characters
    )

    # ----------------------------------------------
    # Overall confidence
    #
    # Mean confidence of decoded characters.
    # ----------------------------------------------

    if character_scores:

        confidence = (
            sum(character_scores)
            / len(character_scores)
        )

    else:

        confidence = 0.0

    # ----------------------------------------------
    # CTC blank statistics
    # ----------------------------------------------

    blank_probabilities = (
        probabilities[:, 0]
    )

    mean_blank_probability = float(
        blank_probabilities.mean().item()
    )

    blank_rate = float(
        (
            indices == 0
        )
        .float()
        .mean()
        .item()
    )

    return (
        prediction,
        confidence,
        character_scores,
        mean_blank_probability,
        blank_rate,
        logits.shape[1]
    )


# ==================================================
# MAIN
# ==================================================

def main():

    args = get_args()

    # ==================================================
    # IMAGE CHECK
    # ==================================================

    image_path = Path(
        args.image
    )

    if not image_path.exists():

        raise FileNotFoundError(
            f"\nImage not found:\n"
            f"{image_path}"
        )

    # ==================================================
    # MODEL CHECK
    # ==================================================

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "\nModel checkpoint not found:\n"
            f"{MODEL_PATH}"
        )

    # ==================================================
    # DEVICE
    # ==================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "\n"
        + "=" * 60
    )

    print(
        "ViT OCR V1 - ANPR SINGLE IMAGE INFERENCE"
    )

    print(
        "=" * 60
    )

    print(
        f"Device      : {device}"
    )

    if device.type == "cuda":

        print(
            f"GPU         : "
            f"{torch.cuda.get_device_name(0)}"
        )

    # ==================================================
    # VOCABULARY
    # ==================================================

    vocab = Vocabulary()

    print(
        f"Vocabulary  : {vocab.size}"
    )

    print(
        "CTC Blank   : 0"
    )

    # ==================================================
    # MODEL
    # ==================================================

    model = OCRModel(

        num_classes=vocab.size,

        image_size=(
            IMAGE_HEIGHT,
            IMAGE_WIDTH
        ),

        in_channels=3,

        embed_dim=EMBED_DIM,

        depth=DEPTH,

        num_heads=NUM_HEADS,

        mlp_dim=MLP_DIM,

        transformer_dropout=(
            TRANSFORMER_DROPOUT
        ),

        attention_dropout=(
            ATTENTION_DROPOUT
        ),

        drop_path=DROP_PATH,

        sequence_hidden=(
            SEQUENCE_HIDDEN
        ),

        sequence_layers=(
            SEQUENCE_LAYERS
        ),

        sequence_dropout=(
            SEQUENCE_DROPOUT
        ),

        head_hidden=(
            HEAD_HIDDEN
        ),

        head_dropout=(
            HEAD_DROPOUT
        )

    ).to(
        device
    )

    # ==================================================
    # LOAD CHECKPOINT
    # ==================================================

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    if (
        isinstance(checkpoint, dict)
        and "model" in checkpoint
    ):

        state = checkpoint[
            "model"
        ]

        epoch = checkpoint.get(
            "epoch",
            None
        )

        val_loss = checkpoint.get(
            "val_loss",
            checkpoint.get(
                "best_val_loss",
                None
            )
        )

        version = checkpoint.get(
            "version",
            None
        )

    else:

        state = checkpoint

        epoch = None

        val_loss = None

        version = None

    model.load_state_dict(
        state
    )

    model.eval()

    if epoch is not None:

        print(
            f"Best Epoch  : "
            f"{epoch + 1}"
        )

    if val_loss is not None:

        print(
            f"Val Loss    : "
            f"{val_loss:.4f}"
        )

    if version is not None:

        print(
            f"Version     : "
            f"{version}"
        )

    print(
        f"Checkpoint  : "
        f"{MODEL_PATH.name}"
    )

    # ==================================================
    # LOAD IMAGE
    # ==================================================

    try:

        image = Image.open(
            image_path
        ).convert(
            "RGB"
        )

    except Exception as error:

        raise RuntimeError(
            f"Could not open image: "
            f"{image_path}"
        ) from error

    original_size = (
        image.size
    )

    # ==================================================
    # PREPROCESSING
    #
    # Must match training preprocessing.
    # ==================================================

    transform = ResizePad(
        height=IMAGE_HEIGHT,
        width=IMAGE_WIDTH
    )

    image_tensor = transform(
        image
    )

    # [C, H, W]
    # ->
    # [1, C, H, W]

    image_tensor = (
        image_tensor
        .unsqueeze(0)
        .to(device)
    )

    # ==================================================
    # PREDICTION
    # ==================================================

    with torch.inference_mode():

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(
                device.type
                == "cuda"
            )
        ):

            output = model(
                image_tensor
            )

        (
            prediction,
            confidence,
            character_scores,
            blank_probability,
            blank_rate,
            timesteps
        ) = decode_prediction(
            output,
            vocab
        )

    # ==================================================
    # CONFIDENCE LABEL
    #
    # This is only a convenience indicator.
    # The percentage itself is the model confidence.
    # ==================================================

    if confidence >= 0.95:

        confidence_level = "VERY HIGH"

    elif confidence >= 0.85:

        confidence_level = "HIGH"

    elif confidence >= 0.70:

        confidence_level = "MODERATE"

    else:

        confidence_level = "LOW"

    # ==================================================
    # RESULTS
    # ==================================================

    print(
        "\n"
        + "=" * 60
    )

    print(
        "             ViT OCR V1 ANPR PREDICTION"
    )

    print(
        "=" * 60
    )

    print(
        f"Image       : "
        f"{image_path}"
    )

    print(
        f"Original    : "
        f"{original_size[0]}"
        f"x"
        f"{original_size[1]}"
    )

    print(
        f"Input       : "
        f"{IMAGE_WIDTH}"
        f"x"
        f"{IMAGE_HEIGHT}"
    )

    print(
        f"Timesteps   : "
        f"{timesteps}"
    )

    print(
        "\n"
        f"Prediction  : "
        f"{prediction if prediction else '<EMPTY>'}"
    )

    print(
        f"Confidence  : "
        f"{confidence * 100:.2f}%"
    )

    print(
        f"Score Level : "
        f"{confidence_level}"
    )

    print(
        f"Blank Prob  : "
        f"{blank_probability * 100:.2f}%"
    )

    print(
        f"Blank Rate  : "
        f"{blank_rate * 100:.2f}%"
    )

    # ==================================================
    # CHARACTER CONFIDENCE
    # ==================================================

    if prediction:

        print(
            "\nCharacter Confidence:"
        )

        for (
            position,
            (
                character,
                score
            )
        ) in enumerate(
            zip(
                prediction,
                character_scores
            ),
            start=1
        ):

            print(
                f"  [{position:02d}] "
                f"{character} : "
                f"{score * 100:.2f}%"
            )

    else:

        print(
            "\nNo characters were "
            "decoded from the image."
        )

    print(
        "=" * 60
    )


if __name__ == "__main__":

    main()