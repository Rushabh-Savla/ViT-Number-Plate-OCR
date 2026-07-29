import json
import pathlib
import shutil
import subprocess
import sys
from datetime import datetime
from typing import Literal, cast


SRC_ROOT = pathlib.Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


import albumentations as A
import click
import keras
import tensorflow as tf
from keras.src.callbacks import (
    CSVLogger, EarlyStopping, ModelCheckpoint, SwapEMAWeights, TensorBoard, TerminateOnNaN
)
from keras.src.optimizers import AdamW

from fast_plate_ocr.cli.utils import print_params, print_train_details
from fast_plate_ocr.cli.validate_dataset import (
    DEFAULT_MIN_HEIGHT, DEFAULT_MIN_WIDTH, console, rich_report, run_dataset_validation
)
from fast_plate_ocr.train.data.annotations import read_annotations_csv
from fast_plate_ocr.train.data.augmentation import default_train_augmentation
from fast_plate_ocr.train.data.dataset import PlateRecognitionPyDataset
from fast_plate_ocr.train.model.config import load_plate_config_from_yaml
from fast_plate_ocr.train.model.loss import cce_loss, focal_cce_loss
from fast_plate_ocr.train.model.metric import (
    cat_acc_metric, plate_acc_metric, plate_len_acc_metric, top_3_k_metric
)
from fast_plate_ocr.train.model.model_builders import build_model
from fast_plate_ocr.train.model.model_schema import load_model_config_from_yaml


## EXCEPTIONS & TYPES

class ViTNPRConfigurationError(Exception):
    pass

EVAL_METRICS: dict[str, Literal["max", "min", "auto"]] = {
    "val_plate_acc": "max",
    "val_plate_char_acc": "max",
    "val_plate_top3_acc": "max",
    "val_plate_len_acc": "max",
    "val_loss": "min",
    "val_plate_loss": "min",
    "val_region_acc": "max",
    "val_region_top3_acc": "max",
    "val_region_macro_f1": "max",
    "val_region_loss": "min",
}

ValidationMode = Literal["off", "warn", "error"]


## UTILITIES & VALIDATION

def get_git_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("ascii").strip()
    except Exception:
        return "N/A"


def print_startup_device_report() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    print("\n" + "=" * 57)
    print("STARTUP DEVICE REPORT".center(57))
    print("=" * 57)
    print(f"TensorFlow: {tf.__version__} | Keras: {keras.__version__}")
    print(f"Mixed Precision: {keras.mixed_precision.global_policy().name}")
    print(f"GPUs Available: {len(gpus)}")
    
    for i, gpu in enumerate(gpus):
        try:
            name = tf.config.experimental.get_device_details(gpu).get("device_name", "Unknown")
        except Exception:
            name = "Details Unavailable"
        print(f"  GPU {i}: {name}")
    print("=" * 57 + "\n")


def validate_configurations(plate_config, batch_size: int, epochs: int) -> None:
    # Hard validations
    if plate_config.vocabulary_size <= 0:
        raise ViTNPRConfigurationError(f"Invalid vocab: {plate_config.vocabulary_size}")
    if plate_config.max_plate_slots <= 0:
        raise ViTNPRConfigurationError(f"Invalid slots: {plate_config.max_plate_slots}")
    if plate_config.img_width <= 0 or plate_config.img_height <= 0:
        raise ViTNPRConfigurationError("Invalid dimensions")
    if not (0 <= plate_config.pad_idx < plate_config.vocabulary_size):
        raise ViTNPRConfigurationError("Invalid pad_idx")
    if batch_size <= 0:
        raise ViTNPRConfigurationError(f"Batch must be positive, got {batch_size}")
    if epochs <= 0:
        raise ViTNPRConfigurationError(f"Epochs must be positive, got {epochs}")

    # Soft warnings for ViT_NPR V2 standards
    if plate_config.vocabulary_size != 37:
        console.print("[yellow]Warning:[/] Expected vocabulary_size=37 for ViT_NPR V2.")
    if plate_config.max_plate_slots != 12:
        console.print("[yellow]Warning:[/] Expected max_plate_slots=12 for ViT_NPR V2.")
    if plate_config.img_width != 128 or plate_config.img_height != 64:
        console.print(f"[yellow]Warning:[/] Expected 128x64 resolution, got {plate_config.img_width}x{plate_config.img_height}.")


def print_startup_summary(t_batches, v_batches, cfg, bs, ep, lr, wd, ema, region) -> None:
    print("\n" + "=" * 57)
    print("TRAINING SUMMARY".center(57))
    print("=" * 57)
    print(f"Batches: {t_batches:,} (Train) / {v_batches:,} (Val) | Batch Size: {bs}")
    print(f"Dims: {cfg.img_width}x{cfg.img_height} | Vocab: {cfg.vocabulary_size} | Slots: {cfg.max_plate_slots}")
    print(f"Epochs: {ep} | LR: {lr} | WD: {wd} | EMA: {ema} | Region Head: {region}")
    print("=" * 57 + "\n")


def validate_model_architecture(model: keras.Model, plate_config) -> None:
    print("\n" + "=" * 57)
    print("MODEL SANITY CHECK".center(57))
    print("=" * 57)
    print(f"Total Params: {model.count_params():,}")
    
    trainable = sum(int(tf.size(w)) for w in model.trainable_weights)
    print(f"Trainable: {trainable:,}")
    
    input_shape = model.input_shape[0] if isinstance(model.input_shape, list) else model.input_shape
    if input_shape[1:3] != (plate_config.img_height, plate_config.img_width):
        raise ViTNPRConfigurationError(
            f"Input Mismatch: Expected {(plate_config.img_height, plate_config.img_width)} got {input_shape[1:3]}"
        )

    output_shape = model.output_shape
    if isinstance(output_shape, dict):
        plate_shape = output_shape.get("plate")
    elif isinstance(output_shape, list):
        plate_shape = output_shape[0]
    else:
        plate_shape = output_shape

    if plate_shape and len(plate_shape) >= 2:
        if plate_shape[-2:] != (plate_config.max_plate_slots, plate_config.vocabulary_size):
            raise ViTNPRConfigurationError(
                f"Output Mismatch: Expected {(plate_config.max_plate_slots, plate_config.vocabulary_size)} got {plate_shape[-2:]}"
            )
            
    print("Passed: Architecture aligns with config.\n" + "=" * 57 + "\n")


def resolve_metric_name_for_logs(req_metric: str, has_region: bool) -> str:
    region_metrics = {"val_region_acc", "val_region_top3_acc", "val_region_macro_f1", "val_region_loss"}
    
    if not has_region and req_metric in region_metrics:
        raise ValueError("Invalid Metric: Early-stopping metric requires region head.")
        
    if not has_region:
        mapping = {
            "val_plate_acc": "val_acc",
            "val_plate_char_acc": "val_char_acc",
            "val_plate_top3_acc": "val_top3_acc",
            "val_plate_len_acc": "val_len_acc",
            "val_plate_loss": "val_loss"
        }
        return mapping.get(req_metric, req_metric)
        
    return req_metric


def validate_datasets_before_training(cfg, train_csv, val_csv, mode: ValidationMode) -> None:
    if mode == "off":
        return

    def validate_split(label, csv_path):
        df = read_annotations_csv(csv_path)
        df["image_path"] = df["image_path"].apply(lambda p: str((csv_path.parent.parent / p).resolve()))
        err, warn, _ = run_dataset_validation(df, cfg, DEFAULT_MIN_HEIGHT, DEFAULT_MIN_WIDTH)
        
        console.print(f"\n[bold]Dataset validation ({label})[/]")
        rich_report(err, warn)
        return bool(err)

    train_err = validate_split("train", train_csv)
    val_err = validate_split("val", val_csv)

    if (train_err or val_err) and mode == "error":
        raise ValueError("Dataset validation failed. Fix errors or set --validate-dataset=warn.")


## CLI COMMAND ENTRYPOINT

@click.command(context_settings={"max_content_width": 120})
@click.option("--model-config-file", required=True, type=click.Path(exists=True, path_type=pathlib.Path))
@click.option("--plate-config-file", required=True, type=click.Path(exists=True, path_type=pathlib.Path))
@click.option("--annotations", required=True, type=click.Path(exists=True, path_type=pathlib.Path))
@click.option("--val-annotations", required=True, type=click.Path(exists=True, path_type=pathlib.Path))
@click.option("--validate-dataset", default="off", type=click.Choice(["off", "warn", "error"]))
@click.option("--validation-freq", default=1, type=int)
@click.option("--augmentation-path", type=click.Path(exists=True, path_type=pathlib.Path))
@click.option("--lr", default=0.001, type=float)
@click.option("--final-lr-factor", default=1e-2, type=float)
@click.option("--warmup-fraction", default=0.05, type=float)
@click.option("--weight-decay", default=0.01, type=float)
@click.option("--clipnorm", default=1.0, type=float)
@click.option("--plate-loss", default="cce", type=click.Choice(["cce", "focal_cce"]))
@click.option("--plate-focal-alpha", default=0.25, type=float)
@click.option("--plate-focal-gamma", default=2.0, type=float)
@click.option("--region-loss", default="cce", type=click.Choice(["cce", "focal_cce"]))
@click.option("--region-focal-alpha", default=0.25, type=float)
@click.option("--region-focal-gamma", default=2.0, type=float)
@click.option("--label-smoothing", default=0.01, type=float)
@click.option("--plate-loss-weight", default=0.9, type=float)
@click.option("--region-loss-weight", default=0.1, type=float)
@click.option("--mixed-precision-policy", type=click.Choice(["mixed_float16", "mixed_bfloat16", "float32"]))
@click.option("--batch-size", default=8, type=int)
@click.option("--workers", default=1, type=int)
@click.option("--use-multiprocessing/--no-use-multiprocessing", default=False)
@click.option("--max-queue-size", default=10, type=int)
@click.option("--output-dir", default="./trained_models", type=click.Path(path_type=pathlib.Path))
@click.option("--epochs", default=1, type=int)
@click.option("--tensorboard", "-t", is_flag=True)
@click.option("--tensorboard-dir", "-l", default="tensorboard_logs", type=click.Path(path_type=pathlib.Path))
@click.option("--early-stopping-patience", default=100, type=int)
@click.option("--early-stopping-metric", default="val_plate_acc", type=click.Choice(list(EVAL_METRICS)))
@click.option("--weights-path", type=click.Path(exists=True, path_type=pathlib.Path))
@click.option("--use-ema/--no-use-ema", default=True)
@click.option("--wd-ignore", default="bias,layer_norm", type=str)
@click.option("--seed", type=int)
@click.option("--model-summary", is_flag=True)
@print_params(table_title="CLI Training Parameters", c1_title="Parameter", c2_title="Details")
def train(
    model_config_file, plate_config_file, annotations, val_annotations, validate_dataset,
    validation_freq, augmentation_path, lr, final_lr_factor, warmup_fraction, weight_decay,
    clipnorm, plate_loss, plate_focal_alpha, plate_focal_gamma, region_loss, region_focal_alpha,
    region_focal_gamma, label_smoothing, plate_loss_weight, region_loss_weight,
    mixed_precision_policy, batch_size, workers, use_multiprocessing, max_queue_size,
    output_dir, epochs, tensorboard, tensorboard_dir, early_stopping_patience,
    early_stopping_metric, weights_path, use_ema, wd_ignore, seed, model_summary
):
    ## ENVIRONMENT
    if seed is not None:
        keras.utils.set_random_seed(seed)
        
    if mixed_precision_policy:
        keras.mixed_precision.set_global_policy(mixed_precision_policy)
        
    print_startup_device_report()

    ## CONFIG VALIDATION
    p_cfg = load_plate_config_from_yaml(plate_config_file)
    m_cfg = load_model_config_from_yaml(model_config_file)
    
    validate_configurations(p_cfg, batch_size, epochs)
    validate_datasets_before_training(p_cfg, annotations, val_annotations, validate_dataset)
    
    ## DATASETS
    aug: A.Compose = cast(A.Compose, A.load(augmentation_path, data_format="yaml")) if augmentation_path else default_train_augmentation(img_color_mode=p_cfg.image_color_mode)
    print_train_details(aug, p_cfg.model_dump())

    train_ds = PlateRecognitionPyDataset(
        annotations, transform=aug, plate_config=p_cfg, batch_size=batch_size,
        shuffle=True, workers=workers, use_multiprocessing=use_multiprocessing, max_queue_size=max_queue_size
    )
    
    val_ds = PlateRecognitionPyDataset(
        val_annotations, plate_config=p_cfg, batch_size=batch_size,
        shuffle=False, workers=workers, use_multiprocessing=use_multiprocessing, max_queue_size=max_queue_size
    )
    
    if val_ds.region_recognition != train_ds.region_recognition:
        raise ValueError("Dataset Mismatch: Region label inconsistency between train and val.")
        
    has_region = train_ds.region_recognition

    print_startup_summary(
        len(train_ds), len(val_ds), p_cfg, batch_size, epochs, lr, weight_decay, use_ema, has_region
    )

    ## MODEL & COMPILATION
    model = build_model(m_cfg, p_cfg, enable_region_head=has_region)
    validate_model_architecture(model, p_cfg)
    
    if model_summary:
        model.summary()
        
    if weights_path:
        model.load_weights(weights_path, skip_mismatch=True)

    warmup_steps = int(warmup_fraction * epochs * len(train_ds))
    decay_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0 if warmup_steps > 0 else lr,
        decay_steps=(epochs * len(train_ds)) - warmup_steps,
        alpha=final_lr_factor,
        warmup_steps=warmup_steps,
        warmup_target=lr if warmup_steps > 0 else None,
    )
    
    opt = AdamW(learning_rate=decay_schedule, weight_decay=weight_decay, clipnorm=clipnorm, use_ema=use_ema)
    opt.exclude_from_weight_decay(var_names=[n.strip() for n in wd_ignore.split(",") if n.strip()])

    p_loss = cce_loss(p_cfg.vocabulary_size, label_smoothing) if plate_loss == "cce" else focal_cce_loss(p_cfg.vocabulary_size, plate_focal_alpha, plate_focal_gamma, label_smoothing)
    r_loss = keras.losses.CategoricalCrossentropy() if region_loss == "cce" else keras.losses.CategoricalFocalCrossentropy(alpha=region_focal_alpha, gamma=region_focal_gamma)

    metrics = [
        cat_acc_metric(p_cfg.max_plate_slots, p_cfg.vocabulary_size),
        plate_acc_metric(p_cfg.max_plate_slots, p_cfg.vocabulary_size),
        top_3_k_metric(p_cfg.vocabulary_size),
        plate_len_acc_metric(p_cfg.max_plate_slots, p_cfg.vocabulary_size, p_cfg.pad_idx)
    ]
    
    model.compile(
        loss={"plate": p_loss, "region": r_loss} if has_region else {"plate": p_loss},
        loss_weights={"plate": plate_loss_weight, "region": region_loss_weight} if has_region else None,
        optimizer=opt,
        metrics={
            "plate": metrics, 
            "region": [
                keras.metrics.CategoricalAccuracy(name="acc"), 
                keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_acc"), 
                keras.metrics.F1Score(average="macro", name="macro_f1")
            ]
        } if has_region else {"plate": metrics},
    )

    ## ARTIFACTS & METADATA
    output_dir /= datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    shutil.copy(model_config_file, output_dir / "model_config.yaml")
    shutil.copy(plate_config_file, output_dir / "plate_config.yaml")
    A.save(aug, output_dir / "train_augmentation.yaml", "yaml")
    
    meta = {k: v for k, v in click.get_current_context().params.items()}
    meta.update({
        "tf_version": tf.__version__,
        "keras_version": keras.__version__,
        "git_commit": get_git_commit_hash(),
        "timestamp": datetime.now().isoformat(),
        "dataset_info": {
            "train_batches": len(train_ds), 
            "val_batches": len(val_ds), 
            "batch_size": batch_size
        },
        "model": {
            "total_parameters": model.count_params(),
            "image_size": [p_cfg.img_width, p_cfg.img_height],
            "vocabulary_size": p_cfg.vocabulary_size,
            "max_plate_slots": p_cfg.max_plate_slots
        }
    })
    
    with open(output_dir / "hyper_params.json", "w") as f:
        json.dump(meta, f, indent=4, default=str)

    metric_monitor = resolve_metric_name_for_logs(early_stopping_metric, has_region)
    metric_mode = EVAL_METRICS[early_stopping_metric]
    
    cb = [
        EarlyStopping(monitor=metric_monitor, patience=early_stopping_patience, mode=metric_mode, verbose=1),
        ModelCheckpoint(output_dir / "last.keras"),
        ModelCheckpoint(output_dir / "best.keras", monitor=metric_monitor, mode=metric_mode, save_best_only=True, verbose=1),
        TerminateOnNaN(),
        CSVLogger(str(output_dir / "training_log.csv"))
    ]
    
    if use_ema:
        cb.insert(1, SwapEMAWeights(swap_on_epoch=True))
        
    if tensorboard:
        r_dir = tensorboard_dir / datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S")
        r_dir.mkdir(parents=True, exist_ok=True)
        cb.append(TensorBoard(log_dir=r_dir))

    ## EXECUTION
    model.fit(
        train_ds, 
        epochs=epochs, 
        validation_data=val_ds, 
        callbacks=cb, 
        validation_freq=validation_freq
    )

if __name__ == "__main__":
    train()