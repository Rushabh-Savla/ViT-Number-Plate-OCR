import json
import logging
import pathlib
import platform
import sys
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from io import StringIO
from typing import Any, Literal, cast

from dvclive.keras import DVCLiveCallback

SRC_ROOT = pathlib.Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import albumentations as A
import click
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import tensorflow as tf
from keras.src.callbacks import (
    CSVLogger, EarlyStopping, ModelCheckpoint, TensorBoard, TerminateOnNaN
)
from keras.src.optimizers import AdamW

from fast_plate_ocr.cli.utils import print_params
from fast_plate_ocr.train.data.augmentation import default_train_augmentation
from fast_plate_ocr.train.data.dataset import PlateRecognitionPyDataset
from fast_plate_ocr.train.model.config import load_plate_config_from_yaml
from fast_plate_ocr.train.model.loss import (
    MaskedCCELoss,
    MaskedFocalCCELoss,
)
from fast_plate_ocr.train.model.metric import (
    cat_acc_metric, plate_acc_metric, plate_len_acc_metric, top_3_k_metric
)
from fast_plate_ocr.train.model.model_builders import build_model
from fast_plate_ocr.train.model.model_schema import load_model_config_from_yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = PROJECT_ROOT / "model_checkpoint" /  "dvclive_v2_4"

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


EVAL_METRICS: dict[str, Literal["max", "min", "auto"]] = {
    "val_plate_acc":      "max",
    "val_plate_char_acc": "max",
    "val_plate_top3_acc": "max",
    "val_plate_len_acc":  "max",
    "val_loss":           "min",
    "val_plate_loss":     "min",
    "val_region_acc":     "max",
    "val_region_loss":    "min",
}


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> None:
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


@dataclass
class ExperimentManager:
    base_dir: pathlib.Path
    _start_time: datetime = field(default_factory=datetime.now, init=False, repr=False)

    checkpoint_dir: pathlib.Path = field(init=False)
    config_dir:     pathlib.Path = field(init=False)
    log_dir:        pathlib.Path = field(init=False)
    plot_dir:       pathlib.Path = field(init=False)
    summary_dir:    pathlib.Path = field(init=False)

    def __post_init__(self) -> None:
        self.checkpoint_dir = self.base_dir / "checkpoints"
        self.config_dir     = self.base_dir / "configs"
        self.log_dir        = self.base_dir / "logs"
        self.plot_dir       = self.base_dir / "plots"
        self.summary_dir    = self.base_dir / "summary"

    @property
    def best_keras(self) -> pathlib.Path: return self.checkpoint_dir / "best.keras"
    @property
    def last_keras(self) -> pathlib.Path: return self.checkpoint_dir / "last.keras"
    @property
    def history_csv(self) -> pathlib.Path: return self.log_dir / "history.csv"
    @property
    def train_log(self) -> pathlib.Path: return self.log_dir / "train.log"

    def setup(self) -> None:
        for d in (
            self.checkpoint_dir,
            self.config_dir,
            self.log_dir,
            self.plot_dir,
            self.summary_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        self._start_time = datetime.now()

    @staticmethod
    def _plot_metric(
        ax: Axes,
        epochs: range,
        train_vals: list[float] | None,
        val_vals: list[float] | None,
        train_label: str,
        val_label: str,
        ylabel: str,
        title: str,
        best_epoch: int | None = None,
    ) -> None:
        if train_vals is not None:
            ax.plot(epochs, train_vals, label=train_label, linewidth=1.5, alpha=0.35, color="tab:blue")
            if len(train_vals) >= 5:
                ma = np.convolve(train_vals, np.ones(5)/5, mode="valid")
                ax.plot(range(5, len(train_vals) + 1), ma, label=f"{train_label} (MA5)", linewidth=2.0, color="tab:blue")

        if val_vals is not None:
            ax.plot(epochs, val_vals, label=val_label, linewidth=1.5, alpha=0.35, color="tab:orange", linestyle="--")
            if len(val_vals) >= 5:
                ma_v = np.convolve(val_vals, np.ones(5)/5, mode="valid")
                ax.plot(range(5, len(val_vals) + 1), ma_v, label=f"{val_label} (MA5)", linewidth=2.0, color="tab:orange", linestyle="--")

        if best_epoch is not None:
            ax.axvline(x=best_epoch, color="red", linestyle=":", linewidth=1.5, label=f"Best Ep ({best_epoch})", alpha=0.8)

        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.legend(fontsize=9, framealpha=0.9)
        ax.grid(True, which="major", alpha=0.3)

    def generate_plots(self, history: keras.callbacks.History, best_epoch: int | None = None) -> None:
        h = history.history
        keys = set(h.keys())
        epochs = range(1, len(next(iter(h.values()))) + 1)
        train_only = {k for k in keys if not k.startswith("val_")}

        for train_key in sorted(train_only):
            val_key = f"val_{train_key}"
            ylabel = train_key.replace("_", " ").title()
            try:
                fig, ax = plt.subplots(figsize=(10, 6))
                self._plot_metric(
                    ax, epochs,
                    h.get(train_key), h.get(val_key),
                    train_key, val_key,
                    ylabel, f"{ylabel} — Train vs Val", best_epoch,
                )
                fig.tight_layout()
                fig.savefig(self.plot_dir / f"{train_key}.png", dpi=300)
                plt.close(fig)
            except Exception as exc:
                logger.warning("Could not generate plot '%s': %s", train_key, exc)
                plt.close("all")

    def save_summary(
        self,
        history: keras.callbacks.History,
        model: keras.Model,
        batch_size: int,
        lr: float,
        p_cfg: Any,
        dataset_info: dict[str, Any],
        best_epoch=None,
    ) -> None:
        h = history.history
        end_time = datetime.now()
        duration = end_time - self._start_time

        summary = {
            "system": {
                "tensorflow_version": tf.__version__,
                "keras_version": keras.__version__,
                "python_version": platform.python_version(),
                "platform": platform.platform(),
            },
            "training": {
                "start_time": self._start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "duration_seconds": round(duration.total_seconds(), 2),
                "epochs_completed": len(next(iter(h.values()), [])),
                "batch_size": batch_size,
                "learning_rate": lr,
            },
            "dataset": dataset_info,
            "model": {
                "total_parameters": model.count_params(),
                "trainable_parameters": sum(int(tf.size(w)) for w in model.trainable_weights),
            },
            "results": {
                "best_val_loss": min(h["val_loss"]) if "val_loss" in h else None,
                "best_val_char_accuracy": max(h["val_plate_char_acc"]) if "val_plate_char_acc" in h else None,
                "best_checkpoint": str(self.best_keras),
                "final_checkpoint": str(self.last_keras),
            },
        }

        with open(self.summary_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=4, default=str)

        buf = StringIO()
        model.summary(print_fn=lambda x: buf.write(x + "\n"))
        (self.summary_dir / "model_summary.txt").write_text(buf.getvalue())


def resolve_metric_name_for_logs(req_metric: str, has_region: bool) -> str:
    if not has_region:
        mapping = {
            "val_plate_acc":      "val_plate_acc",
            "val_plate_char_acc": "val_plate_char_acc",
            "val_plate_top3_acc": "val_plate_top3_acc",
            "val_plate_len_acc":  "val_plate_len_acc",
            "val_plate_loss":     "val_loss",
        }
        return mapping.get(req_metric, req_metric)
    return req_metric


@click.command(context_settings={"max_content_width": 120})
@click.option("--model-config-file", required=True, type=click.Path(exists=True, path_type=pathlib.Path))
@click.option("--plate-config-file", required=True, type=click.Path(exists=True, path_type=pathlib.Path))
@click.option("--annotations", required=True, type=click.Path(exists=True, path_type=pathlib.Path))
@click.option("--val-annotations", required=True, type=click.Path(exists=True, path_type=pathlib.Path))
@click.option("--validate-dataset", default="off", type=click.Choice(["off", "warn", "error"]))
@click.option("--validation-freq", default=1, type=int)
@click.option("--augmentation-path", type=click.Path(exists=True, path_type=pathlib.Path))
@click.option("--lr", default=5e-4, type=float)
@click.option("--final-lr-factor", default=1e-2, type=float)
@click.option("--warmup-fraction", default=0.05, type=float)
@click.option("--weight-decay", default=0.01, type=float)
@click.option("--global_clipnorm", default=1, type=float)
@click.option("--plate-loss", default="cce", type=click.Choice(["cce", "focal_cce"]))
@click.option("--plate-focal-alpha", default=0.25, type=float)
@click.option("--plate-focal-gamma", default=2.0, type=float)
@click.option("--region-loss", default="cce", type=click.Choice(["cce", "focal_cce"]))
@click.option("--region-focal-alpha", default=0.25, type=float)
@click.option("--region-focal-gamma", default=2.0, type=float)
@click.option("--label-smoothing", default=0.005, type=float)
@click.option("--plate-loss-weight", default=0.9, type=float)
@click.option("--region-loss-weight", default=0.1, type=float)
@click.option("--mixed-precision-policy", type=click.Choice(["mixed_float16", "mixed_bfloat16", "float32"]))
@click.option("--batch-size", default=16, type=int)
@click.option("--workers", default=8, type=int)
@click.option("--use-multiprocessing/--no-use-multiprocessing", default=False)
@click.option("--max-queue-size", default=20, type=int)
@click.option("--output-dir", default=DEFAULT_OUTPUT, type=click.Path(path_type=pathlib.Path))
@click.option("--epochs", default=150, type=int)
@click.option("--tensorboard", "-t", is_flag=True)
@click.option("--tensorboard-dir", "-l", default="tensorboard_logs", type=click.Path(path_type=pathlib.Path))
@click.option("--early-stopping-patience", default=25, type=int)
@click.option("--early-stopping-metric", default="val_loss", type=click.Choice(list(EVAL_METRICS)))
@click.option("--weights-path", type=click.Path(exists=True, path_type=pathlib.Path))
@click.option("--use-ema/--no-use-ema", default=True)
@click.option("--wd-ignore", default="bias,layer_norm,gamma,beta,pos_emb", type=str)
@click.option("--seed", default=42, type=int)
@click.option("--model-summary", is_flag=True)
@print_params(table_title="CLI Training Parameters", c1_title="Parameter", c2_title="Details")
def train(
    model_config_file, plate_config_file, annotations, val_annotations, validate_dataset,
    validation_freq, augmentation_path, lr, final_lr_factor, warmup_fraction, weight_decay,
    global_clipnorm, plate_loss, plate_focal_alpha, plate_focal_gamma, region_loss, region_focal_alpha,
    region_focal_gamma, label_smoothing, plate_loss_weight, region_loss_weight,
    mixed_precision_policy, batch_size, workers, use_multiprocessing, max_queue_size,
    output_dir, epochs, tensorboard, tensorboard_dir, early_stopping_patience,
    early_stopping_metric, weights_path, use_ema, wd_ignore, seed, model_summary,
):
    exp = ExperimentManager(base_dir=pathlib.Path(output_dir))
    exp.setup()
    shutil.copy2(
    model_config_file,
    exp.config_dir / pathlib.Path(model_config_file).name,
)

    shutil.copy2(
    plate_config_file,
    exp.config_dir / pathlib.Path(plate_config_file).name,
)

    if augmentation_path:
        shutil.copy2(
            augmentation_path,
            exp.config_dir / pathlib.Path(augmentation_path).name,
    )

    training_args = {
    "model_config_file": str(model_config_file),
    "plate_config_file": str(plate_config_file),
    "annotations": str(annotations),
    "val_annotations": str(val_annotations),
    "epochs": epochs,
    "batch_size": batch_size,
    "learning_rate": lr,
    "weight_decay": weight_decay,
    "plate_loss": plate_loss,
    "label_smoothing": label_smoothing,
    "seed": seed,
    "optimizer": "AdamW",
    "learning_rate": lr,
    "weight_decay": weight_decay,
    "clipnorm": global_clipnorm,
    "ema": use_ema,
}
    

    with open(exp.config_dir / "training_args.json", "w") as f:
        json.dump(training_args, f, indent=4)

    _log_fh = open(exp.train_log, "a", buffering=1)
    _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(sys.__stdout__, _log_fh)
    sys.stderr = Tee(sys.__stderr__, _log_fh)

    try:
        if seed is not None:
            keras.utils.set_random_seed(seed)
            tf.random.set_seed(seed)
            np.random.seed(seed)

        if mixed_precision_policy:
            keras.mixed_precision.set_global_policy(mixed_precision_policy)

        p_cfg = load_plate_config_from_yaml(plate_config_file)
        m_cfg = load_model_config_from_yaml(model_config_file)

        aug: A.Compose = (
            cast(A.Compose, A.load(augmentation_path, data_format="yaml"))
            if augmentation_path
            else default_train_augmentation(img_color_mode=p_cfg.image_color_mode)
        )

        train_ds = PlateRecognitionPyDataset(
            annotations, transform=aug, plate_config=p_cfg, batch_size=batch_size,
            shuffle=True, workers=workers, use_multiprocessing=use_multiprocessing,
            max_queue_size=max_queue_size,
        )
        val_ds = PlateRecognitionPyDataset(
            val_annotations, plate_config=p_cfg, batch_size=batch_size,
            shuffle=False, workers=workers, use_multiprocessing=use_multiprocessing,
            max_queue_size=max_queue_size,
        )

        has_region = train_ds.region_recognition
        model = build_model(m_cfg, p_cfg, enable_region_head=has_region)

        if weights_path:
            model.load_weights(weights_path, skip_mismatch=True)

        total_steps = epochs * len(train_ds)
        warmup_steps = int(total_steps * warmup_fraction)
        decay_schedule = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=lr * 0.1 if warmup_steps > 0 else lr,
            decay_steps=total_steps - warmup_steps,
            alpha=final_lr_factor,
            warmup_steps=warmup_steps,
            warmup_target=lr if warmup_steps > 0 else None,
        )

        opt = AdamW(
            learning_rate=decay_schedule,
            weight_decay=weight_decay,
            global_clipnorm=global_clipnorm,
            use_ema=use_ema,
            ema_momentum=0.999,
        )
        

        # Exclude normalization layers, biases, and positional embeddings from weight decay
        opt.exclude_from_weight_decay(
            var_names=[n.strip() for n in wd_ignore.split(",") if n.strip()]
        )

        p_loss = (
    MaskedCCELoss(
        vocabulary_size=p_cfg.vocabulary_size,
        pad_idx=p_cfg.pad_idx,
        label_smoothing=label_smoothing,
        pad_weight=0.20,
        char_weight=1.0,
    )
    if plate_loss == "cce"
    else MaskedFocalCCELoss(
        vocabulary_size=p_cfg.vocabulary_size,
        pad_idx=p_cfg.pad_idx,
        alpha=plate_focal_alpha,
        gamma=plate_focal_gamma,
        label_smoothing=label_smoothing,
        pad_weight=0.20,
        char_weight=1.0,
    )
)
        r_loss = (
            keras.losses.CategoricalCrossentropy()
            if region_loss == "cce"
            else keras.losses.CategoricalFocalCrossentropy(alpha=region_focal_alpha, gamma=region_focal_gamma)
        )

        plate_metrics = [
            cat_acc_metric(p_cfg.max_plate_slots, p_cfg.vocabulary_size, pad_idx=p_cfg.pad_idx),
            plate_acc_metric(p_cfg.max_plate_slots, p_cfg.vocabulary_size, pad_idx=p_cfg.pad_idx),
            top_3_k_metric(p_cfg.vocabulary_size),
            plate_len_acc_metric(p_cfg.max_plate_slots, p_cfg.vocabulary_size, pad_idx=p_cfg.pad_idx),
        ]

        model.compile(
            loss={"plate": p_loss, "region": r_loss} if has_region else {"plate": p_loss},
            loss_weights={"plate": plate_loss_weight, "region": region_loss_weight} if has_region else None,
            optimizer=opt,
            metrics={"plate": plate_metrics},
        )

        metric_monitor = resolve_metric_name_for_logs(early_stopping_metric, has_region)
        metric_mode = EVAL_METRICS.get(early_stopping_metric, "max")

        cb = [
            EarlyStopping(monitor=metric_monitor, patience=early_stopping_patience, mode=metric_mode, verbose=1),
            ModelCheckpoint(exp.last_keras),
            ModelCheckpoint(exp.best_keras, monitor=metric_monitor, mode=metric_mode, save_best_only=True, verbose=1),
            TerminateOnNaN(),
            CSVLogger(str(exp.history_csv)),
            DVCLiveCallback(dir=str(exp.log_dir), save_dvc_exp=False),
        ]

        if tensorboard:
            tb_run = tensorboard_dir / datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S")
            tb_run.mkdir(parents=True, exist_ok=True)
            cb.append(TensorBoard(log_dir=tb_run))

        history = model.fit(
            train_ds,
            epochs=epochs,
            validation_data=val_ds,
            callbacks=cb,
            validation_freq=validation_freq,
        )

        # Finalize EMA variable weights post-training if EMA was enabled
        if hasattr(model.optimizer, "finalize_variable_values"):
            model.optimizer.finalize_variable_values(model.trainable_variables)

        best_ep = None
        if metric_monitor in history.history:
            best_val = (min if metric_mode == "min" else max)(history.history[metric_monitor])
            best_ep = history.history[metric_monitor].index(best_val) + 1

        exp.generate_plots(history, best_epoch=best_ep)
        exp.save_summary(
            history, model, batch_size, lr, p_cfg,
            dataset_info={
                "train_batches": len(train_ds),
                "val_batches": len(val_ds),
                "batch_size": batch_size,
            },
        )

    finally:
        sys.stdout = _orig_stdout
        sys.stderr = _orig_stderr
        _log_fh.close()


if __name__ == "__main__":
    train()