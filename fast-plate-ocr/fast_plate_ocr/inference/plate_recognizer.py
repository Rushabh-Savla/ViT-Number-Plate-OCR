"""
fast_plate_ocr/inference/plate_recognizer.py

Standalone OCR inference for the trained ViT_NPR V2 checkpoint.
Includes a highly detailed, non-destructive diagnostic mode to debug 
sequence termination, label encoding, and PAD token behavior.

Usage:
    Production:
        python plate_recognizer.py --image test/img1.jpg
    
    Diagnostics:
        python plate_recognizer.py --image test/img1.jpg --debug
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple, Union

import cv2
import numpy as np


import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

try:
    import keras
    from fast_plate_ocr.core.process import (
        postprocess_output,
        preprocess_image,
        read_and_resize_plate_image,
    )
    from fast_plate_ocr.train.model.config import PlateConfig, load_plate_config_from_yaml
    # Register custom Keras layers required for deserialization
    import fast_plate_ocr.train.model.layers  # noqa: F401
except ImportError as exc:
    print(f"ERROR: Could not import required modules: {exc}", file=sys.stderr)
    print("Ensure you are running within the project virtualenv.", file=sys.stderr)
    sys.exit(1)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]



class LicensePlateRecognizer:
    """
    Production-grade Inference Engine for ViT_NPR Version 2.
    Supports single images, batches, and deep diagnostic analysis.
    """

    def __init__(
        self,
        model_path: Union[str, pathlib.Path],
        config_path: Union[str, pathlib.Path],
    ) -> None:
        """
        Initializes the OCR pipeline without recompiling the model.
        """
        self.model_path = pathlib.Path(model_path)
        self.config_path = pathlib.Path(config_path)

        self._validate_paths()
        
        self.config = self._load_config()
        self.model = self._load_model()
        self.pad_idx, self.pad_source = self._determine_pad_info()

    def _validate_paths(self) -> None:
        """Ensures all required files exist before initializing."""
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

    def _load_config(self) -> PlateConfig:
        """Loads the PlateConfig from the YAML file."""
        try:
            return load_plate_config_from_yaml(self.config_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to load config from {self.config_path}: {exc}") from exc

    def _load_model(self) -> keras.Model:
        """Loads the saved Keras checkpoint."""
        try:
            return keras.saving.load_model(self.model_path, compile=False)
        except Exception as exc:
            raise RuntimeError(f"Failed to load checkpoint '{self.model_path}': {exc}") from exc

    def _determine_pad_info(self) -> Tuple[int, str]:
        """
        Safely identifies the PAD index and its provenance.
        Never guesses; relies on config explicitly if available.
        """
        pad_char = self.config.pad_char
        alphabet = self.config.alphabet

        if hasattr(self.config, "pad_idx") and getattr(self.config, "pad_idx") is not None:
            return self.config.pad_idx, "PlateConfig.pad_idx"
        
        if pad_char in alphabet:
            return alphabet.index(pad_char), "Inferred (Found in PlateConfig.alphabet)"
        
        # If not in alphabet, standard seq2seq models append it as the final class
        inferred_idx = len(alphabet)
        return inferred_idx, "Inferred (Appended as last class outside alphabet)"

    def _idx_to_char(self, idx: int) -> str:
        """Maps an index to its character string."""
        if idx < len(self.config.alphabet):
            return self.config.alphabet[idx]
        if idx == self.pad_idx:
            return "PAD"
        return f"UNK({idx})"

    def _prepare_image(self, image: Union[str, pathlib.Path, np.ndarray]) -> np.ndarray:
        """
        Prepares an image perfectly mimicking training preprocessing.
        Handles both file paths and raw NumPy arrays.
        """
        if isinstance(image, (str, pathlib.Path)):
            img_path = str(image)
            if not pathlib.Path(img_path).is_file():
                raise FileNotFoundError(f"Input image not found: {img_path}")
            
            return read_and_resize_plate_image(
                image_path=img_path,
                img_height=self.config.img_height,
                img_width=self.config.img_width,
                image_color_mode=self.config.image_color_mode,
                keep_aspect_ratio=self.config.keep_aspect_ratio,
                interpolation_method=self.config.interpolation,
                padding_color=self.config.padding_color,
            )

        if isinstance(image, np.ndarray):
            if image.size == 0:
                raise ValueError("Provided NumPy image array is empty.")
            
            # Write to a secure temp file to guarantee read_and_resize_plate_image behavior
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                cv2.imwrite(tmp.name, image)
                tmp_path = tmp.name

            try:
                processed = read_and_resize_plate_image(
                    image_path=tmp_path,
                    img_height=self.config.img_height,
                    img_width=self.config.img_width,
                    image_color_mode=self.config.image_color_mode,
                    keep_aspect_ratio=self.config.keep_aspect_ratio,
                    interpolation_method=self.config.interpolation,
                    padding_color=self.config.padding_color,
                )
            finally:
                pathlib.Path(tmp_path).unlink(missing_ok=True)
            
            return processed

        raise TypeError(f"Unsupported image type: {type(image)}")

    def run(self, image: Union[str, pathlib.Path, np.ndarray], debug: bool = False) -> Dict[str, Any]:
        """Alias for run_one / predict."""
        return self.predict(image, debug=debug)

    def run_one(self, image: Union[str, pathlib.Path, np.ndarray], debug: bool = False) -> Dict[str, Any]:
        """Alias for run / predict."""
        return self.predict(image, debug=debug)

    def predict(self, image: Union[str, pathlib.Path, np.ndarray], debug: bool = False) -> Dict[str, Any]:
        """Runs inference on a single image."""
        start_time = time.perf_counter()
        
        # 1. Preprocessing
        resized_img = self._prepare_image(image)
        batch = preprocess_image(resized_img)
        
        # 2. Inference
        raw_output = self.model.predict(batch, verbose=0)
        
        # 3. Output Extraction (Supports dict, tuple, list, array)
        plate_out = None
        region_out = None
        
        if isinstance(raw_output, dict):
            plate_out = raw_output.get("plate", raw_output.get("output"))
            region_out = raw_output.get("region")
        elif isinstance(raw_output, (list, tuple)):
            plate_out = raw_output[0]
            region_out = raw_output[1] if len(raw_output) > 1 else None
        else:
            plate_out = raw_output

        if plate_out is None:
            raise ValueError("Could not extract plate output tensor from model predictions.")

        plate_out = np.asarray(plate_out)
        
        # 4. Diagnostics
        if debug:
            self._print_diagnostics(
                batch=batch,
                plate_out=plate_out,
                start_time=start_time
            )

        # 5. Decoding
        kwargs = {
            "model_output": plate_out,
            "max_plate_slots": self.config.max_plate_slots,
            "model_alphabet": self.config.alphabet,
            "pad_char": self.config.pad_char,
            "remove_pad_char": True,
            "return_confidence": True,
            "return_region": False,
        }

        if region_out is not None:
            kwargs["region_output"] = np.asarray(region_out)
            kwargs["return_region"] = True

        decoded = postprocess_output(**kwargs)[0]

        inference_time = time.perf_counter() - start_time

        result = {
            "plate": getattr(decoded, "plate", ""),
            "confidence": getattr(decoded, "confidence", 0.0),
            "inference_time": inference_time,
        }
        
        if hasattr(decoded, "region"):
            result["region"] = decoded.region

        return result

    def predict_batch(self, images: List[Union[str, pathlib.Path, np.ndarray]], debug: bool = False) -> List[Dict[str, Any]]:
        """Runs inference on a batch of images sequentially."""
        return [self.predict(img, debug=debug) for img in images]

    def _print_diagnostics(self, batch: np.ndarray, plate_out: np.ndarray, start_time: float) -> None:
        """
        Strict diagnostic engine. Dissects sequence outputs without modifying them.
        """
        probs = plate_out[0]
        max_slots, num_classes = probs.shape
        
        sum_probs = np.sum(probs[0])
        is_prob = bool(np.isclose(sum_probs, 1.0, atol=1e-2))
        
        # Convert logits to probability safely for metric calculation if needed
        if not is_prob:
            exp_preds = np.exp(probs - np.max(probs, axis=-1, keepdims=True))
            calc_probs = exp_preds / np.sum(exp_preds, axis=-1, keepdims=True)
        else:
            calc_probs = probs

        print("\n" + "="*80)
        print("🔍 DIAGNOSTIC REPORT: SEQUENCE TERMINATION ANALYSIS")
        print("="*80)
        print(f"Input tensor shape        : {batch.shape}")
        print(f"Input dtype               : {batch.dtype}")
        print(f"Output tensor shape       : {plate_out.shape}")
        print(f"Output dtype              : {plate_out.dtype}")
        print(f"Number of classes         : {num_classes}")
        print(f"Maximum sequence length   : {max_slots}")
        print(f"Alphabet length           : {len(self.config.alphabet)}")
        print(f"Alphabet                  : {self.config.alphabet}")
        print(f"PAD character             : '{self.config.pad_char}'")
        print(f"PAD index                 : {self.pad_idx}")
        print(f"PAD index source          : {self.pad_source}")
        print(f"Outputs format            : {'Probabilities' if is_prob else 'Logits'} (Sum={sum_probs:.3f})")
        print("="*80 + "\n")

        raw_argmax_indices = []
        raw_argmax_chars = []
        
        for slot in range(max_slots):
            slot_probs = calc_probs[slot]
            
            pred_idx = int(np.argmax(slot_probs))
            pred_char = self._idx_to_char(pred_idx)
            pred_prob = slot_probs[pred_idx]
            
            raw_argmax_indices.append(pred_idx)
            raw_argmax_chars.append(pred_char)
            
            actual_pad_prob = slot_probs[self.pad_idx] if self.pad_idx < num_classes else 0.0
            
            sorted_indices = np.argsort(slot_probs)[::-1]
            try:
                pad_rank = int(np.where(sorted_indices == self.pad_idx)[0][0]) + 1
            except IndexError:
                pad_rank = -1
                
            safe_probs = np.clip(slot_probs, 1e-12, 1.0)
            entropy = -np.sum(safe_probs * np.log(safe_probs))
            
            top5_indices = sorted_indices[:5]
            
            print("-" * 65)
            print(f"Slot {slot:02d}")
            print(f"Prediction                : {pred_char} (Idx: {pred_idx})")
            print(f"Predicted probability     : {pred_prob * 100:.2f}%")
            print(f"PAD probability           : {actual_pad_prob * 100:.2f}%")
            print(f"PAD rank                  : {pad_rank if pad_rank > 0 else 'N/A'}")
            print(f"Entropy                   : {entropy:.4f}")
            print("Top5                      :")
            
            for rank, idx in enumerate(top5_indices):
                char_str = self._idx_to_char(idx)
                prob_val = slot_probs[idx] * 100
                print(f"  {rank+1}. {str(char_str).ljust(4)} : {prob_val:6.2f}% (Idx: {idx})")

        print("-" * 65)
        print("\n" + "="*80)
        print("FINAL SEQUENCE RECONSTRUCTION")
        print("="*80)
        
        raw_decoded = "".join([c for c in raw_argmax_chars])
        clean_decoded = "".join([c for c in raw_argmax_chars if c != "PAD"])
        chars_removed = len(raw_decoded) - len(clean_decoded)
        pad_removed = sum(1 for c in raw_argmax_chars if c == "PAD")
        
        print(f"Raw argmax indices        : {raw_argmax_indices}")
        print(f"Raw argmax characters     : {raw_argmax_chars}")
        print(f"Decoded (before PAD rm)   : {raw_decoded}")
        print(f"Decoded (after PAD rm)    : {clean_decoded}")
        print(f"Characters removed        : {chars_removed}")
        print(f"PAD removed               : {pad_removed}")
        print(f"Final prediction          : {clean_decoded}")
        
        # Calculate confidences mimicking postprocess_output purely for diagnostic reporting
        confidences = []
        for i, p_idx in enumerate(raw_argmax_indices):
            if p_idx != self.pad_idx:
                confidences.append(float(calc_probs[i, p_idx]))
                
        if confidences:
            char_confs_str = ", ".join([f"{c:.2f}" for c in confidences])
            overall_conf = float(np.mean(confidences))
        else:
            char_confs_str = "N/A"
            overall_conf = 0.0
            
        print(f"Character confidence      : [{char_confs_str}]")
        print(f"Overall confidence        : {overall_conf * 100:.2f}%")
        
        elapsed = time.perf_counter() - start_time
        print(f"Inference time            : {elapsed * 1000:.2f} ms")
        print("="*80 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="ViT_NPR V2 OCR — Production & Diagnostic Inference.")
    parser.add_argument("--image", type=pathlib.Path, required=True, help="Path to the input image.")
    parser.add_argument(
        "--model-path", 
        type=pathlib.Path, 
        default=pathlib.Path(PROJECT_ROOT.parent
                            / "model_checkpoint"
                            / "dvclive_v2_3"
                            / "checkpoints"
                            / "best.keras"),
        help="Path to the trained Keras model."
    )
    parser.add_argument(
        "--plate-config", 
        type=pathlib.Path, 
        default=pathlib.Path(PROJECT_ROOT.parent / "config" / "latin_plate_config_v2.yaml"),
        help="Path to the PlateConfig YAML file."
    )
    parser.add_argument(
        "--debug", 
        action="store_true", 
        help="Enable strict diagnostic output for debugging sequence termination."
    )
    args = parser.parse_args()

    recognizer = LicensePlateRecognizer(
        model_path=args.model_path,
        config_path=args.plate_config,
    )
    
    try:
        result = recognizer.predict(image=args.image, debug=args.debug)
        if not args.debug:
            print(f"Predicted Plate : {result['plate']}")
            print(f"Confidence      : {result['confidence']:.4f}")
            if "region" in result:
                print(f"Region          : {result['region']}")
    except Exception as exc:
        print(f"FATAL ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()