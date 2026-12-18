"""Grad-CAM explainability and quantitative CAM-in-Brain shortcut auditing.

Provides:
    - Nested-backbone-safe Grad-CAM extraction for EfficientNetB0 (``top_activation``)
      and DenseNet121 (``relu``), compatible with both ``float32`` and ``mixed_float16``
      and Keras 2.15 / Keras 3.
    - Eroded Otsu brain-parenchyma mask (``compute_brain_mask``) that isolates the
      largest brain tissue component and excludes skull/background/text borders.
    - Quantitative **CAM-in-Brain ratio** (``compute_cam_in_brain_ratio``): fraction of
      Grad-CAM activation energy falling inside brain parenchyma vs outside borders.
    - High-resolution 300-DPI Grad-CAM overlay panel covering TP, TN, and FP/FN cases.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

logger = logging.getLogger(__name__)


def _find_nested_backbone(model: keras.Model) -> Tuple[Optional[int], Optional[keras.Model]]:
    """Return ``(layer_index, backbone_model)`` for a nested Functional backbone, if any."""
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, keras.Model) and not isinstance(layer, keras.Sequential):
            return idx, layer
    return None, None


def find_last_conv_layer(
    model_or_backbone: keras.Model,
    preferred_names: Sequence[str] = ("top_activation", "relu"),
) -> str:
    """Locate the target 4D convolutional/activation layer name for Grad-CAM."""
    layer_names = {layer.name for layer in model_or_backbone.layers}
    for name in preferred_names:
        if name in layer_names:
            return name

    for layer in reversed(model_or_backbone.layers):
        out_shape = getattr(layer, "output_shape", None)
        if out_shape is None:
            try:
                out_shape = layer.output.shape
            except Exception:
                continue
        if isinstance(out_shape, (tuple, list)) and len(out_shape) == 4:
            return layer.name

    raise ValueError(
        f"Could not find a 4D feature-map layer in model '{model_or_backbone.name}' for Grad-CAM."
    )


def compute_gradcam(
    model: keras.Model,
    image: np.ndarray,
    target_layer_name: Optional[str] = None,
    preferred_layer_names: Sequence[str] = ("top_activation", "relu"),
) -> np.ndarray:
    """Compute a normalized ``[0, 1]`` Grad-CAM heatmap for a single ``(H, W, 3)`` RGB MRI.

    Handles both nested Functional backbones (EfficientNetB0, DenseNet121) and flat
    models (Custom CNN), under both ``float32`` and ``mixed_float16`` policies.
    """
    if image.ndim == 3:
        img_batch = np.expand_dims(image.astype(np.float32, copy=False), axis=0)
    elif image.ndim == 4 and image.shape[0] == 1:
        img_batch = image.astype(np.float32, copy=False)
    else:
        raise ValueError(f"Expected image of shape (H, W, 3) or (1, H, W, 3), got {image.shape}.")

    target_h, target_w = int(img_batch.shape[1]), int(img_batch.shape[2])
    img_tensor = tf.convert_to_tensor(img_batch, dtype=tf.float32)

    backbone_idx, backbone = _find_nested_backbone(model)

    if backbone is not None and backbone_idx is not None:
        conv_name = target_layer_name or find_last_conv_layer(
            backbone, preferred_names=preferred_layer_names
        )
        backbone_grad_model = keras.Model(
            inputs=backbone.input,
            outputs=[backbone.get_layer(conv_name).output, backbone.output],
        )

        # Forward pass through pre-backbone layers (skip InputLayer & inference-identity aug)
        x_pre = img_tensor
        for layer in model.layers[:backbone_idx]:
            if isinstance(layer, (keras.layers.InputLayer, keras.Sequential)):
                continue
            x_pre = layer(x_pre, training=False)

        post_layers = model.layers[backbone_idx + 1 :]

        with tf.GradientTape() as tape:
            conv_outputs, x = backbone_grad_model(x_pre, training=False)
            tape.watch(conv_outputs)
            for layer in post_layers:
                x = layer(x, training=False)
            score = tf.cast(x[:, 0], tf.float32)

        grads = tape.gradient(score, conv_outputs)
    else:
        conv_name = target_layer_name or find_last_conv_layer(
            model, preferred_names=preferred_layer_names
        )
        grad_model = keras.Model(
            inputs=model.input,
            outputs=[model.get_layer(conv_name).output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(img_tensor, training=False)
            tape.watch(conv_outputs)
            score = tf.cast(preds[:, 0], tf.float32)
        grads = tape.gradient(score, conv_outputs)

    if grads is None:
        logger.warning("Grad-CAM received None gradients for model '%s'; returning zero map.", model.name)
        return np.zeros((target_h, target_w), dtype=np.float32)

    grads_f32 = tf.cast(grads, tf.float32)
    conv_f32 = tf.cast(conv_outputs[0], tf.float32)
    pooled_grads = tf.reduce_mean(grads_f32, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_f32 * pooled_grads, axis=-1)
    cam = tf.nn.relu(cam).numpy().astype(np.float32)

    cam_max = float(cam.max())
    if cam_max > 1e-8:
        cam /= cam_max
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    heatmap = cv2.resize(cam, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return np.clip(heatmap, 0.0, 1.0).astype(np.float32)


def compute_brain_mask(
    image: np.ndarray,
    erode_kernel_size: int = 5,
    close_kernel_size: int = 11,
) -> np.ndarray:
    """Compute an eroded Otsu binary mask of brain parenchyma (excluding skull/borders/text).

    Returns:
        Boolean array of shape ``(H, W)`` where ``True`` indicates interior brain tissue.
    """
    img_u8 = np.clip(image, 0, 255).astype(np.uint8)
    if img_u8.ndim == 3:
        gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_u8

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Keep the largest foreground connected component to discard corner scanner text
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    if num_labels > 1:
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest_label).astype(np.uint8) * 255
    else:
        mask = thresh

    # Close interior holes (e.g., dark ventricles)
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

    # Erode outer boundary to exclude skull rim and background borders
    if erode_kernel_size > 1:
        erode_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (erode_kernel_size, erode_kernel_size)
        )
        eroded = cv2.erode(mask, erode_kernel, iterations=1)
        if eroded.sum() > 0:
            mask = eroded

    bool_mask = mask > 0
    if not np.any(bool_mask):
        return np.ones(gray.shape[:2], dtype=bool)
    return bool_mask


def compute_cam_in_brain_ratio(heatmap: np.ndarray, brain_mask: np.ndarray) -> float:
    """Return the fraction of total Grad-CAM activation energy inside *brain_mask*."""
    hmap = np.clip(np.asarray(heatmap, dtype=np.float64), 0.0, None)
    total_energy = float(hmap.sum())
    if total_energy <= 1e-8:
        return 0.0
    in_brain_energy = float(hmap[np.asarray(brain_mask, dtype=bool)].sum())
    return float(np.clip(in_brain_energy / total_energy, 0.0, 1.0))


def _overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    """Blend a JET-colored ``[0, 1]`` Grad-CAM heatmap onto an RGB MRI image."""
    base = np.clip(image, 0, 255).astype(np.uint8)
    hm_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(base, 1.0 - alpha, colored_rgb, alpha, 0)
    return blended


def select_explainability_cases(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    max_tp: int = 2,
    max_tn: int = 2,
    max_errors: int = 8,
) -> List[Tuple[int, str]]:
    """Select representative TP, TN, and FP/FN test indices for Grad-CAM inspection."""
    y_t = np.asarray(y_true, dtype=np.int32).reshape(-1)
    y_p = np.asarray(y_pred, dtype=np.int32).reshape(-1)
    probs = np.asarray(y_prob, dtype=np.float64).reshape(-1)

    tp_idx = np.where((y_t == 1) & (y_p == 1))[0]
    tn_idx = np.where((y_t == 0) & (y_p == 0))[0]
    fp_idx = np.where((y_t == 0) & (y_p == 1))[0]
    fn_idx = np.where((y_t == 1) & (y_p == 0))[0]

    # Pick highest-confidence TP and TN
    tp_sorted = tp_idx[np.argsort(-probs[tp_idx])][:max_tp]
    tn_sorted = tn_idx[np.argsort(probs[tn_idx])][:max_tn]

    # Prioritize FN (missed tumors — clinically critical) then FP, up to max_errors
    fn_sorted = fn_idx[np.argsort(probs[fn_idx])]
    fp_sorted = fp_idx[np.argsort(-probs[fp_idx])]
    errors: List[Tuple[int, str]] = (
        [(int(i), "FN") for i in fn_sorted] + [(int(i), "FP") for i in fp_sorted]
    )[:max_errors]

    selected: List[Tuple[int, str]] = (
        [(int(i), "TP") for i in tp_sorted]
        + [(int(i), "TN") for i in tn_sorted]
        + errors
    )
    return selected


def evaluate_gradcam_suite(
    effnet_model: keras.Model,
    densenet_model: keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    paths_test: Sequence[str],
    save_path: Union[str, Path],
    max_tp: int = 2,
    max_tn: int = 2,
    max_errors: int = 8,
    dpi: int = 300,
) -> Dict[str, Any]:
    """Run dual-backbone Grad-CAM + CAM-in-Brain audit and save a 300-DPI overlay panel.

    Returns:
        Summary dictionary with mean/median CAM-in-Brain ratios per backbone and per-case records.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    selected = select_explainability_cases(
        y_true=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        max_tp=max_tp,
        max_tn=max_tn,
        max_errors=max_errors,
    )
    if not selected:
        logger.warning("No test cases selected for Grad-CAM suite.")
        return {"cases": [], "effnet_mean_cam_in_brain": 0.0, "densenet_mean_cam_in_brain": 0.0}

    records: List[Dict[str, Any]] = []
    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 3, figsize=(11.5, 3.4 * n_rows))
    if n_rows == 1:
        axes = np.asarray(axes).reshape(1, 3)

    eff_ratios: List[float] = []
    dense_ratios: List[float] = []

    for row_idx, (sample_idx, case_type) in enumerate(selected):
        img = X_test[sample_idx]
        brain_mask = compute_brain_mask(img)
        hm_eff = compute_gradcam(
            effnet_model, img, preferred_layer_names=("top_activation",)
        )
        hm_dense = compute_gradcam(
            densenet_model, img, preferred_layer_names=("relu",)
        )

        ratio_eff = compute_cam_in_brain_ratio(hm_eff, brain_mask)
        ratio_dense = compute_cam_in_brain_ratio(hm_dense, brain_mask)
        eff_ratios.append(ratio_eff)
        dense_ratios.append(ratio_dense)

        fname = Path(paths_test[sample_idx]).name if sample_idx < len(paths_test) else f"idx_{sample_idx}"
        true_lbl = "Tumor" if int(y_test[sample_idx]) == 1 else "Healthy"
        pred_lbl = "Tumor" if int(y_pred[sample_idx]) == 1 else "Healthy"
        prob_val = float(y_prob[sample_idx])

        records.append(
            {
                "index": int(sample_idx),
                "filename": fname,
                "case_type": case_type,
                "y_true": int(y_test[sample_idx]),
                "y_pred": int(y_pred[sample_idx]),
                "y_prob": prob_val,
                "effnet_cam_in_brain": round(ratio_eff, 4),
                "densenet_cam_in_brain": round(ratio_dense, 4),
            }
        )

        # Col 0: Original MRI + Otsu brain mask contour
        ax0 = axes[row_idx, 0]
        ax0.imshow(np.clip(img, 0, 255).astype(np.uint8))
        ax0.contour(brain_mask.astype(np.float32), levels=[0.5], colors=["cyan"], linewidths=1.1)
        ax0.set_title(
            f"[{case_type}] {fname}\nTrue={true_lbl} | Pred={pred_lbl} (P={prob_val:.3f})",
            fontsize=9.5,
            fontweight="bold",
        )
        ax0.axis("off")

        # Col 1: EfficientNetB0 Grad-CAM overlay
        ax1 = axes[row_idx, 1]
        ax1.imshow(_overlay_heatmap(img, hm_eff))
        ax1.set_title(
            f"EfficientNetB0 Grad-CAM\nCAM-in-Brain: {ratio_eff * 100.0:.1f}%",
            fontsize=9.5,
            fontweight="bold",
        )
        ax1.axis("off")

        # Col 2: DenseNet121 Grad-CAM overlay
        ax2 = axes[row_idx, 2]
        ax2.imshow(_overlay_heatmap(img, hm_dense))
        ax2.set_title(
            f"DenseNet121 Grad-CAM\nCAM-in-Brain: {ratio_dense * 100.0:.1f}%",
            fontsize=9.5,
            fontweight="bold",
        )
        ax2.axis("off")

    fig.suptitle(
        "Dual-Backbone Grad-CAM Explainability & Parenchyma Focus Audit (Cyan = Eroded Otsu Brain Mask)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "panel_path": str(save_path),
        "n_cases": len(records),
        "effnet_mean_cam_in_brain": float(np.mean(eff_ratios)),
        "effnet_median_cam_in_brain": float(np.median(eff_ratios)),
        "densenet_mean_cam_in_brain": float(np.mean(dense_ratios)),
        "densenet_median_cam_in_brain": float(np.median(dense_ratios)),
        "cases": records,
    }
    logger.info(
        "Grad-CAM suite saved to %s (%d cases | Mean CAM-in-Brain: EffB0=%.1f%%, DenseNet121=%.1f%%)",
        save_path,
        len(records),
        summary["effnet_mean_cam_in_brain"] * 100.0,
        summary["densenet_mean_cam_in_brain"] * 100.0,
    )
    return summary
