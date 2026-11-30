"""Day 8: Grad-CAM explanations for the saved Day 7 Fashion-MNIST MobileNetV2 model."""
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import matplotlib.pyplot as plt

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]
IMAGE_SIZE = (96, 96)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "models" / "day7_transfer_learning.keras"
REPORTS_DIR = ROOT / "reports"


def load_day7_model(model_path=DEFAULT_MODEL_PATH):
    """Load the already-trained Day 7 model; no training is performed."""
    model_path = Path(model_path)
    if not model_path.exists():
        alternatives = [
            ROOT / "models" / "day7_mobilenetv2.keras",
            ROOT / "models" / "day7_transfer_learning.h5",
        ]
        model_path = next((p for p in alternatives if p.exists()), model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Day 7 model not found at {model_path}. Run Day 7 and save its model "
            "as models/day7_transfer_learning.keras (or models/day7_mobilenetv2.keras)."
        )
    return keras.models.load_model(model_path)


def prepare_single_image(image):
    """Convert one 28x28 grayscale image to the Day 7 MobileNetV2 input format."""
    image = tf.convert_to_tensor(image, dtype=tf.float32)
    if image.shape.rank == 2:
        image = image[..., tf.newaxis]
    # Fashion-MNIST is expected in [0, 1]; tolerate raw [0, 255] input too.
    image = tf.cond(tf.reduce_max(image) > 1.0, lambda: image / 255.0, lambda: image)
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.image.grayscale_to_rgb(image)
    image = preprocess_input(image * 255.0)
    return tf.expand_dims(image, axis=0)


def _get_backbone_and_conv_layer(model):
    backbone = next(
        (layer for layer in model.layers
         if isinstance(layer, keras.Model) and "mobilenet" in layer.name.lower()),
        None,
    )
    if backbone is None:
        raise ValueError(
            "Could not find the nested MobileNetV2 backbone. "
            "Check that the Day 7 model contains a layer named like 'mobilenetv2_backbone'."
        )
    conv_layer = next(
        (layer for layer in reversed(backbone.layers)
         if isinstance(layer, keras.layers.Conv2D)),
        None,
    )
    if conv_layer is None:
        raise ValueError("No Conv2D layer was found inside the MobileNetV2 backbone.")
    return backbone, conv_layer


def make_gradcam_heatmap(model, image_batch, class_index=None):
    """Return normalized Grad-CAM heatmap and the explained class index."""
    backbone, conv_layer = _get_backbone_and_conv_layer(model)

    feature_model = keras.Model(
        inputs=backbone.input,
        outputs=[backbone.get_layer(conv_layer.name).output, backbone.output],
    )

    # Reapply the layers following the nested backbone to preserve the exact Day 7 head.
    try:
        backbone_position = model.layers.index(backbone)
    except ValueError as exc:
        raise ValueError("Could not locate the MobileNetV2 backbone in the model.") from exc
    head_layers = [
        layer for layer in model.layers[backbone_position + 1:]
        if not isinstance(layer, keras.layers.InputLayer)
    ]

    with tf.GradientTape() as tape:
        conv_outputs, backbone_outputs = feature_model(image_batch, training=False)
        x = backbone_outputs
        for layer in head_layers:
            if isinstance(layer, keras.layers.Dropout):
                x = layer(x, training=False)
            else:
                x = layer(x)
        predictions = x
        if class_index is None:
            class_index = tf.argmax(predictions[0])
        class_index_tensor = tf.cast(class_index, tf.int32)
        class_score = predictions[:, class_index_tensor]

    gradients = tape.gradient(class_score, conv_outputs)
    if gradients is None:
        raise RuntimeError(
            "Gradients could not be computed. The Day 7 model's backbone/head "
            "may be connected differently than expected."
        )
    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_outputs[0] * weights, axis=-1)
    cam = tf.maximum(cam, 0)
    heatmap = cam / (tf.reduce_max(cam) + keras.backend.epsilon())
    return heatmap.numpy(), int(class_index_tensor.numpy())


def overlay_gradcam(image, heatmap, alpha=0.40, output_path=None, title=None):
    """Display original image, heatmap, and overlay; optionally save the figure."""
    original = tf.convert_to_tensor(image, dtype=tf.float32)
    if original.shape.rank == 3 and original.shape[-1] == 1:
        original = tf.squeeze(original, axis=-1)
    if tf.reduce_max(original) > 1.0:
        original = original / 255.0
    original = tf.image.resize(original[..., tf.newaxis], IMAGE_SIZE).numpy().squeeze()
    heatmap = tf.image.resize(
        tf.convert_to_tensor(heatmap[..., np.newaxis], dtype=tf.float32),
        IMAGE_SIZE,
        method="bilinear",
    ).numpy().squeeze()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Original image")
    axes[1].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM heatmap")
    axes[2].imshow(original, cmap="gray")
    axes[2].imshow(heatmap, cmap="jet", alpha=alpha, vmin=0, vmax=1)
    axes[2].set_title(title or "Grad-CAM overlay")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def save_gradcam_metadata(output_path, sample_index, true_class, predicted_class,
                          confidence, class_names=CLASS_NAMES):
    """Save compact, reproducible metadata for one Grad-CAM explanation."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sample_index": int(sample_index),
        "true_class_index": int(true_class),
        "true_class": class_names[int(true_class)],
        "predicted_class_index": int(predicted_class),
        "predicted_class": class_names[int(predicted_class)],
        "confidence": float(confidence),
    }
    output_path.write_text(json.dumps(payload, indent=4))
    return payload
