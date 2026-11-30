"""Day 11: Train a DCGAN on Fashion-MNIST and judge its samples.

A small Deep Convolutional GAN built in Keras (Conv2DTranspose generator,
strided-Conv2D discriminator, custom train_step with two optimizers and label
smoothing). Quality is judged by looking at a sample grid and a simple
diversity check, not by the loss alone. A diffusion forward process is
visualised to contrast stability and coverage.

Fashion-MNIST ships with Keras, so no files are needed in data/.
Only TensorFlow/Keras, NumPy and Matplotlib are used.
"""
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

SEED = 23
LATENT_DIM = 100
BATCH = 128
SHUFFLE_BUFFER = 4096
GPU_EPOCHS = 20   # lab setting when a GPU is available
CPU_EPOCHS = 4    # lab setting for CPU: just enough to see the model move


def set_seeds(seed=SEED):
    """Seed TensorFlow and NumPy, then report the environment."""
    tf.random.set_seed(seed)
    np.random.seed(seed)
    gpus = len(tf.config.list_physical_devices("GPU"))
    print("TensorFlow", tf.__version__, "| GPUs:", gpus)
    return gpus


def default_epochs():
    """20 epochs on GPU, 4 on CPU (as suggested in the lab)."""
    return GPU_EPOCHS if tf.config.list_physical_devices("GPU") else CPU_EPOCHS


# ---------------------------------------------------------------- data
def load_fashion_mnist():
    """Load Fashion-MNIST training images scaled to [-1, 1] with shape (N, 28, 28, 1).

    The generator ends in tanh, so real images must be on the same scale.
    Labels are dropped because a vanilla GAN is unconditional.
    """
    (x_train, _), (_, _) = keras.datasets.fashion_mnist.load_data()
    x_train = (x_train.astype("float32") - 127.5) / 127.5   # [0, 255] -> [-1, 1]
    x_train = np.expand_dims(x_train, axis=-1)               # (N, 28, 28, 1)
    return x_train


def make_dataset(x_train, batch=BATCH, shuffle_buffer=SHUFFLE_BUFFER):
    return (tf.data.Dataset.from_tensor_slices(x_train)
            .shuffle(shuffle_buffer)
            .batch(batch, drop_remainder=True)
            .prefetch(tf.data.AUTOTUNE))


# ---------------------------------------------------------------- models
def make_generator(latent_dim=LATENT_DIM):
    """Noise -> 28x28 image. Two Conv2DTranspose layers upsample 7x7 -> 14x14 -> 28x28."""
    return keras.Sequential([
        keras.Input(shape=(latent_dim,)),
        layers.Dense(7 * 7 * 128, use_bias=False),
        layers.BatchNormalization(), layers.LeakyReLU(0.2),
        layers.Reshape((7, 7, 128)),
        layers.Conv2DTranspose(128, 4, strides=2, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.LeakyReLU(0.2),          # -> 14x14
        layers.Conv2DTranspose(64, 4, strides=2, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.LeakyReLU(0.2),          # -> 28x28
        layers.Conv2D(1, 7, padding="same", activation="tanh"),
    ], name="generator")


def make_discriminator():
    """Image -> real/fake logit (no sigmoid; the loss uses from_logits=True)."""
    return keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(64, 4, strides=2, padding="same"),
        layers.LeakyReLU(0.2), layers.Dropout(0.3),                  # -> 14x14
        layers.Conv2D(128, 4, strides=2, padding="same"),
        layers.LeakyReLU(0.2), layers.Dropout(0.3),                  # -> 7x7
        layers.Flatten(),
        layers.Dense(1),                                              # logit
    ], name="discriminator")


class DCGAN(keras.Model):
    """Adversarial wrapper: custom train_step, two optimizers, one-sided label smoothing."""

    def __init__(self, generator, discriminator, latent_dim=LATENT_DIM):
        super().__init__()
        self.generator = generator
        self.discriminator = discriminator
        self.latent_dim = latent_dim
        self.d_loss_metric = keras.metrics.Mean(name="d_loss")
        self.g_loss_metric = keras.metrics.Mean(name="g_loss")

    def compile(self, d_opt, g_opt, loss_fn):
        super().compile()
        self.d_opt, self.g_opt, self.loss_fn = d_opt, g_opt, loss_fn

    @property
    def metrics(self):
        return [self.d_loss_metric, self.g_loss_metric]

    def train_step(self, real):
        bs = tf.shape(real)[0]

        # 1) Update the discriminator on real + fake. Real labels are smoothed to 0.9.
        z = tf.random.normal((bs, self.latent_dim))
        fake = self.generator(z, training=True)
        with tf.GradientTape() as tape:
            r_logits = self.discriminator(real, training=True)
            f_logits = self.discriminator(fake, training=True)
            d_loss = (self.loss_fn(0.9 * tf.ones_like(r_logits), r_logits)
                      + self.loss_fn(tf.zeros_like(f_logits), f_logits))
        grads = tape.gradient(d_loss, self.discriminator.trainable_weights)
        self.d_opt.apply_gradients(zip(grads, self.discriminator.trainable_weights))

        # 2) Update the generator so the discriminator calls its fakes "real".
        z = tf.random.normal((bs, self.latent_dim))
        with tf.GradientTape() as tape:
            f_logits = self.discriminator(self.generator(z, training=True), training=True)
            g_loss = self.loss_fn(tf.ones_like(f_logits), f_logits)
        grads = tape.gradient(g_loss, self.generator.trainable_weights)
        self.g_opt.apply_gradients(zip(grads, self.generator.trainable_weights))

        self.d_loss_metric.update_state(d_loss)
        self.g_loss_metric.update_state(g_loss)
        return {"d_loss": self.d_loss_metric.result(), "g_loss": self.g_loss_metric.result()}


def build_dcgan(latent_dim=LATENT_DIM):
    """Build generator, discriminator and the compiled DCGAN."""
    generator = make_generator(latent_dim)
    discriminator = make_discriminator()
    gan = DCGAN(generator, discriminator, latent_dim)
    gan.compile(
        d_opt=keras.optimizers.Adam(1e-4, beta_1=0.5),
        g_opt=keras.optimizers.Adam(1e-4, beta_1=0.5),
        loss_fn=keras.losses.BinaryCrossentropy(from_logits=True),
    )
    return gan, generator, discriminator


# ---------------------------------------------------------------- training
def make_fixed_noise(n=16, latent_dim=LATENT_DIM):
    """A FIXED noise batch so the same seeds can be watched improving epoch by epoch."""
    return tf.random.normal((n, latent_dim))


def to_uint8(images):
    """Map generator output from [-1, 1] to uint8 [0, 255]."""
    return (np.asarray(images) * 127.5 + 127.5).astype("uint8")


class Monitor(keras.callbacks.Callback):
    """After each epoch, render the fixed-noise grid and stash it for later plotting."""

    def __init__(self, fixed_noise=None):
        super().__init__()
        self.fixed_noise = make_fixed_noise() if fixed_noise is None else fixed_noise
        self.grids = []

    def on_epoch_end(self, epoch, logs=None):
        imgs = self.model.generator(self.fixed_noise, training=False).numpy()
        imgs = to_uint8(imgs)
        self.grids.append(imgs)
        setattr(self.model, "last_grid", imgs)  # stash for later plotting


def train_dcgan(gan, dataset, epochs=None, monitor=None):
    """Fit the DCGAN. Returns (history, monitor)."""
    epochs = default_epochs() if epochs is None else int(epochs)
    monitor = Monitor() if monitor is None else monitor
    history = gan.fit(dataset, epochs=epochs, callbacks=[monitor])
    return history, monitor


# ---------------------------------------------------------------- evaluation
def generate_samples(generator, n=16, latent_dim=LATENT_DIM):
    """Sample fresh noise and return uint8 images of shape (n, 28, 28, 1)."""
    z = tf.random.normal((n, latent_dim))
    return to_uint8(generator(z, training=False).numpy())


def diversity_check(generator, n=64, latent_dim=LATENT_DIM, threshold=5.0):
    """Mode-collapse check: mean pairwise L2 pixel distance across n samples.

    Mode collapse is invisible in the loss. If all samples are near-identical,
    the mean pairwise distance is tiny. This is a crude check: it shows that
    samples differ, not that every clothing category is covered.
    """
    big = generator(tf.random.normal((n, latent_dim)), training=False).numpy().reshape(n, -1)
    d = np.sqrt(((big[:, None, :] - big[None, :, :]) ** 2).sum(-1))
    mean_pairwise = float(d[np.triu_indices(n, k=1)].mean())
    unique_ish = int((d[0] > threshold).sum())
    return {
        "n_samples": int(n),
        "mean_pairwise_distance": round(mean_pairwise, 2),
        "distance_threshold": float(threshold),
        "unique_ish_from_sample_0": unique_ish,
    }


# ---------------------------------------------------------------- plots
def _finish_figure(fig, output_path):
    fig.tight_layout()
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_sample_grid(samples, title="DCGAN samples – Fashion-MNIST", rows=4, cols=4,
                     output_path=None):
    """Plot a rows x cols grid of uint8 samples."""
    fig, axes = plt.subplots(rows, cols, figsize=(5, 5))
    for i, ax in enumerate(np.atleast_1d(axes).flat):
        if i < len(samples):
            ax.imshow(samples[i, :, :, 0], cmap="gray")
        ax.axis("off")
    fig.suptitle(title)
    _finish_figure(fig, output_path)


def plot_losses(history, output_path=None):
    """Plot discriminator and generator loss per epoch.

    Losses should oscillate and stay roughly in a 0.7-1.6 band; they should not
    crash to 0 (the discriminator wins) or explode.
    """
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(history.history["d_loss"], marker="o", label="Discriminator loss")
    ax.plot(history.history["g_loss"], marker="o", label="Generator loss")
    ax.set_title("Day 11 DCGAN adversarial losses")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.25)
    _finish_figure(fig, output_path)


def plot_diffusion_forward(x_train, index=7, steps=(0.0, 0.25, 0.5, 0.75, 1.0),
                           output_path=None, seed=SEED):
    """Visualise a diffusion FORWARD process: a real garment gradually turned into noise.

    No training and no discriminator: a diffusion model trains one network to
    predict and undo this noise, which is why it avoids the adversarial game
    and the mode collapse a GAN can suffer from.
    """
    img = x_train[index, :, :, 0]                      # one real garment, in [-1, 1]
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(img.shape)
    fig, axes = plt.subplots(1, len(steps), figsize=(10, 2.4))
    for ax, a in zip(np.atleast_1d(axes), steps):      # a = fraction of noise added
        noisy = np.sqrt(1 - a) * img + np.sqrt(a) * noise
        ax.imshow(noisy, cmap="gray", vmin=-1, vmax=1)
        ax.set_title(f"a={a}")
        ax.axis("off")
    fig.suptitle("Diffusion FORWARD process: image -> noise (a diffusion U-Net learns to reverse this)")
    _finish_figure(fig, output_path)


# ---------------------------------------------------------------- saving
def save_day11_outputs(generator, discriminator, history, diversity, epochs,
                       model_dir=MODEL_DIR, report_dir=REPORT_DIR):
    """Save the generator/discriminator, training history and summary metrics."""
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    generator_path = model_dir / "day11_dcgan_generator.keras"
    discriminator_path = model_dir / "day11_dcgan_discriminator.keras"
    generator.save(generator_path)
    discriminator.save(discriminator_path)

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    (report_dir / "day11_training_history.json").write_text(json.dumps(hist, indent=4))

    summary = {
        "dataset": "Fashion-MNIST (bundled with Keras)",
        "epochs": int(epochs),
        "latent_dim": LATENT_DIM,
        "batch_size": BATCH,
        "final_d_loss": hist["d_loss"][-1],
        "final_g_loss": hist["g_loss"][-1],
        "diversity": diversity,
        "tensorflow_version": tf.__version__,
    }
    (report_dir / "day11_dcgan_metrics.json").write_text(json.dumps(summary, indent=4))
    return generator_path, discriminator_path
