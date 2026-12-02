"""Day 15: On-brand marketing images with Stable Diffusion (Hugging Face diffusers).

Generates marketing/product imagery from prompts templated on product metadata
(category + style + setting), controls quality and brand consistency with
negative prompts and guidance scale, fixes seeds so approved assets can be
reproduced, keeps a small prompt library, and wraps it all as a creative module.

Product metadata is reused from the Day 14 sample catalog. No training data is
needed: the model is pretrained Stable Diffusion v1.5.

Heavy libraries (torch, diffusers) are imported only inside the functions that
need them, so prompt building and the prompt library work without them.
A GPU runtime is recommended: on CPU generation works but takes minutes per image.
"""
from pathlib import Path
import json
import os
import re

import numpy as np
import matplotlib.pyplot as plt

from .day14_llm_assistant import PRODUCT_CATALOG

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
IMAGE_DIR = REPORT_DIR / "day15_images"
LIBRARY_PATH = REPORT_DIR / "day15_prompt_library.json"

# runwayml/stable-diffusion-v1-5 was taken down from Hugging Face in 2024. A community
# mirror is used by default; override with the SD_MODEL_ID environment variable.
DEFAULT_MODEL_ID = os.environ.get("SD_MODEL_ID", "sd-legacy/stable-diffusion-v1-5")

SEED = 42
DEFAULT_GUIDANCE = 7.5

# Brand building blocks: templated prompts keep every asset visually consistent.
STYLES = {
    "studio": "clean studio product photography, soft diffused lighting, seamless white backdrop, sharp focus, high detail",
    "lifestyle": "lifestyle photography, natural window light, shallow depth of field, warm inviting mood",
    "minimal": "minimalist flat lay, pastel background, soft shadows, plenty of negative space",
}
SETTINGS = {
    "home office": "on a tidy wooden desk in a bright home office",
    "outdoor cafe": "on a table at a sunny outdoor cafe",
    "gift": "beside a ribbon-wrapped gift box on a festive table",
    "seasonal sale": "surrounded by simple seasonal decorations with a celebratory feel",
}
BRAND_SUFFIX = "consistent brand palette of teal and warm white, professional advertising photo, high quality"
# Stable Diffusion garbles text and logos, so they are suppressed rather than requested.
NEGATIVE_PROMPT = ("text, watermark, logo, signature, blurry, low quality, deformed, distorted, "
                   "extra parts, cropped, oversaturated, ugly")


# ---------------------------------------------------------------- device and pipeline
def get_device():
    """'cuda' when a GPU is available, otherwise 'cpu'."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def default_settings(device=None):
    """Sensible generation settings: full quality on GPU, a lighter setup on CPU."""
    device = device or get_device()
    if device == "cuda":
        return {"steps": 30, "width": 512, "height": 512}
    return {"steps": 15, "width": 384, "height": 384}


def load_pipeline(model_id=None, device=None):
    """Load a pretrained Stable Diffusion pipeline via diffusers (GPU recommended)."""
    import torch
    from diffusers import StableDiffusionPipeline

    model_id = model_id or DEFAULT_MODEL_ID
    device = device or get_device()
    dtype = torch.float16 if device == "cuda" else torch.float32
    try:
        pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    except OSError as exc:
        raise OSError(
            f"Could not load {model_id!r}. Check your internet connection and the model name. "
            "To use a different copy of Stable Diffusion 1.5, set the SD_MODEL_ID environment variable."
        ) from exc
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()   # lowers memory use at a small speed cost
    return pipe


# ---------------------------------------------------------------- prompts
def get_product(product_id, catalog=None):
    for p in (PRODUCT_CATALOG if catalog is None else catalog):
        if p["id"] == product_id:
            return p
    raise KeyError(f"Unknown product id {product_id!r}.")


def build_prompt(product, style="studio", setting="home office"):
    """Template a prompt from product metadata (category + visual) plus style and setting."""
    if isinstance(product, str):
        product = get_product(product)
    if style not in STYLES:
        raise ValueError(f"style must be one of {sorted(STYLES)}")
    if setting not in SETTINGS:
        raise ValueError(f"setting must be one of {sorted(SETTINGS)}")
    return (f"{STYLES[style]}, {product['category'].lower()} product: {product['visual']}, "
            f"{SETTINGS[setting]}, {BRAND_SUFFIX}")


# ---------------------------------------------------------------- generation
def generate_image(pipe, prompt, negative_prompt=NEGATIVE_PROMPT, guidance_scale=DEFAULT_GUIDANCE,
                   steps=30, seed=SEED, width=512, height=512):
    """Generate one image. The seed fixes the starting noise, so the result is reproducible."""
    import torch
    device = str(pipe.device).split(":")[0]
    generator = torch.Generator(device=device).manual_seed(int(seed))
    result = pipe(prompt=prompt, negative_prompt=negative_prompt, guidance_scale=float(guidance_scale),
                  num_inference_steps=int(steps), generator=generator, width=int(width), height=int(height))
    return result.images[0]


def guidance_sweep(pipe, prompt, scales=(3.0, 7.5, 12.0), seed=SEED, **kwargs):
    """Same prompt and seed at different guidance scales, to show the quality/consistency trade-off."""
    return [(s, generate_image(pipe, prompt, guidance_scale=s, seed=seed, **kwargs)) for s in scales]


def show_images(images, titles=None, cols=None, output_path=None, figsize_per=3.2):
    """Show PIL images in a grid and optionally save the figure."""
    n = len(images)
    cols = cols or min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(figsize_per * cols, figsize_per * rows))
    for i, ax in enumerate(np.atleast_1d(axes).flat):
        if i < n:
            ax.imshow(images[i])
            if titles:
                ax.set_title(titles[i], fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


# ---------------------------------------------------------------- prompt library
def _slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def new_library_entry(product_id, style="studio", setting="home office", seed=SEED,
                      guidance_scale=DEFAULT_GUIDANCE, steps=30, width=512, height=512,
                      negative_prompt=NEGATIVE_PROMPT, model_id=None, approved=False):
    """One reproducible recipe: everything needed to regenerate the same asset."""
    product = get_product(product_id)
    return {
        "id": f"{product_id}-{_slug(style)}-{_slug(setting)}-s{int(seed)}",
        "product_id": product_id,
        "product_name": product["name"],
        "style": style,
        "setting": setting,
        "prompt": build_prompt(product, style, setting),
        "negative_prompt": negative_prompt,
        "seed": int(seed),
        "guidance_scale": float(guidance_scale),
        "steps": int(steps),
        "width": int(width),
        "height": int(height),
        "model_id": model_id or DEFAULT_MODEL_ID,
        "approved": bool(approved),
        "image_file": None,
    }


def save_library(entries, path=LIBRARY_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=4))
    return path


def load_library(path=LIBRARY_PATH):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else []


def render_entry(pipe, entry, image_dir=IMAGE_DIR, save=True):
    """Generate the image for a library entry and (optionally) save it as a PNG."""
    image = generate_image(pipe, entry["prompt"], entry["negative_prompt"], entry["guidance_scale"],
                           entry["steps"], entry["seed"], entry["width"], entry["height"])
    if save:
        image_dir = Path(image_dir)
        image_dir.mkdir(parents=True, exist_ok=True)
        path = image_dir / f"{entry['id']}.png"
        image.save(path)
        entry["image_file"] = str(path.relative_to(ROOT)) if ROOT in path.parents else str(path)
    return image


def reproduce_check(pipe, entry):
    """Regenerate an entry twice and compare. On the same machine the pixels should match.

    Results can differ slightly across different GPUs, drivers or library versions.
    """
    a = np.asarray(render_entry(pipe, entry, save=False), dtype=np.float32)
    b = np.asarray(render_entry(pipe, entry, save=False), dtype=np.float32)
    diff = float(np.abs(a - b).mean())
    return {"entry_id": entry["id"], "identical": bool(np.array_equal(a, b)), "mean_abs_pixel_diff": diff}


# ---------------------------------------------------------------- creative module
class CreativeModule:
    """RetailMind creative module: on-brand marketing images from product metadata."""

    def __init__(self, pipe=None, model_id=None, library_path=LIBRARY_PATH):
        self.model_id = model_id or DEFAULT_MODEL_ID
        self.pipe = pipe
        self.library_path = Path(library_path)
        self.library = load_library(self.library_path)

    def _ensure_pipe(self):
        if self.pipe is None:
            self.pipe = load_pipeline(self.model_id)
        return self.pipe

    def generate(self, product_id, style="studio", setting="home office", seed=SEED,
                 guidance_scale=DEFAULT_GUIDANCE, steps=None, width=None, height=None,
                 approved=False, save=True):
        """Generate one on-brand image and record its recipe in the prompt library."""
        pipe = self._ensure_pipe()
        defaults = default_settings(str(pipe.device).split(":")[0])
        entry = new_library_entry(
            product_id, style, setting, seed, guidance_scale,
            steps or defaults["steps"], width or defaults["width"], height or defaults["height"],
            model_id=self.model_id, approved=approved)
        # Re-generating an existing recipe must not silently un-approve it.
        previous = next((e for e in self.library if e["id"] == entry["id"]), None)
        if previous is not None and previous.get("approved"):
            entry["approved"] = True
        image = render_entry(pipe, entry, save=save)
        self.library = [e for e in self.library if e["id"] != entry["id"]] + [entry]
        return image, entry

    def campaign(self, product_id, styles=("studio", "lifestyle"), setting="home office", seed=SEED, **kwargs):
        """One image per style for a product, all from the same seed and brand suffix."""
        return [self.generate(product_id, style, setting, seed, **kwargs) for style in styles]

    def approve(self, entry_id, approved=True):
        for entry in self.library:
            if entry["id"] == entry_id:
                entry["approved"] = bool(approved)
                return entry
        raise KeyError(f"No library entry {entry_id!r}.")

    def regenerate(self, entry_id):
        """Reproduce an approved asset exactly from its stored recipe."""
        entry = next((e for e in self.library if e["id"] == entry_id), None)
        if entry is None:
            raise KeyError(f"No library entry {entry_id!r}.")
        return render_entry(self._ensure_pipe(), dict(entry), save=False)

    def save_library(self):
        return save_library(self.library, self.library_path)


# ---------------------------------------------------------------- persistence
def save_day15_outputs(library, device, extra=None, report_dir=REPORT_DIR):
    """Save the prompt library and a metadata file describing the run."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    save_library(library, report_dir / "day15_prompt_library.json")

    meta = {"model_id": DEFAULT_MODEL_ID, "device": device, "negative_prompt": NEGATIVE_PROMPT,
            "styles": STYLES, "settings": SETTINGS, "brand_suffix": BRAND_SUFFIX}
    try:
        import torch
        import diffusers
        meta["torch_version"] = torch.__version__
        meta["diffusers_version"] = diffusers.__version__
    except ImportError:
        pass
    meta.update(extra or {})
    (report_dir / "day15_generation_metadata.json").write_text(json.dumps(meta, indent=4))
    return report_dir / "day15_prompt_library.json"
