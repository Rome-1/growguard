"""
Qwen-VL-2B quantization helper.

Downloads the Qwen-VL-2B-Instruct model from HuggingFace Hub, applies 4-bit
GPTQ quantization using a sample calibration dataset (PlantVillage images),
and saves the quantized checkpoint to a local path.

Requirements:
    pip install transformers auto-gptq optimum huggingface-hub Pillow

Usage:
    python quantize.py --output /opt/growguard/models/qwen-vl-2b-4bit
    python quantize.py --output /opt/growguard/models/qwen-vl-2b-4bit --test
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# PlantVillage calibration images
# We use 25 publicly available thumbnail URLs from the PlantVillage dataset.
# In production replace with your own greenhouse images for better calibration.
# ---------------------------------------------------------------------------

_SOURCE_MODEL_ID = "Qwen/Qwen-VL-Chat"  # HuggingFace model ID
_CALIBRATION_IMAGE_URLS: list[str] = [
    # Subset of PlantVillage validation images (JPEG thumbs, freely available)
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Tomato___Bacterial_spot/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Tomato___healthy/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Tomato___Early_blight/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Tomato___Late_blight/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Tomato___Leaf_Mold/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Tomato___Septoria_leaf_spot/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Tomato___Spider_mites Two-spotted_spider_mite/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Tomato___Target_Spot/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Tomato___Tomato_Yellow_Leaf_Curl_Virus/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Tomato___Tomato_mosaic_virus/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Pepper,_bell___Bacterial_spot/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Pepper,_bell___healthy/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Strawberry___Leaf_scorch/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Strawberry___healthy/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Potato___Early_blight/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Potato___Late_blight/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Potato___healthy/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Corn_(maize)___Common_rust_/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Corn_(maize)___Northern_Leaf_Blight/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Corn_(maize)___healthy/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Apple___Apple_scab/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Apple___Black_rot/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Apple___Cedar_apple_rust/0.jpg",
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/Apple___healthy/0.jpg",
]

_CALIBRATION_PROMPT = (
    "Analyze this greenhouse plant image. "
    "Classify as: healthy | watch | anomaly | critical. "
    "Return JSON only."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantize Qwen-VL-2B to 4-bit GPTQ for Raspberry Pi 5 deployment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output",
        default="/opt/growguard/models/qwen-vl-2b-4bit",
        help="Output path for the quantized checkpoint",
    )
    parser.add_argument(
        "--source-model",
        default=_SOURCE_MODEL_ID,
        help="HuggingFace model ID to quantize",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=4,
        choices=[4, 8],
        help="Quantization bit width",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=128,
        help="GPTQ group size (128 is standard for Qwen)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run a quick inference test on the saved model after quantization",
    )
    return parser.parse_args()


def download_calibration_images() -> list:
    """
    Download PlantVillage calibration images. Returns a list of PIL.Image objects.
    Silently skips URLs that fail (network issues, 404s).
    """
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required: pip install Pillow") from exc

    images = []
    print(f"\nDownloading {len(_CALIBRATION_IMAGE_URLS)} calibration images...")

    for i, url in enumerate(_CALIBRATION_IMAGE_URLS, 1):
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                data = resp.read()
            img = Image.open(io.BytesIO(data)).convert("RGB").resize((448, 448))
            images.append(img)
            print(f"  [{i:02d}/{len(_CALIBRATION_IMAGE_URLS)}] OK — {Path(url).name}")
        except Exception as exc:
            print(f"  [{i:02d}/{len(_CALIBRATION_IMAGE_URLS)}] SKIP — {exc}")

    print(f"\nLoaded {len(images)} calibration images.\n")
    if len(images) < 5:
        raise RuntimeError(
            f"Only {len(images)} calibration images loaded — need at least 5. "
            "Check network connectivity."
        )
    return images


def build_calibration_dataset(images: list, tokenizer) -> list[dict]:
    """
    Format calibration images as multimodal chat inputs for GPTQ calibration.
    Returns a list of tokenized dicts compatible with auto-gptq.
    """
    dataset = []
    for img in images:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": _CALIBRATION_PROMPT},
                ],
            }
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(
            text=[text],
            images=[img],
            return_tensors="pt",
        )
        dataset.append({"input_ids": inputs["input_ids"][0]})
    return dataset


def quantize(args: argparse.Namespace) -> None:
    """Main quantization pipeline."""
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Source model : {args.source_model}")
    print(f"Output path  : {output_path}")
    print(f"Bits         : {args.bits}")
    print(f"Group size   : {args.group_size}")
    print()

    try:
        from transformers import AutoProcessor
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Required: pip install transformers auto-gptq optimum"
        ) from exc

    # 1. Download calibration images
    images = download_calibration_images()

    # 2. Load tokenizer/processor from HuggingFace
    print("Loading processor from HuggingFace Hub...")
    tokenizer = AutoProcessor.from_pretrained(
        args.source_model,
        trust_remote_code=True,
    )
    print("Processor loaded.\n")

    # 3. Build calibration dataset
    print("Building calibration dataset...")
    cal_dataset = build_calibration_dataset(images, tokenizer)
    print(f"Calibration dataset: {len(cal_dataset)} samples.\n")

    # 4. Load float model for quantization
    print("Loading full-precision model (this may take several minutes)...")
    quantize_config = BaseQuantizeConfig(
        bits=args.bits,
        group_size=args.group_size,
        desc_act=False,  # False = faster, lower perplexity on vision models
    )

    model = AutoGPTQForCausalLM.from_pretrained(
        args.source_model,
        quantize_config=quantize_config,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    print("Model loaded.\n")

    # 5. Quantize
    print("Running GPTQ quantization...")
    model.quantize(cal_dataset)
    print("Quantization complete.\n")

    # 6. Save
    print(f"Saving quantized model to {output_path}...")
    model.save_quantized(str(output_path), use_safetensors=True)
    tokenizer.save_pretrained(str(output_path))
    print("Saved.\n")

    # Report approximate size
    safetensors = list(output_path.glob("*.safetensors"))
    total_mb = sum(f.stat().st_size for f in safetensors) / (1024 * 1024)
    print(f"Checkpoint size: {total_mb:.0f} MB ({len(safetensors)} shard(s))")


def run_inference_test(output_path: str) -> None:
    """Quick smoke test: load the saved model and run one inference pass."""
    print("\n--- Running inference test ---")
    from PIL import Image
    import io

    # Create a synthetic green image
    img = Image.new("RGB", (224, 224), color=(80, 160, 60))
    test_img_path = Path(output_path) / "_test_input.jpg"
    img.save(str(test_img_path), "JPEG")

    try:
        # Use the edge model wrapper for consistency
        sys.path.insert(0, str(Path(__file__).parent.parent / "edge"))
        from model import QwenVLModel

        model = QwenVLModel(checkpoint_path=output_path, device="cpu")
        model.load()
        result = model.classify(str(test_img_path))
        print(f"  Label      : {result.label}")
        print(f"  Confidence : {result.confidence:.2f}")
        print(f"  Disease    : {result.disease_name or '—'}")
        print(f"  Severity   : {result.severity}")
        model.unload()
        print("  [PASS] Inference test succeeded.")
    finally:
        if test_img_path.exists():
            test_img_path.unlink()


def main() -> None:
    args = parse_args()

    try:
        quantize(args)
    except Exception as exc:
        print(f"\n[ERROR] Quantization failed: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.test:
        try:
            run_inference_test(args.output)
        except Exception as exc:
            print(f"\n[ERROR] Inference test failed: {exc}", file=sys.stderr)
            sys.exit(1)

    print("\nDone. Deploy the checkpoint to your Raspberry Pi 5 nodes.")
    print(f"  checkpoint_path: {args.output}")


if __name__ == "__main__":
    main()
