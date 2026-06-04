"""One-time script to download SAM3 and save it locally.

Run this once with HF_TOKEN set:
    $env:HF_TOKEN="your_token_here"
    py download_model.py

After this completes, app.py will load from the local 'model/' folder
and no longer needs a token or internet connection.
"""

import os
import shutil
import sys
from pathlib import Path

MODEL_ID = "facebook/sam3"
LOCAL_MODEL_DIR = Path("model")


def main() -> None:
    token = os.getenv("HF_TOKEN")
    if not token:
        print("HF_TOKEN is required for the initial download.")
        print('Set it before running:  $env:HF_TOKEN="your_token_here"')
        sys.exit(1)

    if LOCAL_MODEL_DIR.exists() and any(LOCAL_MODEL_DIR.iterdir()):
        print(f"'{LOCAL_MODEL_DIR}' already exists and is not empty.")
        answer = input("Overwrite? (yes/no)\n> ").strip().lower()
        if answer not in {"yes", "y"}:
            print("Aborted.")
            return
        # Clear existing directory to prevent stale artifacts
        import shutil
        print(f"  Removing existing directory '{LOCAL_MODEL_DIR}'...")
        shutil.rmtree(LOCAL_MODEL_DIR)

    print(f"Downloading {MODEL_ID} ...")

    from transformers import Sam3Model, Sam3Processor

    print("  Downloading processor...")
    processor = Sam3Processor.from_pretrained(MODEL_ID, token=token)

    print("  Downloading model weights...")
    model = Sam3Model.from_pretrained(MODEL_ID, token=token)

    LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"  Saving processor to {LOCAL_MODEL_DIR.resolve()} ...")
    processor.save_pretrained(LOCAL_MODEL_DIR)

    print(f"  Saving model to {LOCAL_MODEL_DIR.resolve()} ...")
    model.save_pretrained(LOCAL_MODEL_DIR)

    print(f"\nDone. SAM3 saved to '{LOCAL_MODEL_DIR.resolve()}'.")
    print("You can now run app.py without HF_TOKEN or internet.")


if __name__ == "__main__":
    main()
