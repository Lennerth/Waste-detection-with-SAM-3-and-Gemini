# SAM3 CLI (Minimal)

This project runs SAM3 segmentation locally on your machine from an interactive terminal flow.

## Files

- `app.py` - interactive script (prompt + image choice + local segmentation + output save)
- `requirements.txt` - minimal dependencies
- `Data/` - input images
- `outputs/` - generated segmented images (created automatically)

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Set your Hugging Face token for the current PowerShell session:

```powershell
$env:HF_TOKEN="your_hf_token_here"
```

The token is used to download/access `facebook/sam3` on first run. Inference itself is local.

## Run

```powershell
python app.py
```

The script asks:

1. `Which prompt do you want to give to SAM3?`
2. `Which image do you want to apply it on?`

After a successful run, it saves:

- Overlay image: `outputs/<image>_segmented_<timestamp>.png`
- Mask image: `outputs/<image>_mask_<timestamp>.png`

## Notes

- Default model repo ID is `facebook/sam3` in `app.py`.
- The script runs on CPU by default.
- First run can take time because model files are downloaded to the local Hugging Face cache.
- After first download, the model loads from local cache and no remote inference API is used.
