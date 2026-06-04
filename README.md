# SAM3 CLI (Minimal)

This project runs SAM3 segmentation locally on your machine from an interactive terminal flow. It also supports an extended pipeline (`sam_gemini_pipeline.py`) that classifies detected objects using Google Gemini.

## Files

- `app.py` - Original standalone interactive script (segmentation only).
- `sam_gemini_pipeline.py` - Extended pipeline: segmentation + object cropping + Gemini classification.
- `requirements.txt` - Python dependencies.
- `Data/` - input images.
- `outputs/` - generated results.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 1. Hugging Face Token (Required for Model Download)
Set your Hugging Face token for the current PowerShell session to download SAM3:

```powershell
$env:HF_TOKEN="your_hf_token_here"
```

### 2. Gemini API Key (Required for Classification Pipeline)
If using `sam_gemini_pipeline.py`, set your Google Gemini API key:

```powershell
$env:GEMINI_API_KEY="your_gemini_api_key_here"
```
(Get one at [aistudio.google.com](https://aistudio.google.com/))

## Run

### Option A: Standard Segmentation (Local Only)
Runs the original `app.py` workflow. No Gemini API key needed.

```powershell
python app.py
```

### Option B: Segmentation + Classification
Runs the extended pipeline. Requires `GEMINI_API_KEY`.

```powershell
python sam_gemini_pipeline.py
```

The script will interactively ask you to:

1. **Choose a classification task** (see below).
2. Enter a prompt for SAM3 segmentation.
3. Select an image from the `Data/` folder.

It then:

1. Runs SAM3 segmentation locally.
2. Extracts bounding boxes for all detected objects (expanded by 1.1x).
3. Crops each object and sends it to Gemini (`gemini-3-flash-preview`, thinking: medium).
4. Saves rich diagnostics and structured results to `outputs/run_###/`.

## Classification Tasks

The pipeline supports two waste-classification tasks, chosen interactively each run.

### Task 1: Inert Classification Detection

Classifies waste as **inert** or **non-inert**.

| Main class | Subclasses |
|---|---|
| `inert` | `unreinforced_concrete`, `bricks`, `roof_tiles`, `clinkers`, `tiles` |
| `non_inert` | `gypsum`, `aerated_concrete`, `fiberglass_cement`, `asbestos`, `tar_wood`, `roofing_felt`, `ceramics_and_porcelain`, `railway_ballast`, `fly_ash`, `bottom_ash`, `metal_slag`, `non_ferrous_slag`, `incineration_slag`, `screening_sand`, `screening_rubble`, `other` |

### Task 2: Mixed Waste Classification

Classifies mixed construction/demolition waste into material categories.

| Main class | Subclasses |
|---|---|
| `finishing_coating` | _(none)_ |
| `hazardous_waste` | _(none)_ |
| `packaging` | _(none)_ |
| `polyolefins` | `rigid_polyolefins`, `rigid_polypropylene`, `non_rigid_polyolefins` |
| `polyvinyl_chloride_pvc` | `rigid_pvc_joinery`, `rigid_pvc_other` |
| `residual_waste` | _(none)_ |
| `synthetic_insulation` | `expanded_polystyrene_eps`, `polyisocyanurate_pir`, `polyurethane_pur_sprayed`, `polyurethane_pur_board`, `phenolic_foam`, `extruded_polystyrene_xps` |

## JSON Output Format

Each object result contains:

```json
{
  "main_class": "polyolefins",
  "subclass": "rigid_polypropylene",
  "reasoning": "The object appears to be a rigid white plastic container consistent with polypropylene."
}
```

For main classes without subclasses, `subclass` is set to `"none"`.

## Outputs

Each run creates a numbered folder in `outputs/`.

**Standard Outputs (`app.py` & `sam_gemini_pipeline.py`):**
- Segmented overlay image.
- Run summary: `run_summary.txt`.

**Extended Outputs (`sam_gemini_pipeline.py` only):**
- `classification_results.json`: Structured results manifest with task metadata, allowed labels, and per-object classifications.

**Diagnostics (`outputs/run_###/diagnostics/`):**
- `gemini_inputs/`: Individual crop images sent to the API.
- `bboxes_overlay.png`: Visual debug of expanded bounding boxes with object IDs and labels.
- `objects_log.jsonl`: Detailed per-object log (bbox coordinates, crop paths, raw API responses, errors).

## Notes

- Gemini model used: `gemini-3-flash-preview` with medium thinking.
- Default SAM3 model repo: `facebook/sam3`.
- First SAM3 run downloads the model to local `model/` directory.
- `app.py` remains a completely standalone script if you only need segmentation.
