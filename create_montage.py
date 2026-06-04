from PIL import Image
import os

# --- settings ---
folder = "outputs/run_004/SAM3_grid"
out_path = os.path.join(folder, "SAM3_gridsearch_montage.png")

mask_vals  = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]   # 8 cols
score_vals = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]        # 7 rows

# filename format: threshold_{score}_mask_{mask}.png
def fname(score, mask):
    return os.path.join(folder, f"threshold_{score:.2f}_mask_{mask:.2f}.png")

# --- load first image to define tile size ---
with Image.open(fname(score_vals[0], mask_vals[0])) as first_src:
    first = first_src.convert("RGB")
    tile_w, tile_h = first.size

cols = len(mask_vals)
rows = len(score_vals)

# --- create canvas (no spacing) ---
montage = Image.new("RGB", (cols * tile_w, rows * tile_h), (255, 255, 255))

# --- paste images (row-major: score rows, mask cols) ---
for r, score in enumerate(score_vals):
    for c, mask in enumerate(mask_vals):
        path = fname(score, mask)
        with Image.open(path) as img_src:
            img = img_src.convert("RGB")
            # if sizes differ, force to same size (tight grid)
            if img.size != (tile_w, tile_h):
                img = img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            montage.paste(img, (c * tile_w, r * tile_h))

# PNG output does not use quality parameter; use optimize for smaller file size
montage.save(out_path, optimize=True)
print("Saved:", out_path)