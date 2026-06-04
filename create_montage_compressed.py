from PIL import Image, ImageDraw, ImageFont
import os

folder = "outputs/run_004/SAM3_grid"
out_jpg = os.path.join(folder, "SAM3_gridsearch_labeled.jpg")

mask_vals  = [0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90]   # 8 cols
score_vals = [0.20,0.30,0.40,0.50,0.60,0.70,0.80]        # 7 rows

def fname(score, mask):
    return os.path.join(folder, f"threshold_{score:.2f}_mask_{mask:.2f}.png")

# load first tile
with Image.open(fname(score_vals[0], mask_vals[0])) as first_src:
    first = first_src.convert("RGB")
    tile_w, tile_h = first.size

cols, rows = len(mask_vals), len(score_vals)

# header band sizes (in pixels)
top_h  = int(tile_h * 0.18)   # space for column labels
left_w = int(tile_w * 0.35)   # space for row labels

W = left_w + cols * tile_w
H = top_h  + rows * tile_h
montage = Image.new("RGB", (W, H), (255, 255, 255))
draw = ImageDraw.Draw(montage)

def load_font(size):
    # Prefer TrueType fonts so text scales cleanly after resize.
    for path in ("arial.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()

# paste tiles
for r, score in enumerate(score_vals):
    for c, mask in enumerate(mask_vals):
        with Image.open(fname(score, mask)) as img_src:
            img = img_src.convert("RGB")
            if img.size != (tile_w, tile_h):
                img = img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            montage.paste(img, (left_w + c*tile_w, top_h + r*tile_h))

# downscale to a sane width for Overleaf + save compressed JPEG
target_width = 6000
scale = 1.0
if montage.width > target_width:
    scale = target_width / montage.width
    montage = montage.resize((target_width, int(montage.height*scale)), Image.Resampling.LANCZOS)

# draw text labels after resize so final text is crisp/readable
draw = ImageDraw.Draw(montage)
tile_w_s = max(1, int(tile_w * scale))
tile_h_s = max(1, int(tile_h * scale))
top_h_s = max(1, int(top_h * scale))
left_w_s = max(1, int(left_w * scale))

label_font = load_font(max(14, tile_h_s // 9))
axis_font = load_font(max(16, tile_h_s // 8))

def draw_centered_text(x, y, text, font):
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
    tw = x1 - x0
    th = y1 - y0
    draw.text(
        (int(x - tw / 2), int(y - th / 2)),
        text,
        fill=(0, 0, 0),
        font=font,
        stroke_fill=(255, 255, 255),
        stroke_width=1,
    )

# column headers
for c, mask in enumerate(mask_vals):
    x = left_w_s + c * tile_w_s + tile_w_s // 2
    y = top_h_s // 2
    draw_centered_text(x, y, f"{mask:.2f}", label_font)

# row headers
for r, score in enumerate(score_vals):
    x = left_w_s // 2
    y = top_h_s + r * tile_h_s + tile_h_s // 2
    draw_centered_text(x, y, f"{score:.2f}", label_font)

# axis title
title_x = left_w_s + (cols * tile_w_s) // 2
title_y = max(2, int(top_h_s * 0.15))
draw_centered_text(title_x, title_y, "mask_threshold", axis_font)

montage.save(out_jpg, quality=85, optimize=True, progressive=True)
print("Saved:", out_jpg, "MB:", os.path.getsize(out_jpg)/1e6)