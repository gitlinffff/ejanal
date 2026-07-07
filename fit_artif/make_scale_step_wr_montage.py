import argparse
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def natural_key(text):
	return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(text))]


def numeric_suffix_key(path):
	match = re.search(r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))$", path.name)
	return (0, float(match.group(1))) if match else (1, natural_key(path.name))


def load_font(size):
	for path in (
		"/System/Library/Fonts/Supplemental/Arial.ttf",
		"/System/Library/Fonts/Supplemental/Helvetica.ttf",
		"/Library/Fonts/Arial.ttf",
	):
		if Path(path).exists():
			return ImageFont.truetype(path, size=size)
	return ImageFont.load_default()


def find_roi_dirs(root):
	"""Accept either a fits root containing ROI folders, or one ROI folder directly."""
	if list(root.glob("artif_scale*/day_*_step*/w_r.png")):
		return [root]
	return sorted(
		[path for path in root.iterdir() if path.is_dir() and list(path.glob("artif_scale*/day_*_step*/w_r.png"))],
		key=lambda path: natural_key(path.name),
	)


def resize_to_fit(image, width, height):
	image = image.convert("RGB")
	scale = min(width / image.width, height / image.height)
	size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
	return image.resize(size, Image.Resampling.LANCZOS)


def make_montage(roi_dir, steps, output_name, tile_width, tile_height, scale_glob="artif_scale*"):
	if isinstance(scale_glob, (str, Path)):
		scale_dirs = sorted(
			[path for path in roi_dir.glob(str(scale_glob)) if path.is_dir()],
			key=numeric_suffix_key,
		)
	else:
		scale_dirs = []
		for pattern in scale_glob:
			scale_dirs.extend(path for path in roi_dir.glob(str(pattern)) if path.is_dir())
	if not scale_dirs:
		raise FileNotFoundError(f"No folders matching {scale_glob!r} found under {roi_dir}")

	padding = 28
	label_height = 48
	font = load_font(22)
	missing_font = load_font(18)
	canvas_width = len(steps) * (tile_width + padding) + padding
	canvas_height = len(scale_dirs) * (tile_height + label_height + padding) + padding
	canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
	draw = ImageDraw.Draw(canvas)

	for row, scale_dir in enumerate(scale_dirs):
		for col, step in enumerate(steps):
			x0 = padding + col * (tile_width + padding)
			y0 = padding + row * (tile_height + label_height + padding)
			label = f"{scale_dir.name}  step{step}" if col == 0 else f"step{step}"
			draw.text((x0, y0), label, font=font, fill=(0, 0, 0))

			matches = sorted(scale_dir.glob(f"day_*_step{step}/w_r.png"), key=lambda path: natural_key(path.as_posix()))
			if not matches:
				draw.text(
					(x0 + tile_width * 0.42, y0 + label_height + tile_height * 0.45),
					"missing",
					font=missing_font,
					fill=(120, 120, 120),
				)
				continue

			with Image.open(matches[0]) as image:
				resized = resize_to_fit(image, tile_width, tile_height)
			x = x0 + (tile_width - resized.width) // 2
			y = y0 + label_height + (tile_height - resized.height) // 2
			canvas.paste(resized, (x, y))

	output_dir = roi_dir / "summaries"
	output_dir.mkdir(parents=True, exist_ok=True)
	output_path = output_dir / output_name
	canvas.save(output_path)
	return output_path


def main():
	parser = argparse.ArgumentParser(
		description="Create scale-by-step montage(s) from artif_scale*/day_*_step*/w_r.png."
	)
	parser.add_argument(
		"root",
		type=Path,
		help="Either the fits root containing ROI folders, or one ROI folder such as auto_mask.",
	)
	parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8], help="Step columns to include.")
	parser.add_argument("--output-name", default="wr_scale_by_step_montage.png")
	parser.add_argument("--tile-width", type=int, default=720)
	parser.add_argument("--tile-height", type=int, default=560)
	args = parser.parse_args()

	roi_dirs = find_roi_dirs(args.root.expanduser().resolve())
	if not roi_dirs:
		raise FileNotFoundError(f"No ROI folders with artif_scale*/day_*_step*/w_r.png found under {args.root}")

	for roi_dir in roi_dirs:
		output_path = make_montage(
			roi_dir=roi_dir,
			steps=args.steps,
			output_name=args.output_name,
			tile_width=args.tile_width,
			tile_height=args.tile_height,
		)
		print(output_path)


if __name__ == "__main__":
	main()
"""
python make_scale_step_wr_montage.py FITS_OR_ROI_FOLDER \
  --steps 1 2 4 8 \
  --tile-width 1200 \
  --tile-height 930 \
  --output-name wr_scale_by_step_montage.png
"""
