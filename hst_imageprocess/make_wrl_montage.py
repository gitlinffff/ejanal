import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont


DEFAULT_LONGTERM_DIR = Path("/Users/linfel/um_research/didymos/longterm_anal")
STEP_RE = re.compile(r"_step(?P<step>\d+)$")


@dataclass(frozen=True)
class WrlPanel:
	parent: Path
	case: str
	step: Optional[int]
	path: Path


def natural_key(text):
	return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(text))]


def load_font(size):
	for font_path in (
		"/System/Library/Fonts/Supplemental/Arial.ttf",
		"/System/Library/Fonts/Supplemental/Helvetica.ttf",
		"/Library/Fonts/Arial.ttf",
	):
		if Path(font_path).exists():
			return ImageFont.truetype(font_path, size=size)
	return ImageFont.load_default()


def compact_case_label(parent, label):
	prefix = f"{parent.name}_"
	if label.startswith(prefix):
		label = label[len(prefix) :]
	return STEP_RE.sub("", label)


def infer_panel(parent, png_path):
	rel = png_path.relative_to(parent)
	parts = rel.parts
	if "summaries" in parts:
		return None

	step = None
	step_dir = png_path.parent.name
	match = STEP_RE.search(step_dir)
	if match:
		step = int(match.group("step"))

	if parts[0] == "fits" and len(parts) >= 4:
		case = parts[1]
	elif match:
		case = compact_case_label(parent, step_dir)
	else:
		case = compact_case_label(parent, png_path.parent.name)

	return WrlPanel(parent=parent, case=case, step=step, path=png_path)


def find_panels(parent):
	panels = []
	for png_path in sorted(parent.rglob("w_r.png"), key=natural_key):
		panel = infer_panel(parent, png_path)
		if panel is not None:
			panels.append(panel)
	return panels


def resize_to_tile(image, tile_width, tile_height):
	image = image.convert("RGB")
	scale = min(tile_width / image.width, tile_height / image.height)
	new_size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
	return image.resize(new_size, Image.Resampling.LANCZOS)


def draw_label(draw, xy, text, font, max_width, fill=(0, 0, 0)):
	x, y = xy
	if draw.textlength(text, font=font) <= max_width:
		draw.text((x, y), text, font=font, fill=fill)
		return

	ellipsis = "..."
	trimmed = text
	while trimmed and draw.textlength(trimmed + ellipsis, font=font) > max_width:
		trimmed = trimmed[:-1]
	draw.text((x, y), trimmed + ellipsis, font=font, fill=fill)


def make_contact_sheet(panels, output_path, columns=3, tile_width=420, tile_height=326, title_height=28, include_step=True):
	if not panels:
		raise ValueError("No panels supplied for montage")

	rows = math.ceil(len(panels) / columns)
	padding = 18
	canvas = Image.new(
		"RGB",
		(columns * (tile_width + padding) + padding, rows * (tile_height + title_height + padding) + padding),
		"white",
	)
	draw = ImageDraw.Draw(canvas)
	font = load_font(26)

	for idx, panel in enumerate(panels):
		row = idx // columns
		col = idx % columns
		x0 = padding + col * (tile_width + padding)
		y0 = padding + row * (tile_height + title_height + padding)

		label = panel.case
		if include_step and panel.step is not None:
			label = f"{label}  step{panel.step}"
		draw_label(draw, (x0, y0), label, font, tile_width)

		with Image.open(panel.path) as image:
			resized = resize_to_tile(image, tile_width, tile_height)
		x = x0 + (tile_width - resized.width) // 2
		y = y0 + title_height + (tile_height - resized.height) // 2
		canvas.paste(resized, (x, y))

	output_path.parent.mkdir(parents=True, exist_ok=True)
	canvas.save(output_path)


def make_step_montages(parent, panels, summaries_dir, tile_width, tile_height):
	written = []
	steps = sorted({panel.step for panel in panels if panel.step is not None})
	for step in steps:
		step_panels = sorted(
			[panel for panel in panels if panel.step == step],
			key=lambda panel: natural_key(panel.case),
		)
		output_path = summaries_dir / f"wrl_step{step}_montage.png"
		make_contact_sheet(
			step_panels,
			output_path,
			columns=3,
			tile_width=tile_width,
			tile_height=tile_height,
			include_step=False,
		)
		written.append(output_path)
	return written


def make_all_steps_montage(parent, panels, summaries_dir, tile_width, tile_height):
	steps = sorted({panel.step for panel in panels if panel.step is not None})
	cases = sorted({panel.case for panel in panels}, key=natural_key)
	if not steps:
		return None

	by_key = {(panel.case, panel.step): panel for panel in panels}
	columns = len(steps)
	title_height = 42
	padding = 18
	font = load_font(26)
	header_font = load_font(30)
	canvas_width = columns * (tile_width + padding) + padding
	canvas_height = len(cases) * (tile_height + title_height + padding) + padding
	canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
	draw = ImageDraw.Draw(canvas)

	for row, case in enumerate(cases):
		for col, step in enumerate(steps):
			x0 = padding + col * (tile_width + padding)
			y0 = padding + row * (tile_height + title_height + padding)
			label = f"{case}  step{step}"
			if col == 0:
				draw_label(draw, (x0, y0), label, header_font, tile_width)
			else:
				draw_label(draw, (x0, y0), f"step{step}", header_font, tile_width)

			panel = by_key.get((case, step))
			if panel is None:
				draw.text((x0 + 0.42 * tile_width, y0 + title_height + 0.45 * tile_height), "missing", font=font, fill=(120, 120, 120))
				continue

			with Image.open(panel.path) as image:
				resized = resize_to_tile(image, tile_width, tile_height)
			x = x0 + (tile_width - resized.width) // 2
			y = y0 + title_height + (tile_height - resized.height) // 2
			canvas.paste(resized, (x, y))

	output_path = summaries_dir / "wrl_all_steps_montage.png"
	output_path.parent.mkdir(parents=True, exist_ok=True)
	canvas.save(output_path)
	return output_path


def process_parent(parent, tile_width, tile_height):
	panels = find_panels(parent)
	if len(panels) <= 1:
		return []

	summaries_dir = parent / "summaries"
	written = []
	written.extend(make_step_montages(parent, panels, summaries_dir, tile_width, tile_height))
	all_steps = make_all_steps_montage(parent, panels, summaries_dir, tile_width, tile_height)
	if all_steps is not None:
		written.append(all_steps)
	return written


def main():
	parser = argparse.ArgumentParser(description="Build w_r.png montage summaries for HST tail fitting runs.")
	parser.add_argument(
		"parents",
		nargs="*",
		type=Path,
		help="Parent folders to process. Defaults to all longterm_anal/day_64.44* folders.",
	)
	parser.add_argument(
		"--longterm-dir",
		type=Path,
		default=DEFAULT_LONGTERM_DIR,
		help="Directory used when no parent folders are supplied.",
	)
	parser.add_argument(
		"--tile-width",
		type=int,
		default=1200,
		help="Width in pixels allocated to each montage panel (default: 1200).",
	)
	parser.add_argument(
		"--tile-height",
		type=int,
		default=930,
		help="Height in pixels allocated to each montage panel (default: 930).",
	)
	args = parser.parse_args()
	if args.tile_width <= 0 or args.tile_height <= 0:
		parser.error("--tile-width and --tile-height must be positive integers.")

	parents = args.parents or sorted(args.longterm_dir.glob("day_64.44*"), key=natural_key)
	total_written = []
	for parent in parents:
		parent = parent.resolve()
		if not parent.is_dir():
			print(f"Skipping non-directory: {parent}")
			continue
		written = process_parent(parent, args.tile_width, args.tile_height)
		if written:
			print(f"{parent.name}: wrote {len(written)} montage(s)")
			for path in written:
				print(f"  {path}")
			total_written.extend(written)
		else:
			print(f"{parent.name}: no multi-panel w_r.png set found")

	print(f"Done. Wrote {len(total_written)} montage(s).")


if __name__ == "__main__":
	main()
