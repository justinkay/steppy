"""Compare PNG pixels and rasterized PDF pages without comparing PDF timestamps."""

import argparse
import json
from pathlib import Path

import fitz
import numpy as np
from PIL import Image


def pixels(path, dpi):
    if path.suffix == ".png":
        with Image.open(path) as image:
            yield np.asarray(image.convert("RGBA"))
    else:
        with fitz.open(path) as document:
            for page in document:
                raster = page.get_pixmap(dpi=dpi)
                yield np.frombuffer(raster.samples, np.uint8).reshape(raster.height, raster.width, raster.n)


def compare(reference, rendered, dpi):
    from itertools import zip_longest

    pages = []
    for before, after in zip_longest(pixels(reference, dpi), pixels(rendered, dpi)):
        same_shape = before is not None and after is not None and before.shape == after.shape
        pages.append(dict(
            equal=bool(same_shape and np.array_equal(before, after)),
            reference_shape=list(before.shape) if before is not None else None,
            rendered_shape=list(after.shape) if after is not None else None,
            changed_pixels=int(np.any(before != after, axis=-1).sum()) if same_shape else None,
        ))
    return dict(reference=str(reference), rendered=str(rendered), pages=pages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("rendered", type=Path)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    if args.reference.is_file():
        pairs = [(args.reference, args.rendered)]
    else:
        before = {p.relative_to(args.reference) for p in args.reference.rglob("*") if p.suffix in (".png", ".pdf")}
        after = {p.relative_to(args.rendered) for p in args.rendered.rglob("*") if p.suffix in (".png", ".pdf")}
        if not before or before != after:
            parser.error(f"export file sets differ: missing={sorted(before - after)}, unexpected={sorted(after - before)}")
        pairs = [(args.reference / name, args.rendered / name) for name in sorted(before)]
    results = [compare(before, after, args.dpi) for before, after in pairs]
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(dict(pdf_dpi=args.dpi, files=results), indent=2) + "\n")
    changed = [r["rendered"] for r in results if not all(p["equal"] for p in r["pages"])]
    if changed:
        raise SystemExit("Appearance differs: " + ", ".join(changed))
    print(f"Exact pixel match for {len(results)} exports at PDF resolution {args.dpi} dpi.")


if __name__ == "__main__":
    main()
