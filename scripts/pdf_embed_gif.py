"""Put an animated GIF over an image of a PDF page (animation plays in Adobe Acrobat only).

PDF has no animated-image type. This writes a copy of the PDF where each GIF frame is drawn at the
given rectangle in its own optional-content layer (OCG); a document-level JavaScript cycles the
layers with the GIF's frame durations. Adobe Acrobat / Reader (JavaScript on) plays it; other
viewers (browsers, macOS Preview) show only the first frame, i.e. a static image. The text and
the rest of the page are untouched: the frames are drawn on top with their white made
transparent (so text running into the image margin stays visible), and the covered image
(``--image-xref``) is made transparent so it does not show through.

    uv run --with pymupdf python scripts/pdf_embed_gif.py report.pdf report_anime.pdf \\
        outputs/analysis_picross/gif/test_hard_0.gif --page 0 --image-xref 6
    # sharper: lossless high-dpi PNG frames from animate_picross.py --png-dpi 300
    uv run --with pymupdf python scripts/pdf_embed_gif.py report.pdf report_anime.pdf \\
        outputs/analysis_picross/gif/test_hard_0_frames --page 0 --image-xref 6
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageSequence

JS = """
var gifFrames = [], gifDelays = [%(delays)s], gifCur = 0, gifTimer = null;
function gifStep() {
  if (gifFrames.length === 0) {
    var all = this.getOCGs(%(page)d) || [];
    for (var i = 0; i < all.length; i++)
      if (all[i].name.indexOf("%(prefix)s") === 0) gifFrames.push(all[i]);
    gifFrames.sort(function (a, b) { return a.name < b.name ? -1 : 1; });
    if (gifFrames.length === 0) return;
  }
  gifFrames[gifCur].state = false;
  gifCur = (gifCur + 1) %% gifFrames.length;
  gifFrames[gifCur].state = true;
  gifTimer = app.setTimeOut("gifStep()", gifDelays[gifCur]);
}
gifTimer = app.setTimeOut("gifStep()", gifDelays[0]);
"""


def _png_white_transparent(img: Image.Image) -> bytes:
    """RGBA PNG bytes with (near-)white pixels transparent, so page text under the image shows."""
    rgba = np.array(img.convert("RGBA"))
    white = (rgba[..., :3] >= 250).all(-1)
    rgba[white, 3] = 0
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def load_frames(path: Path):
    """Frames (PNG bytes) and durations (ms) from a GIF, or from a directory of PNG frames
    (sorted by name) with a ``durations.json`` list, as ``animate_picross --png-dpi`` writes."""
    if path.is_dir():
        files = sorted(path.glob("*.png"))
        delays = json.loads((path / "durations.json").read_text())
        if len(delays) != len(files):
            raise SystemExit(f"{len(files)} PNG frames but {len(delays)} durations")
        frames = [_png_white_transparent(Image.open(f)) for f in files]
        return frames, delays, Image.open(files[0]).size
    im = Image.open(path)
    frames, delays = [], []
    for frame in ImageSequence.Iterator(im):
        frames.append(_png_white_transparent(frame))
        delays.append(int(frame.info.get("duration", im.info.get("duration", 500))) or 100)
    return frames, delays, im.size


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("pdf", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("gif", type=Path, help="a GIF, or a directory of PNG frames + durations.json")
    p.add_argument("--page", type=int, default=0, help="0-based page index")
    p.add_argument("--image-xref", type=int, default=None, help="image to cover (its bbox)")
    p.add_argument("--rect", type=float, nargs=4, default=None, help="x0 y0 x1 y1 in points")
    p.add_argument("--prefix", default="gif_frame_")
    a = p.parse_args()
    if a.out.resolve() == a.pdf.resolve():
        raise SystemExit("write to a new file; the input PDF is kept unchanged")

    doc = fitz.open(a.pdf)
    page = doc[a.page]
    if a.rect:
        rect = fitz.Rect(*a.rect)
    else:
        boxes = [i["bbox"] for i in page.get_image_info(xrefs=True) if i["xref"] == a.image_xref]
        if not boxes:
            raise SystemExit(f"image xref {a.image_xref} not found on page {a.page}")
        rect = fitz.Rect(boxes[0])
    if doc.xref_get_key(doc.pdf_catalog(), "Names")[0] != "null":
        raise SystemExit("the PDF already has a /Names tree; not handled by this script")

    frames, delays, size = load_frames(a.gif)
    # Frames go on top of the page (under it, the page's own white background would hide them)
    # with their white made transparent, so page text running into the image margin stays
    # visible; the original image is made transparent, otherwise it would show through.
    for i, png in enumerate(frames):
        ocg = doc.add_ocg(f"{a.prefix}{i:03d}", on=(i == 0))
        page.insert_image(rect, stream=png, oc=ocg, keep_proportion=False)
    if a.image_xref is not None:
        buf = io.BytesIO()
        Image.new("RGBA", size, (255, 255, 255, 0)).save(buf, format="PNG")
        page.replace_image(a.image_xref, stream=buf.getvalue())

    js = JS % {"delays": ", ".join(map(str, delays)), "page": a.page, "prefix": a.prefix}
    stream = doc.get_new_xref()
    doc.update_object(stream, "<<>>")
    doc.update_stream(stream, js.encode())
    action = doc.get_new_xref()
    doc.update_object(action, f"<< /S /JavaScript /JS {stream} 0 R >>")
    doc.xref_set_key(doc.pdf_catalog(), "Names",
                     f"<< /JavaScript << /Names [(gif_animation) {action} 0 R] >> >>")
    doc.save(a.out, garbage=0, deflate=True)
    print(f"{a.out}: {len(frames)} frames over {rect} on page {a.page + 1}, "
          f"total {sum(delays) / 1000:.1f} s per loop")


if __name__ == "__main__":
    main()
