"""Recolor the existing Figure S5 PDF, preserving bars, labels and statistics.

The original plotting source was not located in the current repositories. This
standalone, idempotent vector-palette update uses the saved PDF as its source;
it neither reconstructs participant counts nor changes any plotted values.
Requires PyMuPDF. Run from any directory; --input / --output are optional.
"""
from pathlib import Path
import argparse
import re
import pymupdf as fitz

PROFILE_COLOR_MAP = {
    '#A9BCD0': '#D9E1E8', '#1D4E89': '#486981',  # gender
    '#F3C99B': '#F7E9D9', '#C96A2C': '#C68E54',  # economic status
    '#A8D5BA': '#DBECE2', '#3D8A57': '#569571',  # age
    '#CFB6DE': '#E6E1EC', '#7955A3': '#8A8098',  # participant type
}
_NUMBER = r'[+-]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][+-]?\d+)?'
_RGB = re.compile(r'(?<![\w./])('+_NUMBER+r')\s+('+_NUMBER+r')\s+('+_NUMBER+r')\s+(rg|RG)\b')

def recolor_pdf(input_path: Path, output_path: Path) -> int:
    doc = fitz.open(input_path)
    before = [page.get_text() for page in doc]
    def rgb(color):
        return tuple(int(color[i:i+2], 16)/255 for i in (1, 3, 5))
    rules = [(rgb(old), rgb(new)) for old, new in PROFILE_COLOR_MAP.items()]
    changed = 0
    def paint(match):
        nonlocal changed
        value = tuple(float(match[i]) for i in (1, 2, 3))
        for old, new in rules:
            if max(abs(x-y) for x, y in zip(value, old)) < 3e-6:
                changed += 1
                return ' '.join(f'{v:.10f}' for v in new)+' '+match[4]
        return match[0]
    for xref in range(1, doc.xref_length()):
        if not doc.xref_is_stream(xref) or doc.xref_get_key(xref, 'Subtype')[1] == '/Image':
            continue
        original = doc.xref_stream(xref).decode('latin1')
        updated = _RGB.sub(paint, original)
        assert _RGB.sub('<COLOR>', updated) == _RGB.sub('<COLOR>', original)
        if updated != original:
            doc.update_stream(xref, updated.encode('latin1'))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.stem+'.palette-tmp.pdf')
    doc.save(temporary, deflate=True)
    check = fitz.open(temporary)
    assert [page.get_text() for page in check] == before
    check.close()
    doc.close()
    temporary.replace(output_path)
    return changed

if __name__ == '__main__':
    default = Path(__file__).resolve().parents[1]/'figs/participant_profile_composition.pdf'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=default)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print('Changed color operators:', recolor_pdf(args.input, args.output or args.input))
