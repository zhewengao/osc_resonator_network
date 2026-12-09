"""Write README.md from README_source.md, with every equation typeset as an SVG image in STIX Two Math.

GitHub draws $...$ and ```math equations with the math font of the visitor's browser; without one, as on many Linux
systems, bold, calligraphic and large symbols come out wrong. Images look the same everywhere, in a Times-style font.
Each equation gets a light and a dark image, which GitHub switches with its theme (<picture>); the LaTeX is the alt
text. Edit README_source.md, not README.md, and run from the root of the repository:

    pip install ziamath==0.13
    python assets/equations/make_readme.py
"""
import hashlib
import html
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import ziamath as zm
import ziamath.operators
from ziamath.tex import tex2mml

# a thin space after a comma, as in TeX (ziamath: 0.33 em)
ziamath.operators.operators[(",", "infix")]["rspace"] = "thinmathspace"

MML = "{http://www.w3.org/1998/Math/MathML}"
LARGE = {"∑", "⋂", "⨀"}             # large operators used in the equations
FUNCTIONS = {"arg", "cos", "exp", "sin"}
CAPITAL_GREEK = "Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Upsilon|Phi|Psi|Omega"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE, TARGET = HERE / "README_source.md", ROOT / "README.md"
LINK = "assets/equations"           # path of this folder as seen from README.md

SIZE = 18           # px, math font size: GitHub's text is 16 px, and STIX has a smaller x-height
XHEIGHT = 8.3       # px, x-height of GitHub's text at 16 px: align="absmiddle" puts the middle of an image there
PAD = 1.0           # px of space around each equation
COLORS = {"": "#1f2328", "-dark": "#f0f6fc"}        # GitHub's text colour in the light and in the dark theme

# display equations, then the inline ones ($`...`$ before $...$); code spans are kept as they are
TOKEN = re.compile(r"```math\n(?P<display>.*?)\n```|\$`(?P<inline1>[^`]+)`\$|(?P<code>`[^`\n]*`)|(?<![\\$])\$(?P<inline2>[^$\n]+?)\$",
                   re.S)


def mathml(tex, inline, color):
    """MathML of a LaTeX equation, as ziamath.Latex makes it, with repairs so that it is set as TeX sets it:
    - row spacing after \\\\ is dropped: latex2mathml does not read it and would print "[8pt]";
    - the large operators are marked as such and do not stretch: latex2mathml makes \\bigodot an identifier, which
      would get neither display size nor limits below it, and ziamath stretches a sum inside the cases of the masked
      softmax without end;
    - a function name gets a thin space only next to an ordinary symbol, as arg h but cos(x) and (arg: ziamath pads
      every name with thin spaces on both sides;
    - a bold capital Greek letter is upright, as \\boldsymbol makes it in TeX."""
    tex = re.sub(r"\\\\\[[^]]*\]", r"\\\\", tex)
    tex = re.sub(rf"\\boldsymbol\{{\\({CAPITAL_GREEK})\}}", r"\\mathbf{\\\1}", tex)
    root = ET.fromstring(tex2mml(tex, inline=inline))
    spaces = []                                         # (row, function name, 0 before it or 1 after it)
    for parent in root.iter():
        kids = list(parent)
        for k, el in enumerate(kids):
            text = (el.text or "").strip()
            if el.tag in (MML + "mi", MML + "mo") and text in LARGE:
                el.tag = MML + "mo"
                el.attrib.update(largeop="true", movablelimits="true", stretchy="false")
            elif el.tag == MML + "mi" and text in FUNCTIONS:
                el.tag = MML + "mtext"                  # set without padding
                if k > 0 and kids[k - 1].tag != MML + "mo":
                    spaces.append((parent, el, 0))
                if k + 1 < len(kids) and kids[k + 1].tag != MML + "mo":
                    spaces.append((parent, el, 1))
    for parent, el, after in spaces:
        parent.insert(list(parent).index(el) + after, ET.Element(MML + "mspace", width="0.1667em"))
    root.attrib["mathcolor"] = color
    return root


def typeset(tex, inline):
    """SVG of one equation in each colour. An inline equation is padded so that align="absmiddle" sets its baseline
    on the baseline of the text: the image reaches top px above the baseline and bottom px below it, top - bottom =
    XHEIGHT. Returns {suffix: svg text}."""
    out = {}
    for suffix, color in COLORS.items():
        m = zm.Math(mathml(tex, inline, color), size=SIZE, margin=0)
        svg = m.svgxml()
        box = m.node.bbox                               # y up, baseline at 0
        asc, desc = box.ymax, -box.ymin
        if inline:
            top = max(asc, desc + XHEIGHT) + PAD
            bottom = top - XHEIGHT
        else:
            top, bottom = asc + PAD, desc + PAD
        x0, width, height = box.xmin - PAD, box.xmax - box.xmin + 2 * PAD, top + bottom
        svg.attrib.update(viewBox=f"{x0:.3f} {-top:.3f} {width:.3f} {height:.3f}", width=f"{width:.3f}",
                          height=f"{height:.3f}")
        out[suffix] = ET.tostring(svg, encoding="unicode")
    return out


def picture(tex, inline, made):
    """HTML for one equation; writes its two images on first use."""
    tex = tex.strip()
    name = hashlib.sha1(f"{SIZE} {inline} {tex}".encode()).hexdigest()[:12]
    if name not in made:
        for suffix, svg in typeset(tex, inline).items():
            (HERE / f"{name}{suffix}.svg").write_text(svg, encoding="utf-8")
        made.add(name)
    align = ' align="absmiddle"' if inline else ""
    img = (f'<picture><source media="(prefers-color-scheme: dark)" srcset="{LINK}/{name}-dark.svg">'
           f'<img src="{LINK}/{name}.svg"{align} alt="{html.escape(" ".join(tex.split()))}"></picture>')
    return img if inline else f'<p align="center">{img}</p>'


def main():
    made = set()

    def replace(m):
        if m.group("code"):
            return m.group("code")
        if m.group("display") is not None:
            return picture(m.group("display"), False, made)
        return picture(m.group("inline1") or m.group("inline2"), True, made)

    text = TOKEN.sub(replace, SOURCE.read_text(encoding="utf-8"))
    note = ("<!-- Made by assets/equations/make_readme.py from assets/equations/README_source.md: edit that file "
            "and run the script, not this file. -->\n")
    TARGET.write_text(note + text, encoding="utf-8")
    keep = {f"{n}{s}.svg" for n in made for s in COLORS}
    for old in HERE.glob("*.svg"):                      # images of equations that are gone
        if old.name not in keep:
            old.unlink()
    print(f"{TARGET}: {len(made)} equations, {2 * len(made)} images in {HERE}")


if __name__ == "__main__":
    main()
