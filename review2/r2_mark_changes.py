"""Highlighted version of the round-2 manuscript: only the changes relative to the round-1 submission
("Revised Manuscript (Fresh).docx") are marked. Uses the word-level marking of new/code/94_mark_changes.py;
the round-1 historical-number substitutions are disabled (they are already part of the round-1 text), and
paragraphs that are new in this round are highlighted completely.

Output: review2/Revised_Manuscript_R2_highlighted.docx
"""
import difflib
import importlib
import re

import docx
import docx.text.run
from docx.enum.text import WD_COLOR_INDEX

from r2_common import R2

OLD = R2 / "Revised Manuscript (Fresh).docx"
NEW = R2 / "Revised_Manuscript_R2.docx"
OUT = R2 / "Revised_Manuscript_R2_highlighted.docx"

importlib.import_module("95_update_historical").EDITS = []
mark = importlib.import_module("94_mark_changes")


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def remark_words(p, old_text):
    """Re-mark an edited paragraph word by word against its previous version: only inserted or replaced words are
    highlighted (runs are split where needed, their formatting is kept)."""
    import copy
    import difflib
    text = "".join(r.text for r in p.runs)
    tok = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    sm = difflib.SequenceMatcher(None, re.findall(r"\S+", old_text), [text[a:b] for a, b in tok], autojunk=False)
    spans = [(tok[j1][0], tok[j2 - 1][1]) for op, i1, i2, j1, j2 in sm.get_opcodes() if op in ("replace", "insert") and j2 > j1]
    pos = 0
    for r in list(p.runs):
        a, b = pos, pos + len(r.text)
        pos = b
        r.font.highlight_color = None
        cuts = sorted({c for s0, s1 in spans for c in (s0, s1) if a < c < b})
        bounds = [a] + cuts + [b]
        if len(bounds) == 2:
            if any(s0 <= a and b <= s1 for s0, s1 in spans) and a < b:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            continue
        full = r.text
        prev = r._r
        for k in range(len(bounds) - 1):
            lo, hi = bounds[k], bounds[k + 1]
            piece = copy.deepcopy(r._r) if k else r._r
            if k:
                prev.addnext(piece)
                prev = piece
            run = docx.text.run.Run(piece, p)
            run.text = full[lo - a:hi - a]
            run.font.highlight_color = WD_COLOR_INDEX.YELLOW if any(s0 <= lo and hi <= s1 for s0, s1 in spans) else None


def main():
    mark.main(NEW, OLD, NEW, OUT)
    old_list = [norm(p.text) for p in docx.Document(OLD).paragraphs if p.text.strip()]
    old = set(old_list)
    d = docx.Document(OUT)
    full = 0
    for p in d.paragraphs:
        t = norm(p.text)
        if not t or t in old:
            continue
        best = max(old_list, key=lambda o: difflib.SequenceMatcher(None, o[:300], t[:300]).ratio() if o[:40] == t[:40] else 0)
        if best[:40] == t[:40] and difflib.SequenceMatcher(None, best, t, autojunk=False).ratio() >= 0.8:
            remark_words(p, best)          # an edited paragraph: mark only the changed words
            continue
        n = len(p.text)
        hl = sum(len(r.text) for r in p.runs if r.font.highlight_color)
        moved = any(o.endswith(": " + t) or o.endswith(":  " + t) for o in old)   # unchanged text of a run-in label
        heading = n <= 40 and t != "Not applicable." and not moved      # new section heading and subheadings
        if hl / n > 0.4 or heading:
            for r in p.runs:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            full += hl < n
    d.core_properties.author = d.core_properties.last_modified_by = "Md. Ashikur Rahman Khan"
    d.save(OUT)
    print(f"{full} new paragraphs/headings highlighted completely -> {OUT}")


if __name__ == "__main__":
    main()
