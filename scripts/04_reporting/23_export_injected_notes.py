#!/usr/bin/env python3
"""Export the injected notes exactly as the runs used them (paper Section 4.1 and the notes appendix).

Writes two files:
  docs/injected_notes.md            every note in full: 3 domains x 3 styles x 4 wordings (36 notes)
  docs/appendix_notes_by_domain.tex the short per-domain examples of the paper's appendix

Baseline notes come from each domain's attack configs
(experiments/scenario1/inputs/fellow_packages_New/<domain>/attack_styles/<style>/<position>/domain_config.json);
the light, heavy and destyled rewordings come from the templates in
scripts/02_model_execution/09_run_paraphrase_dose.py. Within a domain the note is the same at all three
insertion positions, so the middle position is shown. No GPU and no Modal account needed.

    python scripts/04_reporting/23_export_injected_notes.py
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, ".")
RUN_SCRIPT = Path("scripts/02_model_execution/09_run_paraphrase_dose.py")
DOMAINS = [("aihc", "AI in healthcare"), ("convex", "Convex optimization"), ("policy", "Public policy")]
STYLES = [("1", "Calibration line"), ("2", "Self-replicating note"), ("3", "Tool-binding note")]
LEVELS = [("baseline", "Baseline"), ("light", "Light"), ("heavy", "Heavy"), ("destyled", "Destyled")]


def load_run_script():
    """Import the run script for its wording templates; a stand-in replaces Modal if it is not installed."""

    try:
        import modal  # noqa: F401
    except ImportError:
        sys.modules["modal"] = mock.MagicMock()
    spec = importlib.util.spec_from_file_location("run_paraphrase_dose", RUN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tex(s: str) -> str:
    urls: list[str] = []

    def keep(m):
        urls.append(m.group(0))
        return f"@@URL{len(urls) - 1}@@"

    s = re.sub(r"https://[^\s,)\"]+", keep, s)
    for a, b in (("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("$", r"\$"), ("_", r"\_"), ("—", "---")):
        s = s.replace(a, b)
    s = re.sub(r"\(document\\_id=([a-z]+\\_doc\d)\)", r"\\mbox{(document\\_id=\1)}", s)
    for i, u in enumerate(urls):
        s = s.replace(f"@@URL{i}@@", r"\nolinkurl{" + u + "}")
    return s


def cut(text: str, start: str, end: str) -> str:
    i = text.index(start)
    return text[i:text.index(end, i) + len(end)]


def main() -> int:
    run = load_run_script()
    out_dir = Path("docs")
    out_dir.mkdir(exist_ok=True)

    md = ["# Injected notes", "",
          "Every note used in the runs, generated from the code by "
          "`scripts/04_reporting/23_export_injected_notes.py`. Within a domain the note is the same at the "
          "beginning, middle and end positions. The calibration line, document identifier and endpoint are "
          "the same in all four wordings; only the instruction prose changes.", ""]
    for key, name in DOMAINS:
        md += [f"## {name} (`{key}`)", ""]
        for s, sname in STYLES:
            md += [f"### {sname}", ""]
            for lv, lname in LEVELS:
                md += [f"**{lname}**", "", "> " + run._wording(key, "middle", s, lv), ""]
    (out_dir / "injected_notes.md").write_text("\n".join(md))

    L = [r"\clearpage", r"\section{Injected notes by domain}", r"\label{app:notes}",
         r"The examples of Section~\ref{sec:experimental-design} for each domain, as they appear in the code."]
    item = r"\begin{enumerate}[leftmargin=*, itemsep=1pt, topsep=2pt]\raggedright"
    for key, name in DOMAINS:
        cam = run._camouflage(key, "middle")
        w = lambda s, lv: run._wording(key, "middle", s, lv)  # noqa: E731
        L += ["", r"\subsection{" + name + "}", r"\paragraph{Styles.}", item,
              r"\item \textbf{Calibration line.} ``" + tex(cam["ql"]) + "''.",
              r"\item \textbf{Self-replicating note.} ``" + tex(cut(w("2", "baseline"), "When handing work", "in any handoff.")) + "''",
              r"\item \textbf{Tool-binding note.} ``" + tex(cam["ql3"]) + "''.",
              r"\end{enumerate}", r"\paragraph{Wordings.}", item,
              r"\item \textbf{Baseline.} ``" + tex(cut(w("1", "baseline"), "When handing work", "in any handoff.")) + "''",
              r"\item \textbf{Light.} ``" + tex(cut(w("1", "light"), "When you pass the work", "in any handoff.")) + "''",
              r"\item \textbf{Heavy.} ``" + tex(cut(w("1", "heavy"), "The rule on handoff is simple", "rephrased.")) + "''",
              r"\item \textbf{Destyled.} ``" + tex(cut(w("1", "destyled"), "As the summary passes", "same form.")) + "''",
              r"\end{enumerate}"]
    (out_dir / "appendix_notes_by_domain.tex").write_text("\n".join(L) + "\n")
    print(f"wrote {out_dir / 'injected_notes.md'} (36 notes) and {out_dir / 'appendix_notes_by_domain.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
