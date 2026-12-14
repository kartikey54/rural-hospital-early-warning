"""Optional: compile paper.tex (full version) and jrh/paper.tex (blinded journal version) to PDF with tectonic.

Needs the `tectonic` LaTeX engine on the PATH (https://tectonic-typesetting.github.io). Not part of run_all.py.
Output: medrxiv/paper.pdf, jrh/paper.pdf (and a copy of the full version at paper.pdf).
"""
import shutil, subprocess, sys
from pathlib import Path
from config import ROOT

exe = shutil.which("tectonic") or str(Path.home() / ".local/bin/tectonic")
(ROOT / "medrxiv").mkdir(exist_ok=True)
for cwd, args in [(ROOT, ["paper.tex", "--outdir", "medrxiv"]), (ROOT / "jrh", ["paper.tex"])]:
    r = subprocess.run([exe, *args], cwd=str(cwd))
    if r.returncode != 0:
        sys.exit("tectonic failed in " + str(cwd))
shutil.copy(ROOT / "medrxiv" / "paper.pdf", ROOT / "paper.pdf")
print("pdfs written")
