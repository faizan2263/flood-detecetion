"""Build the SAGE technical report: Markdown -> LaTeX -> PDF (pdflatex), plus an editable DOCX.

    python3 report/tools/build_report.py

Figure / table numbers are assigned here in order of appearance (global numbering, matching LaTeX with
\\counterwithout), so that "Figure {{fig:x}}" references work in both the PDF and the DOCX.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

REP = Path(__file__).resolve().parents[1]
BUILD = REP / "build"
SRC = REP / "SAGE_Technical_Report.md"
OUT_PDF = REP / "SAGE_Technical_Report.pdf"
OUT_DOCX = REP / "SAGE_Technical_Report.docx"

HEADER = r"""
\usepackage{float}
\usepackage{etoolbox}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{chngcntr}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage{xcolor}
\makeatletter\def\fps@figure{H}\makeatother
\counterwithout{figure}{chapter}
\counterwithout{table}{chapter}
\titleformat{\chapter}[display]{\bfseries\Huge\color[HTML]{1F3B5C}}{\large\scshape Chapter \thechapter}{4pt}{}
\titlespacing*{\chapter}{0pt}{-20pt}{18pt}
\titleformat{\section}{\bfseries\Large\color[HTML]{1F3B5C}}{\thesection}{0.6em}{}
\titleformat{\subsection}{\bfseries\large}{\thesubsection}{0.6em}{}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\color{gray}SAGE / FloodSafe -- Technical Implementation Report}
\fancyhead[R]{\small\color{gray}\nouppercase{\leftmark}}
\fancyfoot[C]{\thepage}
\renewcommand{\headrulewidth}{0.3pt}
\setlength{\headheight}{15pt}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\thepage}\renewcommand{\headrulewidth}{0pt}}
\AtBeginEnvironment{longtable}{\footnotesize}
\lstset{basicstyle=\ttfamily\scriptsize,breaklines=true,breakatwhitespace=false,frame=single,
  rulecolor=\color{gray!45},backgroundcolor=\color{gray!6},columns=fullflexible,keepspaces=true,
  showstringspaces=false,xleftmargin=3pt,xrightmargin=3pt,aboveskip=6pt,belowskip=8pt,
  postbreak=\mbox{\textcolor{gray}{$\hookrightarrow$}\space},
  keywordstyle=\color[HTML]{1F3B5C}\bfseries,commentstyle=\color[HTML]{6A737D},stringstyle=\color[HTML]{8A3B12}}
\setlength{\parskip}{4pt}
\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.15}
\AtBeginDocument{\hypersetup{bookmarksnumbered=true,pdfauthor={Mujeeb U Rehman, M. Abdullah Khan Mahsud, Faizan Ali},
  pdftitle={SAGE / FloodSafe: Technical Implementation Report}}}
"""

COVER = r"""
\begin{titlepage}
\centering
\vspace*{1.2cm}
{\large Ghulam Ishaq Khan Institute of Engineering Sciences and Technology (GIKI)\par}
{\normalsize Faculty of Computer Science and Engineering -- BS Cyber Security (2023--2027)\par}
\vspace{2.2cm}
{\color[HTML]{1F3B5C}\rule{\linewidth}{1pt}\par}
\vspace{0.4cm}
{\Huge\bfseries\color[HTML]{1F3B5C} SAGE / FloodSafe\par}
\vspace{0.3cm}
{\LARGE Secure AI-based Guardian for Edge flood monitoring\par}
\vspace{0.5cm}
{\Large Technical Implementation Report\par}
\vspace{0.2cm}
{\normalsize Dataset construction, flood / non-flood classifier training, evaluation,\\ ONNX export and INT8 quantisation\par}
\vspace{0.4cm}
{\color[HTML]{1F3B5C}\rule{\linewidth}{1pt}\par}
\vspace{2cm}
{\large\bfseries Project team\par}
\vspace{0.2cm}
\begin{tabular}{ll}
Mujeeb U Rehman & 2023558\\
M. Abdullah Khan Mahsud & 2023346\\
Faizan Ali & 2023192\\
\end{tabular}
\vspace{1cm}

{\large\bfseries Supervisor\par} Dr. Muhammad Salman\par
\vspace{0.3cm}
{\large\bfseries Co-Supervisor\par} Dr. Muhammad Salman Saeed\par
\vfill
{\normalsize Report date: 6 December 2026 \quad|\quad Covers work from 26 November to 6 December 2026\par}
\vspace{0.3cm}
{\small Prepared from the project files, logs and session records on the project GPU computer.\\
Results marked ``Not done'' or ``Not verified'' are stated as such; no evidence has been fabricated.\par}
\end{titlepage}
\pagenumbering{roman}
\tableofcontents
\clearpage
\listoffigures
\clearpage
\listoftables
\clearpage
\pagenumbering{arabic}
"""


def preprocess(text):
    body = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)          # YAML front matter (cover is custom)
    figs, tbls = {}, {}
    for m in re.finditer(r"\{#(fig|tbl):([\w-]+)", body):
        d = figs if m.group(1) == "fig" else tbls
        if m.group(2) in d:
            sys.exit(f"duplicate id {m.group(0)}")
        d[m.group(2)] = len(d) + 1

    def ref(m):
        d = figs if m.group(1) == "fig" else tbls
        if m.group(2) not in d:
            sys.exit(f"unknown reference {m.group(0)}")
        return str(d[m.group(2)])
    body = re.sub(r"\{\{(fig|tbl):([\w-]+)\}\}", ref, body)
    body = re.sub(r"\s*\{#tbl:[\w-]+\}", "", body)                      # numbering handled here
    body = re.sub(r"EVIDENCE:([\w.]+)", lambda m: (REP / "evidence" / m.group(1)).read_text().rstrip(), body)
    if re.search(r"\{\{|\}\}", body):
        sys.exit("unresolved {{...}} left in document")
    return body, figs, tbls


def run(cmd, **kw):
    r = subprocess.run(cmd, cwd=BUILD, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(r.stdout[-4000:], r.stderr[-4000:])
        sys.exit(f"failed: {' '.join(map(str, cmd))}")
    return r


def main():
    BUILD.mkdir(exist_ok=True)
    body, figs, tbls = preprocess(SRC.read_text())
    print(f"{len(figs)} figures, {len(tbls)} tables")
    (BUILD / "report.md").write_text(body)
    (BUILD / "header.tex").write_text(HEADER)
    (BUILD / "cover.tex").write_text(COVER)
    if (BUILD / "figures").is_symlink() or (BUILD / "figures").exists():
        (BUILD / "figures").unlink()
    (BUILD / "figures").symlink_to(REP / "figures")

    # ---- PDF via LaTeX
    run(["pandoc", "report.md", "-f", "markdown-implicit_figures+implicit_figures", "-o", "report.tex", "--standalone",
         "--top-level-division=chapter", "--listings", "--columns=78",
         "-H", "header.tex", "-B", "cover.tex",
         "-V", "documentclass=report", "-V", "papersize=a4", "-V", "fontsize=11pt",
         "-V", "geometry:margin=2.4cm", "-V", "geometry:headsep=0.6cm",
         "-V", "colorlinks=true", "-V", "linkcolor=[HTML]{1F3B5C}", "-V", "urlcolor=[HTML]{1F5FA6}",
         "-V", "toccolor=black", "-V", "lang=en-GB", "-V", "fontfamily=lmodern",
         "-M", "title=SAGE / FloodSafe: Technical Implementation Report"])
    tex = (BUILD / "report.tex").read_text()
    tex = tex.replace(r"\maketitle", "")                                  # custom cover instead
    (BUILD / "report.tex").write_text(tex)
    for _ in range(3):                                                    # TOC, LoF, LoT, page refs
        r = run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"])
    log = (BUILD / "report.log").read_text(errors="replace")
    over = re.findall(r"Overfull \\hbox \((\d+\.\d+)pt too wide\)", log)
    big = [float(x) for x in over if float(x) > 10]
    print(f"overfull boxes: {len(over)} (>{10}pt: {len(big)}, max {max(map(float, over), default=0):.1f}pt)")
    for w in ("undefined", "Missing character", "multiply defined"):
        if re.search(w, log):
            print("LaTeX warning:", w)
    shutil.copy(BUILD / "report.pdf", OUT_PDF)
    print("wrote", OUT_PDF)

    # ---- editable DOCX
    docx_md = "---\ntitle: \"SAGE / FloodSafe: Technical Implementation Report\"\n" \
              "subtitle: \"Secure AI-based Guardian for Edge flood monitoring\"\n" \
              "author: \"Mujeeb U Rehman, M. Abdullah Khan Mahsud, Faizan Ali\"\ndate: \"6 December 2026\"\n---\n\n"
    num = {"fig": figs, "tbl": tbls}
    body_docx = body
    # number table captions explicitly for Word ("Table N: ...")
    k = [0]

    def tcap(m):
        k[0] += 1
        return f"Table: Table {k[0]}: {m.group(1)}"
    body_docx = re.sub(r"^Table: (.*)$", tcap, body_docx, flags=re.M)
    f = [0]

    def fcap(m):
        f[0] += 1
        return f"![Figure {f[0]}: {m.group(1)}]({m.group(2)})"
    body_docx = re.sub(r"!\[(.*?)\]\((figures/[^)]+)\)", fcap, body_docx)
    (BUILD / "report_docx.md").write_text(docx_md + body_docx)
    run(["pandoc", "report_docx.md", "-o", str(OUT_DOCX), "--toc", "--toc-depth=2", "--number-sections",
         "--resource-path", str(REP)])
    print("wrote", OUT_DOCX)
    del num


if __name__ == "__main__":
    main()
