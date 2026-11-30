Build:  pdflatex access_revised.tex  (twice).  Response: pdflatex response.tex.  Change log: pdflatex changes.tex
Red notes in the manuscript = items the authors still have to supply (funding, pinned package versions). \showtodosfalse hides them.
analysis/care_analysis.py    exact-vs-asymptotic k grid, noise sensitivity table, cost-model proposition check (NumPy only)
analysis/repo_checks.py      checks computed from the CARE-QSearch repository: python3 repo_checks.py /path/to/CARE-QSearch
fig_block / fig_sched        TikZ standalone sources (compiled separately because TikZ clashes with ieeeaccess.cls)

Second round (comments list): analysis/fuse95_independence_run.py compares CARE-Fuse-95 planned with the joint estimate vs the independence product.
Usage: python3 fuse95_independence_run.py REPO_DIR DATASET [CSV]  (omit CSV to use the original dataset files). Bundled outputs were produced on a public CSV copy of Cleveland.
