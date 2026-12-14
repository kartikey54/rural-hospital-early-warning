# Rural hospital early warning

Code for a paper that asks a plain question: can public Medicare cost reports rank rural hospitals by their risk of closing or converting to a Rural Emergency Hospital, and does an open model do better than the variables existing indices already use?

The short answer is no, it does about as well. Total margin alone scores an AUC of 0.715 on test years 2018 to 2024. Our locked logistic model scores 0.812, and a model on approximations of the published Sheps index variables scores 0.835. The same scores also rank REH conversions (0.894). The value here is that every step is open and can be rerun. The paper is in `paper/paper_full.pdf`.

## Reproduce

```
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python code/run_all.py
```

This downloads the raw public data (about 2.3 GB from CMS, the Sheps Center, USDA and the Census Bureau, checked against the hashes in `data/raw/SOURCES.md`), then rebuilds every table, figure and number. It takes roughly 15 to 30 minutes. The headline AUC is in `tables/results.json` and `tables/t2_headline_performance.csv`. Python 3.9 was used.

To build the PDFs, install [tectonic](https://tectonic-typesetting.github.io) and run `python code/09_build_pdfs.py`.

## What is not here

- Raw data files. They are large and belong to their publishers, so the scripts fetch them.
- Hospital-level risk scores. They are not published, to avoid harm to named facilities. Running `run_all.py` regenerates them on your own machine in `watchlist/`. Please read `watchlist/README.md` before using them: they are a statistical ranking, not a judgment about any hospital.

## Layout

- `code/` pipeline, one numbered script per step
- `tables/`, `figures/` outputs from the last run
- `independent_check/` separate recomputation of three headline numbers
- `paper/` PDFs, plus `paper.md`, `paper.tex`, `refs.bib`

## License

Code: MIT. Text, figures and tables: CC BY 4.0. See `LICENSE`.

Author: Kartikey Sharma, independent researcher.
