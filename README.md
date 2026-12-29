# OvaLLM

I'm a sophomore at UC Berkeley (data science, neuroscience, public health).
OvaLLM is my attempt to make ovarian cancer genomics data easier to explore
and summarize without losing track of where the numbers came from.

Right now it works with one cohort: the TCGA ovarian serous
cystadenocarcinoma data (PanCancer Atlas), pulled from the public
cBioPortal API. 585 patients, 398 sequenced. TP53 is mutated in 93.7% of
sequenced samples, which is a good sanity check since that's basically a
defining feature of high-grade serous ovarian cancer.

## What it does

- Alteration frequencies for a 16-gene ovarian panel (TP53, BRCA1/2, NF1,
  RB1, MYC, CCNE1, and others), counting mutations and high-level
  copy-number changes separately since they mean different things.
- Survival curves (Kaplan-Meier, written by hand) split by whether a gene
  is altered, with a log-rank p-value. Small groups, unadjusted, so it's
  for generating questions, not conclusions.
- An evidence brief: a short plain-English summary generated from the
  computed numbers. It's template-based for now, not an LLM writing
  freely. There's also a prompt export that packages the same numbers for
  an LLM, so a model would summarize evidence instead of inventing stats.
  That tradeoff (traceable numbers first, fluent summary second) is kind
  of the point of the project.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Or just the brief in your terminal: `python ovallm.py`

A snapshot of the cohort is cached in `data/` so it works offline.
Delete it and rerun to refetch from cBioPortal.

## Limitations

- One cohort, mostly advanced-stage disease. Not a population sample, and
  TCGA treatment data is thin, so no treatment-response claims.
- "Altered" lumps mutations and copy-number changes together in the
  survival split, and altered doesn't mean driver.
- The brief is template-generated. Calling this OvaLLM is aspirational
  until the LLM layer is real and evaluated.
- Research and learning only. Nothing here is clinical advice.

## Next steps

- Add a second cohort (MSK high-grade serous) and check whether signals
  replicate instead of trusting one dataset.
- Separate mutation types (truncating vs missense) for BRCA1/2.
- Wire up an actual LLM for the brief and score it on whether every
  number survives the rewrite.

## Testing

14 offline tests (`python -m pytest tests/ -q`, CI on every push):
Kaplan-Meier and log-rank on toy data where I know the answer, denominator
checks, and a TP53 >90% sanity check so a parsing bug can't quietly
rewrite the biology.
