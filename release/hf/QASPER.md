# QASPER attribution

Training data for this adapter was derived from QASPER (Dasigi et al.,
"A Dataset of Information-Seeking Questions and Answers Anchored in
Research Papers", NAACL 2021).

- QASPER source: https://github.com/allenai/qasper
- QASPER paper: https://arxiv.org/abs/2105.03011
- License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
  The derived training data in the project repository (`data_release/`)
  is redistributed under CC BY 4.0 with this attribution.
- Use in Project 8: QASPER train/dev papers were used to build the
  teacher training set (1,444 rows) and the dev-loss set (201 rows)
  via a local teacher model. The QASPER test split was NOT used for
  training. The evaluation sets (Q-DEV/Q-TEST/HOLD/PAPER16) are
  derived from QASPER papers and questions as documented in the
  project (docs/DATA.md).
