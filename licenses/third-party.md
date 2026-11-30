# Third-party notices

- **Adult** by Barry Becker and Ronny Kohavi, UCI Machine Learning Repository,
  DOI [10.24432/C5XW20](https://doi.org/10.24432/C5XW20), is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  [OpenML Adult 1590 v2](https://www.openml.org/d/1590) supplies the combined ARFF.
  This project preserves selected rows as source ordinals, encodes the outcome as 0/1,
  and retains literal question marks in categorical features.
- **TabICL v2.2.0** at `0dbff3ec8fc68c123c87af77b0ea8b25cd2d23f3` uses BSD-3-Clause
  for the classifier source. The upstream forecasting folder has a separate
  Apache-2.0 notice. This repository retrieves upstream code separately.
  See the [pinned source license](TabICL-source.txt).
- **TabICLv2 checkpoint** `tabicl-classifier-v2-20260212.ckpt` from `jingang/TabICL`
  at `4dcd344ece2c00be9e831fdd35bed57b5ad83e19` is declared BSD-3-Clause in the
  [pinned model card](TabICL-checkpoint-card.md). The upstream revision has no
  separate checkpoint license file. The weights are outside the release inventory.
- Dependencies are installed separately using the [resolved package list](../requirements-resolved.txt).
  PyTorch, NumPy, pandas, SciPy, scikit-learn, and psutil carry BSD-style notices.
  MLflow and Hugging Face Hub carry Apache-2.0 notices. Matplotlib uses the
  Matplotlib license agreement. einops is MIT and tqdm is MPL-2.0 with MIT terms
  for portions. The installed distributions carry their applicable notices.
  No dependency packages or bundled interpreter are included.

The original implementation is copyright 2026 Sanat Bhargava and licensed
under [Apache-2.0](../LICENSE). Adult-derived row identifiers and outcome
labels in the frozen inputs and portable evidence retain the Adult attribution
and CC BY 4.0 terms above. Third-party code, model materials, and dependencies
retain their respective upstream terms.
