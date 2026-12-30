<h1 align="center">GFork</h1>

<p align="center">
  <strong>A gated fusion network on multi-granularity heterogeneous pruning graphs<br>for effective text classification</strong>
</p>

<p align="center">
  Zeli Wang &nbsp;·&nbsp; Yifan Guan &nbsp;·&nbsp; Longlong Lin &nbsp;·&nbsp; Guoyin Wang<br>
  <a href="https://doi.org/10.1016/j.eswa.2026.131587"><strong>Expert Systems with Applications</strong></a> &nbsp;·&nbsp; Vol. 313 &nbsp;·&nbsp; 131587 &nbsp;·&nbsp; 2026
</p>

<p align="center">
  <a href="https://www.sciencedirect.com/science/article/pii/S0957417426005002">Paper</a> &nbsp; / &nbsp;
  <a href="#method">Method</a> &nbsp; / &nbsp;
  <a href="#data">Data</a> &nbsp; / &nbsp;
  <a href="#experiments">Experiments</a> &nbsp; / &nbsp;
  <a href="#citation">BibTeX</a>
</p>

<p align="center">
  <a href="docs/gfork-framework.jpg">
    <img src="docs/gfork-framework.jpg" width="100%" alt="GFork architecture. Panel (a) shows the classification pipeline. Panels (b)–(d) show graph construction, aPPR pruning and gradient-gated fusion.">
  </a>
  <br>
  <em>Figure 1 from <a href="https://doi.org/10.1016/j.eswa.2026.131587">Wang et al. (2026)</a>. The GFork framework.</em>
  &nbsp;·&nbsp; <a href="https://ars.els-cdn.com/content/image/1-s2.0-S0957417426005002-gr1_lrg.jpg">Full resolution</a>
</p>

**GFork** classifies documents by combining BERT embeddings with information from a graph of phrases. This is the official implementation of our ESWA paper.

**Results.** In the [published study](https://doi.org/10.1016/j.eswa.2026.131587), GFork ranked first on **4 of 5 benchmarks** against 13 baselines. On **Ohsumed**, it improved accuracy by about **11 percentage points** over the runner-up.

## Method

| Figure 1 | How it works | Source |
| :--- | :--- | :--- |
| **(b) Graph construction** | Each node represents a phrase. Five edge types capture cross-sentence coreference, word co-occurrence, syntactic dependencies, repeated words and self-loops. | [`build_graph.py`](build_graph.py) |
| **(c) Graph pruning** | Attribute-enhanced personalized PageRank (aPPR) scores edges using both node features and graph structure. The lowest-scoring edges are removed. | [`ppr.py`](ppr.py) |
| **(d) Gated fusion** | The gradient gate (G²) uses differences between neighboring nodes to decide how much each node should retain from BERT and how much it should take from the GNN. | [`models.py`](models.py) |

## Data

The repository includes **20 Newsgroups** (`20ng`) with **18,846 documents** across **20 classes** before filtering. The other benchmarks require separate data files. Use the case-sensitive identifiers `R8`, `R52`, `ohsumed` and `mr`.

| File | Format |
| :--- | :--- |
| [`datasets/data/20ng.txt`](datasets/data/20ng.txt) | One tab-separated record per document. The third field is the class label. |
| [`datasets/data/corpus/20ng.clean.txt`](datasets/data/corpus/20ng.clean.txt) | One cleaned document per line, in the same order as the metadata. |

<details>
<summary><strong>Check the bundled data with Python</strong></summary>

Run this from the repository root. It uses only the Python standard library.

```python
from pathlib import Path

root = Path("datasets/data")
records = (root / "20ng.txt").read_text(encoding="utf-8").splitlines()
texts = (root / "corpus/20ng.clean.txt").read_text(encoding="utf-8").splitlines()
labels = {row.split("\t")[2] for row in records}
assert len(records) == len(texts) == 18846
assert len(labels) == 20
print(f"{len(texts):,} documents, {len(labels)} classes")
```

</details>

## Experiments

> [!IMPORTANT]
> A fresh clone needs external model files and adjustments to the environment and graph export before training. See the setup notes below.

<details>
<summary><strong>Environment and pretrained models</strong></summary>

The [launcher](run_exp.sh) assumes a Linux shell and a Conda environment named `t2g_new`. Start with Python 3.10.

```bash
conda create -n t2g_new python=3.10 -y
conda activate t2g_new
mkdir -p cache data checkpoints
```

Reconcile [`requirements.txt`](requirements.txt) before installation. [AllenNLP 2.10.1](https://github.com/allenai/allennlp/blob/v2.10.1/requirements.txt) requires PyTorch below 1.13, spaCy below 3.4 and Transformers below 4.21. The file pins newer versions of all three. Training also imports `torch_scatter` and `tensorboard`.

| Resource | Where the code looks for it |
| :--- | :--- |
| Chunker | `trained_model/2stage_chunker/model.tar.gz` |
| SpanBERT coreference model | Set `local_model_path` in [`get_coreference_clusters`](build_graph.py) to the local `coref-spanbert-large-2021.03.10.tar.gz` archive. A failed load silently skips these links. |
| BERT | Training loads the model and tokenizer from `trained_model/bert-base-uncased/`. Preprocessing also loads the tokenizer by name (`bert-base-uncased`). |
| spaCy | After installing a compatible spaCy version, run `python -m spacy download en_core_web_trf`. |

</details>

<details>
<summary><strong>Graph export and evaluation notes</strong></summary>

- [`build_graph.py`](build_graph.py) computes the pruned adjacency with `att_walk_multigraph(G)` but discards its return value. To use pruning during training, carry the returned weights into the graphs consumed by [`utils.py`](utils.py).
- The graph builder defines `save_data` but never calls it. After applying the pruned weights, export the graphs, features and labels with `save_data(dataset, method_prefix, all_graphs, all_features, all_labels)` after `build_graph(...)` returns. For the example below, training expects three files under `data/` with prefix `ind.20ng.Chunk.` and suffixes `all_graphs`, `all_features` and `all_labels`.
- [`train.py`](train.py) prints per-fold results before the final summary. In that summary, replace `np.mean(all_acc.cpu().numpy())` with `np.mean(all_acc)` because `all_acc` is a Python list.

</details>

### Run on 20 Newsgroups

After setup, run the launcher from the repository root with the dataset, GPU index and graph method.

```bash
bash run_exp.sh 20ng 0 Chunk
```

Use `Chunk` for phrase nodes or `original` for word nodes. The script builds the graphs first, then starts training in the background. Check `result_build_graph/20ng_Chunk.log` and `result_train/20ng/20ng_Chunk.log` for progress.

**Evaluation.** [`train.py`](train.py) uses stratified 10-fold cross-validation with seed `123`. It holds out 10% of each training fold for validation and reports test accuracy at the epoch with the highest validation accuracy. Dataset-specific settings in [`config.py`](config.py) override several command-line values, including learning rate, dropout and hidden dimension.

## Citation

```bibtex
@article{wang2026gfork,
  title   = {{GFork}: A gated fusion network on multi-granularity heterogeneous
             pruning graphs for effective text classification},
  author  = {Wang, Zeli and Guan, Yifan and Lin, Longlong and Wang, Guoyin},
  journal = {Expert Systems with Applications},
  volume  = {313},
  pages   = {131587},
  year    = {2026},
  doi     = {10.1016/j.eswa.2026.131587}
}
```
