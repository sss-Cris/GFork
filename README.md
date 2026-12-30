<p align="center">
  <a href="https://doi.org/10.1016/j.eswa.2026.131587"><img src="docs/gfork-header.svg" width="100%" alt="GFork · Expert Systems with Applications (ESWA), 2026"></a>
</p>

<p align="center">
  <strong>A Gated Fusion Network on Multi-Granularity Heterogeneous Pruning Graphs<br>for Effective Text Classification</strong>
</p>

<p align="center">
  Zeli&nbsp;Wang,&nbsp;Yifan&nbsp;Guan, Longlong&nbsp;Lin,&nbsp;Guoyin&nbsp;Wang
</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.eswa.2026.131587">Paper</a> &nbsp;&nbsp; / &nbsp;&nbsp;
  <a href="docs/setup.md">Setup</a> &nbsp;&nbsp; / &nbsp;&nbsp;
  <a href="#citation">BibTeX</a>
</p>

[![Figure 1. Graph construction, aPPR pruning and gradient-gated fusion in GFork.](docs/gfork-framework.jpg)](docs/gfork-framework.jpg)

We represent each document as a graph of phrases. In Fig. 1(b), the red edge connects c₃ and c₆ because both phrases refer to the same entity. This lets the model pass information between them even when they occur several sentences apart.

We prune the graph with attribute-enhanced personalized PageRank ([aPPR](ppr.py)). At each node, a [gradient gate](models.py) determines how much of the BERT embedding to retain and how much information to take from neighboring nodes.

GFork achieved the highest accuracy on four of the five benchmarks in our study. The largest gain was on Ohsumed, about 11 percentage points over the strongest baseline.

## Experiments

The repository includes [20 Newsgroups](datasets/data). For `R8`, `R52`, `ohsumed` and `mr`, use the same file layout. Each line in the corpus corresponds to one row in the metadata file, with the label in the third column.

Before running the example on GPU 0, follow the [setup notes](docs/setup.md) to prepare the models and enable graph export in [`build_graph.py`](build_graph.py).

```bash
bash run_exp.sh 20ng 0 Chunk
```

Use `Chunk` for phrase nodes or `original` for word nodes. The dataset settings are in [`config.py`](config.py).

[`train.py`](train.py) uses stratified 10-fold cross-validation. For each fold, we report test accuracy at the epoch with the best validation accuracy.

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
