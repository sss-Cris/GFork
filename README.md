# GFork

[**GFork: A gated fusion network on multi-granularity heterogeneous pruning graphs<br>for effective text classification**](https://doi.org/10.1016/j.eswa.2026.131587)<br>
Zeli Wang, Yifan Guan, Longlong Lin, Guoyin Wang<br>
*Expert Systems with Applications* (ESWA), 2026

![Figure 1. GFork builds a graph for each document, prunes edges with aPPR and fuses BERT and GNN representations.](docs/gfork-framework.jpg)

We build one graph per document, with phrases as nodes. Two phrases can be several sentences apart and still refer to the same entity. The red edge between c₃ and c₆ in Fig. 1(b) shows this kind of link.

We use [aPPR](ppr.py) to prune the graph. A [gradient gate](models.py) then controls how much each phrase takes from its neighbors and how much it retains from BERT.

GFork had the highest accuracy on four of the five datasets we tested. On Ohsumed, it outperformed the strongest baseline by about 11 percentage points.

## Experiments

We include [20 Newsgroups](datasets/data) in this repository. For `R8`, `R52`, `ohsumed` and `mr`, follow the same file layout. Line *i* in the corpus corresponds to line *i* in the metadata file, where the third column gives the label.

The [setup notes](docs/setup.md) explain which model files you need and how to export the graphs. The current version of `build_graph.py` skips this step.

```bash
bash run_exp.sh 20ng 0 Chunk
```

Here `0` selects the GPU. Use `Chunk` for phrase nodes or `original` for word nodes. Dataset-specific hyperparameters are in [`config.py`](config.py).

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
