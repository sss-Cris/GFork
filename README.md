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
  <a href="#results">Results</a> &nbsp;&nbsp; / &nbsp;&nbsp;
  <a href="docs/setup.md">Setup</a> &nbsp;&nbsp; / &nbsp;&nbsp;
  <a href="#citation">BibTeX</a>
</p>

GFork is a graph neural network for text classification. We build a graph for each document, using phrases of varying lengths as nodes. This keeps expressions such as *space telescope* together and lets us connect them to later mentions such as *it*, even several sentences away.

[![Figure 1. The GFork framework, from graph construction and pruning to gated fusion and document classification.](docs/gfork-framework.jpg)](docs/gfork-framework.jpg)

## How GFork works

**From words to phrases.** In [`build_graph.py`](build_graph.py), we first connect words through local co-occurrence, syntactic dependencies, repeated words and coreference. We then merge the words in each chunk into a single node and average their embeddings. Several types of edges can connect the same pair of phrases. In Fig. 1(b), the red edge between c₃ and c₆ marks coreference. The black loops let nodes retain their own features.

**Graph pruning.** Two phrases can share a context window without being closely related. We use [attribute-enhanced personalized PageRank](ppr.py) (aPPR) to score each edge. The random walk takes both graph connectivity and the similarity of phrase embeddings into account. This lets paths through other phrases influence the score of a direct link. We prune the lowest-scoring edges before message passing.

**Gated fusion.** BERT encodes each phrase in context. The GNN updates it using the pruned graph. Our [gradient gate](models.py) (G²) compares a node’s features with those of its neighbors. When they are similar, the gate keeps more of the BERT representation. Larger differences give the GNN update more weight. The [readout layer](layers.py) applies attention to the fused node features and combines mean and max pooling to classify the document.

## Results

We compared GFork with 13 baselines on 20 Newsgroups, R8, R52, Ohsumed and MR. In the [published experiments](https://doi.org/10.1016/j.eswa.2026.131587), GFork achieved the highest accuracy on **four of the five datasets**. The largest gain was on Ohsumed, where it exceeded the next best method by about **11 percentage points**.

[![Figure 3. Accuracy on MR and Ohsumed for different PMI windows, levels of dependency edge corruption and node granularities.](docs/gfork-analysis.jpg)](docs/gfork-analysis.jpg)

In Fig. 3(c), **phrase nodes** outperformed word and clause nodes on both MR and Ohsumed. Of the five PMI window sizes we tested, 3 gave the best accuracy on both datasets (Fig. 3a). When we deliberately corrupted dependency edges, accuracy declined gradually at first and then more sharply beyond 20% corruption (Fig. 3b).

## Running an experiment

The repository includes [20 Newsgroups](datasets/data) with 18,846 documents in 20 classes before filtering. For `R8`, `R52`, `ohsumed` and `mr`, supply the same pair of files. Keep the rows in the same order across both files.

```text
datasets/data/20ng.txt               # tab-separated metadata, label in column 3
datasets/data/corpus/20ng.clean.txt  # one cleaned document per line
```

Read the [setup notes](docs/setup.md) before running the example. The pretrained models are not bundled with the code, and the pinned dependencies conflict with AllenNLP. The current graph builder computes the pruned adjacency but does not apply it or save the graphs for training. The notes describe where to make these changes.

```bash
bash run_exp.sh 20ng 0 Chunk
```

This runs [`run_exp.sh`](run_exp.sh) on GPU 0 with phrase nodes. To compare against word nodes, replace `Chunk` with `original`. Check [`config.py`](config.py) when changing hyperparameters. Dataset settings override several command-line options, including learning rate, dropout and hidden dimension.

[`train.py`](train.py) uses stratified 10-fold cross-validation with seed `123`. It reserves 10% of the training portion of each fold for validation and reports test accuracy at the epoch with the highest validation accuracy. For the example above, the fold scores appear in `result_train/20ng/20ng_Chunk.log`.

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
