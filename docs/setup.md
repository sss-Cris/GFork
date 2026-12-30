# Running GFork on 20 Newsgroups

[`run_exp.sh`](../run_exp.sh) builds the graphs and then starts training in the background. The current release needs a few local changes before the two steps work together.

## Environment

The shell script assumes Linux and a Conda environment named `t2g_new`. From the repository root, run

```bash
conda create -n t2g_new python=3.10 -y
conda activate t2g_new
mkdir -p cache data checkpoints
```

The versions in [`requirements.txt`](../requirements.txt) conflict with [AllenNLP 2.10.1](https://github.com/allenai/allennlp/blob/v2.10.1/requirements.txt), which requires `torch>=1.10,<1.13`, `spacy>=2.1,<3.4` and `transformers>=4.1,<4.21`. Training also imports `torch_scatter` and `tensorboard`.

## Model files

- Place the chunker archive at `trained_model/2stage_chunker/model.tar.gz`.
- Set `local_model_path` in [`get_coreference_clusters`](../build_graph.py) to your copy of `coref-spanbert-large-2021.03.10.tar.gz`. If the archive fails to load, the function silently returns no coreference links.
- Put the BERT weights and tokenizer in `trained_model/bert-base-uncased/`. Preprocessing also loads the tokenizer by name (`bert-base-uncased`).
- After installing spaCy, run `python -m spacy download en_core_web_trf`.

## From graph construction to training

[`build_graph.py`](../build_graph.py) currently discards the adjacency matrix returned by `att_walk_multigraph(G)`. Apply the returned edge weights and remove pruned edges before appending each graph to `graph_list`. The training loader in [`utils.py`](../utils.py) reads edge types and weights directly from these graphs.

The script defines `save_data` but never calls it. Once the graphs reflect the pruning step, add this call after `build_graph(...)` returns in the main block.

```python
save_data(dataset, method_prefix, all_graphs, all_features, all_labels)
```

For `20ng 0 Chunk`, check that all three files exist before training.

```text
data/ind.20ng.Chunk.all_graphs
data/ind.20ng.Chunk.all_features
data/ind.20ng.Chunk.all_labels
```

## Logs and evaluation

Graph construction writes to `result_build_graph/20ng_Chunk.log`. Training writes to `result_train/20ng/20ng_Chunk.log`.

[`train.py`](../train.py) splits the data into ten folds with seed `123` and reserves 10% of each training fold for validation. It prints the individual scores before computing the mean. In the last print statement, use `np.mean(all_acc)` in place of `np.mean(all_acc.cpu().numpy())`. The scores are already in a Python list.
