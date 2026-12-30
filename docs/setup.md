# Running GFork on 20 Newsgroups

[`run_exp.sh`](../run_exp.sh) builds the graphs and then starts training in the background.

## Environment

The shell script assumes Linux and a Conda environment named `t2g_new`. From the repository root, run

```bash
conda create -n t2g_new python=3.10 -y
conda activate t2g_new
mkdir -p cache data checkpoints
```

Graph construction uses [AllenNLP](https://github.com/allenai/allennlp/tree/v2.10.1), spaCy and Transformers. Training uses PyTorch, `torch_scatter` and TensorBoard.

## Model files

- Place the chunker archive at `trained_model/2stage_chunker/model.tar.gz`.
- Set `local_model_path` in [`get_coreference_clusters`](../build_graph.py) to your copy of `coref-spanbert-large-2021.03.10.tar.gz`.
- Put the BERT weights and tokenizer in `trained_model/bert-base-uncased/`. Preprocessing also loads the tokenizer by name (`bert-base-uncased`).
- After installing spaCy, run `python -m spacy download en_core_web_trf`.

## From graph construction to training

In [`build_graph.py`](../build_graph.py), use the adjacency matrix returned by `att_walk_multigraph(G)` to update the edge weights and remove pruned edges before appending each graph to `graph_list`. The training loader in [`utils.py`](../utils.py) reads edge types and weights directly from these graphs.

To export the graphs, features and labels, add the following call after `build_graph(...)` returns in the main block.

```python
save_data(dataset, method_prefix, all_graphs, all_features, all_labels)
```

For `20ng 0 Chunk`, the training script reads these files.

```text
data/ind.20ng.Chunk.all_graphs
data/ind.20ng.Chunk.all_features
data/ind.20ng.Chunk.all_labels
```

## Logs and evaluation

Graph construction writes to `result_build_graph/20ng_Chunk.log`. Training writes to `result_train/20ng/20ng_Chunk.log`.

[`train.py`](../train.py) splits the data into ten folds with seed `123` and reserves 10% of each training fold for validation. To average the fold scores, use `np.mean(all_acc)` in the final print statement.
