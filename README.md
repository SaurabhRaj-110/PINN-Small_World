# PINN-Small_World

**How much information should a paper borrow from its neighbors when their topics differ?** Three PyTorch notebooks explore this question on the Cora citation graph. They start with a two-layer graph convolutional network (GCN), learn how far each node should propagate information, then add shortcuts between papers with similar representations.

The strongest saved run reached **84.2% test accuracy**, 33 more correct predictions on 1,000 test papers than the 128-channel GCN. The two diffusion models differed by eight correct predictions. These are single-run observations. The [reproduction notes](#reproduction-notes) explain why the final comparison needs a controlled rerun.

## Notebook guide

| Open in GitHub | What to inspect | Output |
| --- | --- | --- |
| [01 · GCN baseline](./Baseline%20-%20Graph%20Convolution%20Neural%20Network.ipynb) | `GraphConvLayer` and `run_experiment` compare 64 and 128 hidden channels. | Loss and accuracy curves for both widths |
| [02 · Heat-kernel diffusion](./Physics%20Insipired%20Neural%20Network%20Over%20Baseline.ipynb) | `NCPPPhysics` learns a propagation gate from neighborhood similarity. Apply the two fixes below before running. | Diffusion rates, kernel bandwidth and accuracy by coherence |
| [03 · Small-world extension](./Small%20World%20Implementation%20Over%20PINN.ipynb) | `build_shortcut_edges`, `rebuild_shortcuts` and `NCPPPhysics.forward` add similarity links and local clustering. | Shortcut strength, clustering correction and node diagnostics |

Each notebook loads Cora independently. Read them in order to follow the design, or start with the third notebook to inspect the complete model.

## Experiment and results

The task is **transductive node classification**. Each node is a paper with 1,433 bag-of-words features and one of seven topic labels. All 2,708 papers and 10,556 directed edge entries are visible during propagation. The public Planetoid split uses 140 training labels, 500 validation nodes and 1,000 test nodes. Only training labels contribute to the negative log-likelihood loss.

| Model | Hidden width | Best validation | Test | Stopped at epoch |
| --- | ---: | ---: | ---: | ---: |
| GCN | 64 | 80.6% | 79.8% | 36 |
| GCN | 128 | 80.4% | 80.9% | 35 |
| Heat-kernel NCPP | 64 | 81.8% | 83.4% | 337 |
| NCPP + shortcuts + clustering | 64 | 82.6% | **84.2%** | 467 |

The table transcribes the notebooks’ saved CPU outputs. The code sets the PyTorch seed to 42. Each run selects weights by validation accuracy. The stopping epoch includes the patience window. The wider GCN scored higher on test and slightly lower on validation, so both widths are shown.

### Where does the model struggle?

The diffusion notebooks rank all nodes by neighborhood coherence, set the cutoff at the 10th percentile, then measure accuracy separately on test nodes at or below that cutoff and on the remaining test nodes.

| Model | Coherence cutoff | Low coherence | Other test nodes | Gap |
| --- | ---: | ---: | ---: | ---: |
| Heat-kernel NCPP | 0.0207 | 63.21% | 85.79% | 22.6 points |
| With shortcuts and clustering | 0.0005 | 67.86% | 86.26% | 18.4 points |

Both models struggle when a paper’s representation differs from its neighbors. Each model learns its own embeddings and bandwidth, so the groups can contain different papers. A fixed cohort would show whether the same papers benefit.

## How propagation works

### 1. Sparse GCN

`build_adj_matrix` adds self-loops and symmetrically normalizes the citation graph. Each layer projects features with a learned weight matrix and aggregates them using sparse matrix multiplication. The first layer feeds ReLU and dropout. The second produces seven class scores followed by log-softmax.

### 2. Neighborhood-conditioned polynomial propagation (NCPP)

The encoder maps each paper to 64 hidden features. For each original citation edge, the model compares the two L2-normalized embeddings. The mean similarity over neighbors gives node coherence.

$$
\rho_i = \frac{1}{|N(i)|}\sum_{j\in N(i)}\exp\left(-\frac{\lVert u_i-u_j\rVert_2^2}{\tau}\right)
$$

Here $u_i$ is the normalized encoder output and $\tau$ is a learned bandwidth bounded between 0.1 and 5. The model computes coherence once per forward pass and holds it fixed across ten diffusion steps.

- A node gate $g_i = \sigma(\beta(\rho_i - 0.5))$ blends one-hop and two-hop messages with weights $g_i$ and $1-g_i$.
- A learned ceiling $\alpha_j$ controls each channel. The update moves a fraction $\alpha_j g_i$ of the way toward the blended message. A smaller gate gives two-hop messages more relative weight while reducing the total update.
- A linear decoder classifies the final state. The physics inspiration comes from heat diffusion in the propagation rule. Training uses classification loss alone, with no PDE residual or boundary-condition loss.

### 3. Small-world extension

The third notebook keeps the original Cora graph and adds two mechanisms.

1. **Local clustering.** NetworkX measures how often a node’s neighbors connect to each other. The model adds $\lambda_{topo}(1-C_i)$ to the gate and clips it to [0, 1]. Nodes with fewer local triangles receive a larger correction.
2. **Similarity shortcuts.** Before training and every 20 epochs, the model samples 20 candidates per node, masks self-matches and keeps the three highest kernel scores. It symmetrizes, deduplicates and normalizes the resulting links. Only the **last** diffusion step adds the shortcut message.

The saved run reports 16,166 nonzero entries in the symmetric shortcut matrix, a shortcut weight of 0.2962 (cap 0.3) and a clustering weight of 0.0523. Existing neighbors can be sampled. The code does not require a minimum graph distance or measure a change in average path length, so “small-world” describes the design motivation.

## Run locally

Use a Python 3 environment with compatible PyTorch and PyTorch Geometric versions. The notebooks select CUDA when available and otherwise use CPU. The original package versions are unpinned.

```bash
git clone https://github.com/SaurabhRaj-110/PINN-Small_World.git
cd PINN-Small_World
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torch-geometric numpy matplotlib networkx jupyterlab
python -m jupyter lab
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The first run needs internet access to download Cora to `/tmp/Cora`. Open a notebook, select the environment’s kernel and run all cells after checking the notes below.

### Reproduction notes

- **Notebook 02 needs two local edits.** Remove the standalone semicolon on line 163 of the first code cell, between the `AAH` and `A_blend` assignments. Define `edge_index_plain = data.edge_index` immediately after `adj = build_adj_matrix(data.edge_index, data.num_nodes)`. The checked-in cell cannot produce the saved output as written.
- **Notebook 03 restores only part of the experiment state.** The best checkpoint stores model weights, while `adj_short` is a separate variable. The saved run stopped at epoch 467 with patience 200, implying a best epoch of 267 and a final graph rebuild at 460. For a matched evaluation, clone `adj_short` whenever validation improves and restore that copy alongside `best_state` before testing.
- **Keep both plots.** Notebook 01 writes `gcn_baseline_comparison.png`. Notebooks 02 and 03 both write `ncpp_heat_kernel_results.png`. Rename the first diffusion plot before running the next notebook in the same directory.

| Training setting | GCN | Both NCPP variants |
| --- | --- | --- |
| Dropout | 0.5 | 0.6 |
| Adam learning rate | 0.01 | 0.01 encoder and decoder, 0.05 propagation parameters |
| Weight decay | 0.0005 | 0.005 encoder, zero elsewhere |
| Epoch limit | 500 for width 64, 300 for width 128 | 500 |
| Early-stopping patience | 30 | 200 |

## Research scope and next experiments

The current evidence covers one citation graph and one public split. The 0.8 percentage-point difference between diffusion models combines two changes. Three experiments could clarify what drives the difference.

1. Compare plain NCPP, clustering only, shortcuts only and both together with matched checkpoints, identical training budgets and paired seeds. Report mean accuracy and standard deviation.
2. Compare similarity-selected shortcuts with random shortcuts at the same edge budget. Measure clustering and shortest-path lengths on the same connected component before and after augmentation.
3. Repeat on CiteSeer and PubMed. Track accuracy on a shared low-coherence cohort alongside overall accuracy to test whether gains reach the harder papers.
