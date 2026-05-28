# Hybrid Siamese ST-GCN Pipeline — Implementation Plan

**Project:** `nturgb_interaction/`
**Goal:** Add a three-stream Siamese hybrid architecture alongside the existing single-stream ST-GCN pipeline, reusing shared building blocks from `model.py` and `dataset.py`.

---

## 1. What We're Building

The hybrid model splits the input skeleton into **three parallel streams**, each processed by a deep 9-block ST-GCN encoder, then fuses their outputs for classification:

```
Input (N, 2, 150, 50)          ← same tensor your current pipeline produces
  │
  ├─ P1 stream:  x[:,:,:, 0:25]  → STGCNEncoder(25 nodes, mode="none")  → (N, 256)
  │                                  ↑ shared weights
  ├─ P2 stream:  x[:,:,:, 25:50] → STGCNEncoder(25 nodes, mode="none")  → (N, 256)
  │
  └─ Interaction: x[:,:,:, :]    → STGCNEncoder(50 nodes, mode="full")  → (N, 256)
       │
       └─> concat([p1, p2, inter]) → (N, 768)
           → Dropout(0.5) → Linear(768, 256) → ReLU → Linear(256, 26)
```

**Why this helps:** The single-stream model treats all 50 nodes with the same interaction edges everywhere. The hybrid lets each person's motion be learned independently (P1/P2 streams with shared weights), while a separate interaction stream captures the cross-person dynamics. The fusion head learns how to weight individual vs. interactive features.

---

## 2. Files to Create

All new files — your existing `model.py`, `dataset.py`, `training.py`, `test.py` stay untouched.

| New File | Role | Imports From |
|---|---|---|
| `model_hybrid.py` | `STGCNEncoder` + `HybridSTGCNSystem` | `model.py` (Graph, GraphConv, STGCNBlock) |
| `training_hybrid.py` | Training loop for the hybrid model | `model_hybrid.py`, `dataset.py` |
| `test_hybrid.py` | Evaluation script for hybrid checkpoints | `model_hybrid.py`, `dataset.py` |

No changes to `dataset.py` — it already outputs `(2, 150, 50)` tensors that work for both pipelines.

---

## 3. Architecture Details

### 3a. `STGCNEncoder` (in `model_hybrid.py`)

A headless (no classifier) version of the deep ST-GCN backbone. Imported building blocks: `Graph`, `GraphConv`, `STGCNBlock` from `model.py`.

```
Input: (N, C, T, V)   where V = 25 (individual) or 50 (interaction)

BatchNorm1d(C * V)     ← normalize input features

9 × STGCNBlock:
  Block 0:  in=64,  out=64,  stride=1    ┐
  Block 1:  in=64,  out=64,  stride=1    │ low-level spatial features
  Block 2:  in=64,  out=64,  stride=1    ┘
  Block 3:  in=64,  out=128, stride=2    ┐ temporal downsample: 150→75
  Block 4:  in=128, out=128, stride=1    │ mid-level features
  Block 5:  in=128, out=128, stride=1    ┘
  Block 6:  in=128, out=256, stride=2    ┐ temporal downsample: 75→38
  Block 7:  in=256, out=256, stride=1    │ high-level features
  Block 8:  in=256, out=256, stride=1    ┘

Global AvgPool over (T, V) → (N, 256)

Optional: Linear(256, feature_dim) if feature_dim ≠ 256
Output: (N, feature_dim)   default feature_dim=256
```

The first block needs a `Conv2d` input projection from `in_channels` (2) to 64, identical to how your current `STGCN` handles it (via `STGCNBlock`'s residual branch).

**Key design choice — NTU-25 skeleton for individual streams:**
The individual encoder uses the NTU-25 skeleton (joints 0–24) with `interaction_mode="none"`. This means `Graph` builds a 25-node adjacency matrix using only intra-person edges. This requires `Graph` to handle `num_nodes=25` — which it already does, since the NTU skeleton edges are defined for joints 0–24 and the interaction edges are simply not added when mode is `"none"`.

### 3b. `HybridSTGCNSystem` (in `model_hybrid.py`)

```python
class HybridSTGCNSystem(nn.Module):
    def __init__(
        self,
        num_classes: int,          # 26 for NTU interaction
        in_channels: int = 2,      # x, y
        nodes_per_person: int = 25, # NTU-25
        feature_dim: int = 256,
        dropout: float = 0.5,
        use_interaction_stream: bool = True,
    ):
        # Individual encoder: 25 nodes, no cross-person edges
        self.individual_encoder = STGCNEncoder(
            in_channels=in_channels,
            num_nodes=nodes_per_person,          # 25
            feature_dim=feature_dim,
            interaction_mode="none",
        )
        # Interaction encoder: 50 nodes, full cross-person edges
        self.interaction_encoder = STGCNEncoder(
            in_channels=in_channels,
            num_nodes=nodes_per_person * 2,      # 50
            feature_dim=feature_dim,
            interaction_mode="full",
        )
        # Fusion: 256*3 = 768 → 256 → num_classes
        fusion_input = feature_dim * 3  # p1 + p2 + interaction
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_input, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, num_classes),
        )

    def forward(self, x):
        # x: (N, 2, 150, 50)
        p1 = x[:, :, :, :25]                     # (N, 2, 150, 25)
        p2 = x[:, :, :, 25:]                     # (N, 2, 150, 25)

        f_p1   = self.individual_encoder(p1)      # (N, 256) ─┐ shared
        f_p2   = self.individual_encoder(p2)      # (N, 256) ─┘ weights
        f_inter = self.interaction_encoder(x)     # (N, 256)

        fused = torch.cat([f_p1, f_p2, f_inter], dim=1)  # (N, 768)
        return self.classifier(fused)                      # (N, 26)
```

**Fallback mode:** If `use_interaction_stream=False`, skip the interaction encoder and fuse only P1+P2 (512 → 256 → num_classes). Useful for ablation studies.

---

## 4. Training Script (`training_hybrid.py`)

Mirrors your existing `training.py` structure with these adjustments:

### CLI Arguments
```
--data-dir PATH          default: ./json_output
--epochs N               default: 100
--batch-size N           default: 32
--lr FLOAT               default: 0.001
--num-frames N           default: 150
--no-interaction         flag: disable interaction stream (ablation)
--dropout FLOAT          default: 0.5
```

### Training Loop (same as current)
- Optimizer: `Adam(lr=0.001, weight_decay=1e-4)`
- Scheduler: `MultiStepLR(milestones=[10, 50], gamma=0.1)`
- Loss: `CrossEntropyLoss`
- 80/20 stratified train/val split
- Best model saved by validation accuracy

### Output Directory
```
output/<timestamp>_hybrid_training/
  config.json              ← full hyperparameters + architecture config
  best_model.pth           ← state dict at best val accuracy
  loss_graph.png
  accuracy_graph.png
  training_log.csv
```

### `config.json` Contents
```json
{
  "model_type": "hybrid",
  "num_classes": 26,
  "in_channels": 2,
  "nodes_per_person": 25,
  "feature_dim": 256,
  "use_interaction_stream": true,
  "dropout": 0.5,
  "num_frames": 150,
  "epochs": 100,
  "batch_size": 32,
  "lr": 0.001,
  "class_names": ["A050", "A051", ...]
}
```

### Key Difference from Current `training.py`
The main change is model construction — instead of `STGCN(num_classes, in_channels, num_nodes, ...)`, it creates `HybridSTGCNSystem(num_classes, in_channels, nodes_per_person, ...)`. Everything else (data loading, loss, optimizer, logging, checkpoint saving) stays the same pattern.

---

## 5. Test Script (`test_hybrid.py`)

### CLI Arguments
```
--output-dir PATH        default: auto-find newest *_hybrid_training/
--data-dir PATH          default: ./json_output
```

### What It Does
1. Reads `config.json` from the training output folder
2. Rebuilds `HybridSTGCNSystem` with saved config
3. Loads `best_model.pth` with `strict=True`
4. Evaluates on `KarateDataset(mode="test")`
5. Saves results to `output/<timestamp>_hybrid_test/`:
   - `test_report.txt` — sklearn classification report
   - `confusion_matrix.png` — seaborn heatmap
   - `checkpoint_source.txt` — path to training run used

---

## 6. Parameter Count Comparison

Rough estimates for your NTU setup (2 channels, 150 frames, 50 nodes, 26 classes):

| Component | Parameters |
|---|---|
| Individual encoder (25 nodes) | ~520K |
| Interaction encoder (50 nodes) | ~580K |
| Fusion classifier (768→256→26) | ~203K |
| **Hybrid total** | **~1.3M** |
| Current single-stream STGCN (50 nodes) | ~580K |

The hybrid is roughly 2.2× the parameter count of your current model. This is manageable on a single GPU — the main cost increase is running three forward passes instead of one, so training will be roughly 3× slower per epoch.

---

## 7. Potential Issues to Watch

### 7a. Graph Construction for 25 Nodes
Your current `Graph` class builds edges for the NTU-25 skeleton (joints 0–24) and then adds cross-person edges for joints 25–49. When `num_nodes=25` and `interaction_mode="none"`, it should produce a clean 25×25 adjacency matrix with only intra-skeleton edges. We need to verify that `Graph.__init__` handles this correctly — specifically that the cross-person edge logic doesn't run when `num_nodes=25`.

**Action:** I'll check this when writing the code and add a guard if needed.

### 7b. BatchNorm Input Dimension
`STGCNEncoder` starts with `BatchNorm1d(in_channels * num_nodes)`. For the individual stream this is `2 * 25 = 50`; for the interaction stream it's `2 * 50 = 100`. Each encoder has its own BatchNorm, so this is fine — just noting the asymmetry.

### 7c. Shared Weights (Siamese)
P1 and P2 use the **same** `individual_encoder` instance. This means gradients from both streams accumulate on the same parameters, which is the intended Siamese behavior. If one person is consistently "person 1" (e.g., the attacker), the shared weights learn person-agnostic motion features rather than role-specific ones. For NTU data where person assignment can be arbitrary, this is correct.

### 7d. Memory Usage
Three encoder forward passes + their activations for backprop. With batch_size=32 and T=150, this should fit comfortably in ~6–8 GB VRAM. If memory is tight, batch size can be reduced to 16.

---

## 8. Implementation Order

1. **`model_hybrid.py`** — Define `STGCNEncoder` and `HybridSTGCNSystem`, verify Graph works with 25 nodes
2. **`training_hybrid.py`** — Adapt from existing `training.py`, swap model construction
3. **`test_hybrid.py`** — Adapt from existing `test.py`, swap model loading
4. **Smoke test** — Run 2–3 epochs to verify shapes and convergence
5. **Full training** — 100 epochs, compare against single-stream baseline

---

## 9. Expected Workflow

```powershell
# Step 1: Copy the three new files into nturgb_interaction/
# (model_hybrid.py, training_hybrid.py, test_hybrid.py)

# Step 2: Smoke test (short run to verify everything works)
conda activate GNN
python training_hybrid.py --epochs 3 --batch-size 16

# Step 3: Full training
python training_hybrid.py --epochs 100 --batch-size 32

# Step 4: Evaluate
python test_hybrid.py

# Step 5: Ablation (optional — no interaction stream)
python training_hybrid.py --epochs 100 --no-interaction
python test_hybrid.py --output-dir output/<ablation_timestamp>_hybrid_training
```

---

## 10. Comparison: Current vs. Hybrid

| Aspect | Current (`training.py`) | Hybrid (`training_hybrid.py`) |
|---|---|---|
| Model | Single-stream STGCN, 9 blocks | Three-stream Siamese + fusion |
| Input | (2, 150, 50) | (2, 150, 50) — same tensor |
| Graph | 50 nodes, full interaction | 25 nodes (ind.) + 50 nodes (inter.) |
| Output dim | 256 → 26 classes | 768 → 256 → 26 classes |
| Parameters | ~580K | ~1.3M |
| Training speed | 1× | ~3× slower per epoch |
| Config format | JSON | JSON (same fields + model_type) |
| Dataset | KarateDataset (unchanged) | KarateDataset (unchanged) |