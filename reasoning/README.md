# `reasoning/` — Stage-2 symbolic reasoning

This is the second stage of the two-stage pipeline. It takes the frozen, softly-valued
predicate tensors exported by a trained D-OCB perception module and evaluates downstream
logical rules with several off-the-shelf reasoning back-ends.

## Files

- **`Predicate_reasoning.py`** — full Stage-2 pipeline:
  1. Loads trained OCB checkpoints and generates per-slot predicates.
  2. Defines the synthetic rule sets for CLEVR, CLEVR-Hans3, and HAM10000 (Table 3).
  3. Evaluates each rule against four reasoning frameworks:
     - **DILP** — differentiable inductive logic programming (T-norm forward chaining).
     - **DT** — sklearn `DecisionTreeClassifier` on thresholded predicate vectors.
     - **BN** — `pgmpy` Bayesian Network with MLE/BDeu parameter fitting.
     - **NS-CL** — Neural-Symbolic Concept Learner over predicate atoms.
  4. Writes per-(dataset, rule, framework) metrics, bar charts, and predicate-quality
     heatmaps.

## Usage

```bash
python Predicate_reasoning.py \
    --models_root    /path/to/clevr_runs /path/to/clevr_hans3_runs \
    --clevr_data_dir /path/to/CLEVR_v1.0/images/val \
    --output_dir     ./results/reasoning
```

The key property demonstrated here (RQ2) is that D-OCB predicates are stable enough to
drive **frozen** reasoners without any joint end-to-end logic backpropagation. See the
module docstring for the complete argument list and output schema.
