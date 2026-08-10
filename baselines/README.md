# `baselines/` — Competing concept-extraction methods

Faithful re-implementations of the baselines D-OCB is compared against in Table 1 of the
paper. Each script is a self-contained training driver over the same CLEVR concept
vocabulary, weak-supervision scheme, and Hungarian-matched evaluation protocol, so the
comparison against D-OCB is apples-to-apples.

## Files

- **`cem_baseline.py`** — Concept Embedding Model (Zarlenga et al., NeurIPS 2022).
  Per-concept positive/negative embedding generators with a shared scoring function and
  RandInt intervention during training.

- **`pobcbm_baseline.py`** — Probabilistic Concept Bottleneck Model (Kim et al., ICML
  2023). Per-concept PIENet attention + uncertainty module, MC sampling against learnable
  concept prototypes.

- **`slotformer_baseline.py`** — SlotFormer (Wu et al., ICLR 2023), adapted for
  still-image concept grounding on CLEVR with eval-time Hungarian slot-object matching.

- **`Train_Vanilla_with_SA.py`** — Vanilla backbone (CNN / ResNet50 / DINOv2) with a
  Slot Attention module inserted before the concept heads. Isolates the structural prior
  of slot attention from the variational/generative regularization.

- **`Train_slotvae_no_vae_loss.py`** — SlotVAE ablation with the VAE loss removed
  (β = 0, recon coefficient = 0, no reparameterization noise). Degenerates to a
  deterministic slot-attention concept extractor (the "NoVAE" column).

## Usage

```bash
python cem_baseline.py       --backbone cnn dino --help
python pobcbm_baseline.py    --backbone cnn dino --help
python slotformer_baseline.py --backbone cnn resnet dino --help
python Train_Vanilla_with_SA.py --data_dir ... --scenes_file ... --backbone cnn
python Train_slotvae_no_vae_loss.py --data_dir ... --scenes_file ... --backbone cnn
```

> Note: the SlotVAE-KL baseline uses a `ConceptualMixtureVAE` defined in the separately
> distributed `slot_vae_Kl_loss` module (see the root README). The RQ1 evaluation script
> imports it lazily.
