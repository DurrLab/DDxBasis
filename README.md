# DDxBasis

**DDxBasis: Explaining Frozen Foundation Encoder-based Medical Classification by Exact Differential Diagnosis**
Luojie Huang, Gregory N. McKay, Nicholas J. Durr (Johns Hopkins University, Department of Biomedical Engineering)
[Paper](https://arxiv.org/abs/2611.33358) | [Project page](https://durrlab.github.io/DDxBasis/)

> For research use only. Not intended for clinical diagnosis or patient care.

DDxBasis reads every layer of a frozen DINOv3 ViT-B/16 with a gated slot-attention concept bottleneck (stage 1),
whose prediction is an exact sum of concept evidence. A concept basis (stage 2) then regroups the 144 concepts
exactly into a few two-pole axes, so every decision splits into per-axis margins that sum to the logit margin.
This repository trains and evaluates both stages on four public datasets (skin, pbc, bmc, chest).

## 1. Installation

From the root of this repository:

```bash
pip install -r requirements.txt
git clone https://github.com/facebookresearch/dinov3.git ../dinov3 && pip install -e ../dinov3
```

Instead of installing DINOv3 you can pass the path of the clone with `--encoder-repo ../dinov3` (or
`encoder_repo:` in the configs), and the model is then loaded with `torch.hub.load(..., source="local")`.

## 2. DINOv3 weights

DINOv3 is not included. Request the ViT-B/16 (LVD-1689M) weights from Meta through the download form linked in
the [DINOv3 repository](https://github.com/facebookresearch/dinov3) and place the file at

```
weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
```

The Hugging Face copy (`facebook/dinov3-vitb16-pretrain-lvd1689m`, a folder with `model.safetensors`) works too.
Pass either path with `--encoder-weights`.

## 3. Datasets

Each dataset becomes `data/<name>/{train,validate,test}.hdf5`. The scripts reproduce the splits used in the
paper. Download links and the expected raw layout are in each script's header.

| name | data | command |
|---|---|---|
| skin | [ISIC 2018 Task 3](https://challenge.isic-archive.com/data/#2018) + [ISIC 2019 metadata](https://isic-challenge-data.s3.amazonaws.com/2019/ISIC_2019_Training_Metadata.csv) | `python data_prep/prepare_skin.py --raw <ISIC2018 dir> --lesion-metadata ISIC_2019_Training_Metadata.csv --out data/skin` |
| pbc | [Peripheral blood cells](https://data.mendeley.com/datasets/snkd93bnjr/1) | `python data_prep/prepare_pbc.py --raw PBC_dataset_normal_DIB --out data/pbc` |
| bmc | [Bone marrow cytomorphology](https://doi.org/10.7937/TCIA.AXH3-T579) | `python data_prep/prepare_bmc.py --raw bone_marrow_cell_dataset --out data/bmc` |
| chest | [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) | `python data_prep/prepare_chest.py --raw <ChestX-ray14 dir> --out data/chest` |

HDF5 layout: `images` uint8 [N, H, W, 3] (chest [N, 256, 256, 1]), `labels` int32 [N] (chest uint8 [N, 15]
multi-hot, 'No Finding' first, dropped at load time), `paths` str [N]. Class order: `ddxbasis/data.py`.

## 4. Stage 1, concept bottleneck

Two phases per seed: phase 1 trains the slots, decoders and linear per-layer heads, phase 2 adds the presences and
non-negative heads. Example for skin (replace `skin` by `pbc`, `bmc` or `chest`):

```bash
for s in 42 43 44; do
  python train_bottleneck.py --config configs/skin/bottleneck_phase1.yaml --seed $s
  python train_bottleneck.py --config configs/skin/bottleneck_phase2.yaml --seed $s
done
```

Checkpoints go to `outputs/skin/bottleneck_phase1_seed42.pt` and `outputs/skin/bottleneck_seed42.pt`.
Training needs one 24 GB GPU. With the same seed, GPU and library versions, training is bit-for-bit repeatable.

## 5. Stage 2, concept basis

Cache the concept features of each bottleneck, then learn the bases of the three seeds jointly:

```bash
for s in 42 43 44; do python build_basis_cache.py --config configs/skin/basis.yaml --seed $s; done
python train_basis.py --config configs/skin/basis.yaml
```

The basis checkpoint `outputs/skin/basis.pt` holds one basis per bottleneck seed. Unlike stage 1, stage 2
uses CUDA atomic additions, so repeated runs agree to about 1e-7 relative rather than bit for bit.

## 6. Evaluation

```bash
python evaluate.py --checkpoint outputs/skin/bottleneck_seed42.pt --data-root data/skin
python evaluate_basis.py --config configs/skin/basis.yaml --checkpoint outputs/skin/basis.pt
```

`evaluate.py` prints the score of every layer, of the 12-layer logit sum (the prediction) and of the
mean-probability vote: balanced accuracy, or the macro AUROC over the 14 findings for chest.
`evaluate_basis.py` prints the basis score, its exactness against the bottleneck logit sum, the token R² of the
content codes and the number of axes that carry 80% of each decision margin.

## 7. Single-image inference

```bash
python predict.py --dataset skin --image path/to/image.jpg --bottleneck checkpoints/skin_bottleneck_seed42.pt \
    --basis checkpoints/skin_basis.pt --save-maps --out outputs/predict
```

It prints the prediction, the class probabilities (findings above `--threshold` for chest), the logits of the 12
layers for the predicted class and the runner-up, the top concepts by evidence and, with `--basis`, the per-axis
evidence, margins and positions with a check that the axis margins sum to the logit margin. `--save-maps` writes
the regions of the top concepts and the margin map of the deciding axis as PNG overlays plus a JSON. Use
`--device cpu` without a GPU. The notebook `notebooks/inference_demo.ipynb` walks through the same steps with plots.

## 8. Pretrained checkpoints

Pretrained checkpoints will be released on Hugging Face. Until then, train them with the commands above.
`export_checkpoint.py` turns a training checkpoint into a release file (`--inference-only` drops the decoders) or
a Hugging Face style folder (`--folder`, `model.safetensors` + `config.json`). Every script accepts either form.

## 9. Repository layout

```
ddxbasis/            package: encoder loading, bottleneck model and losses, data and transforms,
                     concept basis, evaluation, single-image explanation
configs/<dataset>/   bottleneck_phase1.yaml, bottleneck_phase2.yaml, basis.yaml
data_prep/           one HDF5 builder per dataset
train_bottleneck.py  stage 1 training (phase 1 or 2)
build_basis_cache.py concept features of a bottleneck for stage 2
train_basis.py       stage 2 training
evaluate.py          bottleneck scores
evaluate_basis.py    basis scores and exactness
predict.py           single-image prediction and decomposition
export_checkpoint.py release export (.pt or Hugging Face folder)
notebooks/           inference demo
```

## Acknowledgements

This work was supported by the Gates Foundation [INV-077759 and INV-095603]. The conclusions and opinions
expressed in this work are those of the authors alone and shall not be attributed to the Foundation.

## Citation

```bibtex
@article{huang2026ddxbasis,
  title={DDxBasis: Explaining Frozen Foundation Encoder-based Medical Classification by Exact Differential Diagnosis},
  author={Huang, Luojie and McKay, Gregory N. and Durr, Nicholas J.},
  journal={arXiv preprint arXiv:2611.33358},
  year={2026}
}
```

## License

The code is released under the MIT License ([LICENSE](LICENSE)), copyright DurrLab@Johns Hopkins University.
The trained checkpoints, when released, are licensed under CC BY-NC 4.0 ([MODEL_LICENSE.md](MODEL_LICENSE.md)).
DINOv3 is not included and is used under Meta's DINOv3 License
(https://ai.meta.com/resources/models-and-libraries/dinov3-license), which users accept when downloading the
weights. Each dataset keeps its own license and terms (ISIC 2018 / HAM10000 is CC BY-NC 4.0), and users must
obtain the data from the original sources.
