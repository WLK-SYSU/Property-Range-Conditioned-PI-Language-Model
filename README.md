# Inverse Design of Polyimides via Property Range Conditioning of the Domain-Specific Language Model

**Lingkai Weng, Zhilang Zhuo, Zhijie Feng, Wenjia Huo and Wenduo Chen**

[Training notebook](code/Training.ipynb) · [Training script](code/train.py) · [Datasets](#datasets-and-splits) · [Tg bins](#tg-bins-and-prompts) · [Vocabulary](#character-vocabulary)

We train MolT5 to generate polyimide (PI) repeat units as polymer SMILES (p-SMILES) for a target glass transition temperature (T<sub>g</sub>) range. [[1]](#references) For example, `gen:B11:` requests candidates for 390–470 °C. Each candidate’s actual T<sub>g</sub> requires independent evaluation. [[1]](#references)

[![Figure 1. MolT5-base is adapted to 16,894 PI sequences, then fine-tuned on 459 experimental records divided into 12 Tg bins.](image/Figure.png)](image/Figure.png)

**Figure 1.** (a) Domain adaptation and property conditioning. (b) PI1M subset selection and tokenization. (c) Encoder–decoder training. (d) Distribution of experimental T<sub>g</sub> values across 12 bins. [[1]](#references)

The code covers training from curated inputs through checkpoint selection. The manuscript describes subsequent molecular generation, screening and experimental testing. [[1]](#references)

## Quick start

Run the commands from the repository root in a Python 3.9 environment. Both checks run without pretrained weights. For the original GPU build, see [Environment](#environment) before installation.

```bash
python -m pip install -r code/requirements.txt
python code/train.py check
python code/train.py smoke
```

- `check` reconstructs the row splits, token IDs and T<sub>g</sub> labels. It compares them with the files distributed here.
- `smoke` trains a small, randomly initialized T5 on the CPU for one epoch per stage. It uses four training rows and two validation rows per stage to test checkpoint saving and reloading.

The [Jupyter notebook](code/Training.ipynb) displays the vocabulary, bins and prompts. Full training is off by default. To install the notebook interface, run `python -m pip install notebook==7.5.2` in the same environment.

### Full training

Run `git lfs pull` in a Git LFS clone. For a source archive without weights, download `pytorch_model.bin` from [MolT5-base](https://huggingface.co/laituan245/molt5-base/tree/main) and place it beside [config.json](model/molT5_base_model/main/config.json). This suffices for `both` and `domain`. Running `conditional` alone requires the trained stage 1 weights.

| Command | Starting point | Result |
| --- | --- | --- |
| `python code/train.py both` | MolT5-base | Train stage 1, reload its best checkpoint and train stage 2 |
| `python code/train.py domain` | MolT5-base | Train only the PI language model |
| `python code/train.py conditional` | [Supplied PI language model](model/PI_language_model__best) | Train only the T<sub>g</sub>-conditioned model |

Each stage writes settings and a data checksum (`run.json`), row assignments (`split.csv`), losses (`history.csv`) and the best checkpoint (`best/`) under `runs/`. The [reference conditional model](model/property_conditioned_PI_generative_model_best) stays unchanged.

## Datasets and splits

| Stage | Input and columns | Rows | Training | Validation | Row assignments |
| --- | --- | ---: | ---: | ---: | --- |
| 1 · Domain adaptation | [PI1M subset](data/PI1M_Polyimides_16894.csv) · `SMILES` | 16,894 | 16,050 | 844 | [Stage 1 split](data/metadata/domain_split.csv) |
| 2 · Property conditioning | [PI–Tg](data/polyimide_p-smiles_Tg_DSC_459.csv) · `NO`, `SMILES`, `Property` (°C) | 459 | 414 | 45 | [Stage 2 split](data/metadata/pi_tg_split.csv) |

**Stage 1.** The training corpus is the subset of [PI1M](https://github.com/RUIMINMA1996/PI1M) selected for five-membered imide rings. The database authors specify academic use. [[1]](#references) [[2]](#references) The loader strips whitespace, removes empty and duplicate strings, and retains sequences of up to 165 characters.

**Stage 2.** Section S1 of the Supporting Materials lists the sources of the experimental T<sub>g</sub> values. [[1]](#references) The 459 pairs contain 458 distinct p-SMILES strings. Records `NO=536` and `NO=801` share one string and have different temperatures. Both remain in the training set.

**Split rule.** Each stage uses its own `torch.randperm` with seed 42. The last 5% of stage 1 rows and 10% of stage 2 rows form the validation sets, rounding the counts down. The split files count `source_row` from 1 after the CSV header. `split_order` gives the order before training batches are shuffled. The split is by row, without stratification or a separate test set.

## Character vocabulary

[Table S1 in machine-readable form](model/PI_language_model__best/vocab.json) · [Tokenizer and vocabulary construction](code/pi_tokenizer.py)

The tokenizer assigns IDs 0–3 to `[PAD]`, `[UNK]`, `[BOS]` and `[EOS]`. It combines the non-whitespace characters of the cleaned stage 1 corpus with ASCII letters, digits and the 15 symbols below. Sorting the resulting set gives 77 case-sensitive character IDs, shared by both stages. [[1]](#references)

```text
# % ( ) * + - . / : = @ [ \ ]
```

`*` marks a polymerization site. `[PAD]` also starts the decoder. `[BOS]` is reserved. Prompt spaces and semicolons map to `[UNK]`. [[1]](#references)

<details>
<summary>Show all 81 token IDs</summary>

| ID | Token | ID | Token | ID | Token |
| ---: | :---: | ---: | :---: | ---: | :---: |
| 0 | `[PAD]` | 27 | `B` | 54 | `]` |
| 1 | `[UNK]` | 28 | `C` | 55 | `a` |
| 2 | `[BOS]` | 29 | `D` | 56 | `b` |
| 3 | `[EOS]` | 30 | `E` | 57 | `c` |
| 4 | `#` | 31 | `F` | 58 | `d` |
| 5 | `%` | 32 | `G` | 59 | `e` |
| 6 | `(` | 33 | `H` | 60 | `f` |
| 7 | `)` | 34 | `I` | 61 | `g` |
| 8 | `*` | 35 | `J` | 62 | `h` |
| 9 | `+` | 36 | `K` | 63 | `i` |
| 10 | `-` | 37 | `L` | 64 | `j` |
| 11 | `.` | 38 | `M` | 65 | `k` |
| 12 | `/` | 39 | `N` | 66 | `l` |
| 13 | `0` | 40 | `O` | 67 | `m` |
| 14 | `1` | 41 | `P` | 68 | `n` |
| 15 | `2` | 42 | `Q` | 69 | `o` |
| 16 | `3` | 43 | `R` | 70 | `p` |
| 17 | `4` | 44 | `S` | 71 | `q` |
| 18 | `5` | 45 | `T` | 72 | `r` |
| 19 | `6` | 46 | `U` | 73 | `s` |
| 20 | `7` | 47 | `V` | 74 | `t` |
| 21 | `8` | 48 | `W` | 75 | `u` |
| 22 | `9` | 49 | `X` | 76 | `v` |
| 23 | `:` | 50 | `Y` | 77 | `w` |
| 24 | `=` | 51 | `Z` | 78 | `x` |
| 25 | `@` | 52 | `[` | 79 | `y` |
| 26 | `A` | 53 | `\` | 80 | `z` |

</details>

The encoder and decoder allow 32 and 176 tokens respectively, including `[EOS]`. The decoder therefore keeps at most 175 target characters. The [stage 2 split](data/metadata/pi_tg_split.csv) flags the 17 affected training rows. No validation targets were truncated.

## Tg bins and prompts

The training code applies `pandas.qcut` to all 459 experimental values **before splitting**, using quantiles at k/12 for k = 0, …, 12. Each interval includes its upper edge. The first includes the minimum. Tied measurements stay together, so bin counts vary. [[1]](#references)

Table S2 reports **observed ranges**. The [full-precision bin table](data/metadata/tg_bins.csv) also gives the interpolated quantile boundaries. [[1]](#references)

| Bin | Observed T<sub>g</sub> (°C) | Total | Training | Validation |
| --- | ---: | ---: | ---: | ---: |
| B00 | 132–220 | 39 | 34 | 5 |
| B01 | 221–244 | 40 | 35 | 5 |
| B02 | 245–259 | 36 | 33 | 3 |
| B03 | 259.5–274 | 41 | 36 | 5 |
| B04 | 275–287 | 38 | 38 | 0 |
| B05 | 287.8–298 | 37 | 34 | 3 |
| B06 | 299.74–314 | 37 | 32 | 5 |
| B07 | 316–330.944 | 38 | 34 | 4 |
| B08 | 331–354 | 38 | 34 | 4 |
| B09 | 355–371 | 39 | 35 | 4 |
| B10 | 371.684–388.153 | 37 | 32 | 5 |
| B11 | 390–470 | 39 | 37 | 2 |
| **Total** | **132–470** | **459** | **414** | **45** |

B04 has no validation rows in this split. The aggregate validation loss cannot establish performance for that bin alone.

The auxiliary temperature label is rounded down to a multiple of 5 °C. The 0.33 and 0.66 quantiles give the bands `low` (≤274 °C), `mid` (274 °C < T<sub>g</sub> ≤ 330 °C) and `high` (>330 °C). Both training and validation sample one of the following prompts on each access. [[1]](#references)

| Example for 354 °C (Table S3) | Sampling weight |
| --- | ---: |
| `gen:B08:` | 2 |
| `gen:B08:band=high:` | 1 |
| `gen:B08:tg=350:` | 1 |
| `gen:B08:tg=350:band=high:` | 2 |
| `generate psmiles bin B08 tg 350` | 1 |
| `tg=350;bin=B08;gen` | 1 |

## Training settings

Stage 1 resizes the [MolT5-base](https://huggingface.co/laituan245/molt5-base) embedding and output tables to 81 tokens. Both stages minimize character-level cross-entropy with padding excluded from the loss. [[1]](#references) [[3]](#references)

| Setting | Stage 1 | Stage 2 |
| --- | --- | --- |
| Encoder input | `generate psmiles` | Weighted prompts from Table S3 |
| Optimizer / weight decay | AdamW / 0.01 | AdamW / 0.01 |
| Learning rate | Peak 3 × 10⁻⁵ | Initial 3 × 10⁻⁵ |
| Schedule | Linear warm-up over 6% of steps, then linear decay | Halve on plateau, patience 4, minimum 3 × 10⁻⁶ |
| Batch size / gradient norm limit | 8 / 1.0 | 8 / 1.0 |
| Maximum epochs / early stopping patience | 30 / 5 | 120 / 12 |
| Required decrease in validation loss | >0 | >10⁻⁶ |

Stage 2 resets the learning rate once to 10⁻⁵ after eight consecutive epochs without improvement and restarts the early stopping counter. Each epoch reports the mean of the batch losses. Stage 2 starts from the best stage 1 validation checkpoint.

The training script seeds Python, NumPy and PyTorch with 42 by default. The prompt sampler uses the same seed. `--seed` changes training and prompt sampling while the split seed stays fixed at 42. Training runs on different devices may yield different weights.

## Environment

The recorded environment used Python 3.9.25, PyTorch 2.3.1+cu118, CUDA 11.8, Transformers 4.40.0, NumPy 1.26.3 and pandas 2.3.3. [[1]](#references) The [installation requirements](code/requirements.txt) cover training. The [complete environment record](code/environment.txt) lists package versions and builds from Supporting Materials, Section S2, including the optional Jupyter environment.

To match the CUDA build, install PyTorch before the training dependencies, following the [PyTorch 2.3.1 instructions](https://pytorch.org/get-started/previous-versions/#v231).

```bash
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r code/requirements.txt
```

## References

[1] Lingkai Weng, Zhilang Zhuo, Zhijie Feng, Wenjia Huo and Wenduo Chen. *Inverse Design of Polyimides via Property Range Conditioning of the Domain-Specific Language Model*. Study materials (uploaded manuscript and Supporting Materials, Sections S1–S2 and Tables S1–S3). [Figure 1](image/Figure.png) · [Training data](data/)

[2] Ruimin Ma and Tengfei Luo. PI1M: A Benchmark Database for Polymer Informatics. *Journal of Chemical Information and Modeling* **60**(10), 4684–4690 (2020). [DOI 10.1021/acs.jcim.0c00726](https://doi.org/10.1021/acs.jcim.0c00726)

[3] Carl Edwards, Tuan Lai, Kevin Ros, Garrett Honke, Kyunghyun Cho and Heng Ji. Translation between Molecules and Natural Language. *Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing*, 375–413 (2022). [DOI 10.18653/v1/2022.emnlp-main.26](https://aclanthology.org/2022.emnlp-main.26/)
