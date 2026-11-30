# WSI-Eval

This is the official repository for "**Accuracy on imbalanced whole-slide image benchmarks overstates the diagnostic ability of pathology vision–language models**".

## 📖 Overview

We re-evaluate three WSI-based vision–language models (VLMs) on BCNB and CPTAC data from SlideBench-VQA. We compare accuracy with the majority-class baseline and balanced accuracy with the random-guess baseline.

## 🚀 VLM Re-evaluation

| Model     | README                                         |
|-----------|------------------------------------------------|
| WSI-VQA   | [README_WSI-VQA.md](README_WSI-VQA.md)         |
| WSI-LLaVA | [README_WSI-LLaVA.md](README_WSI-LLaVA.md)     |
| SlideChat | [README_SlideChat.md](README_SlideChat.md)     |

## ⚖️ Conventional Model Comparison

We train an attention-based multiple-instance learning model (ABMIL) on TCGA-BRCA and evaluate it on the BCNB breast tumor type task.

| Model | README                             |
|-------|------------------------------------|
| ABMIL | [README_ABMIL.md](README_ABMIL.md) |

## 📊 Classification Performance

Compute classification metrics from the per-slide predictions of WSI-VQA, WSI-LLaVA, and SlideChat.

```bash
python tools/eval_output.py --results_dir ./results --data_dir ./data
```

## 🔬 Data

Download [BCNB](https://github.com/bupt-ai-cz/BALNMP/blob/main/download_dataset.md) slides into `Datasets/BCNB/WSIs/`, and TCGA-BRCA slides into `Datasets/TCGA/BRCA/` from the [GDC Data Portal](https://portal.gdc.cancer.gov/). For CPTAC slides, run:

```bash
python tools/download_cptac.py --csv data/SlideBench-VQA-CPTAC.csv --out_dir ./Datasets/CPTAC
```

For annotations, see [data/README.md](data/README.md).

## 📂 Directories

Expected layout:

```
.
├── Datasets/   # slides
├── Models/     # model weights
├── results/    # outputs
└── data/       # annotations
```

## ⚙️ Environment Setup

    # create env
    conda create -n wsieval python=3.10 -y
    source activate wsieval
    uv pip install -r requirements.txt
    uv pip install flash-attn --no-build-isolation

## 📌 Excluded Data

| Data     | README                               |
|----------|--------------------------------------|
| CPTAC CM | [README_CPTAC.md](README_CPTAC.md)   |
| HISTAI   | [README_HISTAI.md](README_HISTAI.md) |

## 🙏 Acknowledgements

Thanks to the works below for their implementations, which were useful for this work:
[WSI-VQA](https://github.com/cpystan/WSI-VQA), [WSI-LLaVA](https://github.com/XinhengLyu/WSI-LLaVA), [SlideChat](https://github.com/uni-medical/SlideChat), [CLAM](https://github.com/mahmoodlab/CLAM), [Prov-GigaPath](https://github.com/prov-gigapath/prov-gigapath), and [TRIDENT](https://github.com/mahmoodlab/TRIDENT).

Code from each repository remains subject to its original license.
