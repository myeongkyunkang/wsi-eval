# WSI-Eval

[![Project Page](https://img.shields.io/badge/🌐-Project%20Page-blue)](https://myeongkyunkang.github.io/wsi-eval-page/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.08448-b31b1b.svg)](https://arxiv.org/abs/2612.08448)

This is the official repository for "**Accuracy on imbalanced whole-slide image benchmarks overstates the diagnostic ability of pathology vision-language models**".

## 📖 Overview

Multiple-choice visual question answering benchmarks, such as SlideBench-VQA, have become the standard for evaluating pathology vision-language models (VLMs) on whole-slide images (WSIs), with at least 18 studies reporting accuracy on these tasks between 2025 and 2026. However, many tasks in these benchmarks are severely class-imbalanced. Therefore, comparing models by raw accuracy alone cannot reliably separate true diagnostic capability from majority-class bias. We re-evaluate three WSI-based VLMs on breast, lung, and endometrial cancer tasks, benchmarking accuracy and balanced accuracy against the majority-class and random-guess baselines, respectively. The results reveal that high accuracy often reflects majority-class predictions, model rankings can reverse between metrics, and balanced accuracy gains over random guessing remain marginal in most tasks. Strikingly, on the three-class breast tumor type task, one VLM predicted the majority class for every slide, achieving 90.5% accuracy despite a balanced accuracy of 33.3%, equal to random guessing. Because relying on misleading benchmarks risks mistaking statistical shortcuts for clinical readiness, moving beyond an illusion of progress requires adopting imbalance-aware metrics (such as balanced accuracy) to ensure pathology VLMs reflect genuine diagnostic utility.

<div align="center">
  <img src="assets/overview.jpg" alt="overview" width="800">
  <p><em>Class imbalance and model performance on SlideBench-VQA. <b>a</b>, Class distributions for five tasks evaluated on slides from the Early Breast Cancer Core-Needle Biopsy WSI (BCNB) dataset and the Clinical Proteomic Tumor Analysis Consortium (CPTAC). Parentheses show the number of classes, and values to the right of the bars show majority-class percentages. <b>b</b>,<b>c</b>, For each task, accuracy and balanced accuracy of the three WSI-based VLMs are shown alongside the majority-class and random-guess baselines, respectively. Non-VLM markers show results for an attention-based multiple-instance learning model (ABMIL) evaluated only on the breast tumor type task.</em></p>
</div>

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

## 📝 Citation

If you find this work useful in your research, please cite

```
@article{kang2026accuracy,
  title={Accuracy on imbalanced whole-slide image benchmarks overstates the diagnostic ability of pathology vision-language models},
  author={Kang, Myeongkyun and Zhao, Beidi and Huang, Gexin and Ma, Jun and Bashashati, Ali and Gao, Zu-hua and Li, Xiaoxiao},
  journal={arXiv preprint arXiv:2612.08448},
  year={2026}
}
```
