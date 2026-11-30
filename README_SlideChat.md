# SlideChat

## 📦 Model Weights

```bash
cd ./Models/
git clone https://huggingface.co/General-Medical-AI/SlideChat_Weight
git clone https://huggingface.co/Qwen/Qwen2.5-7B-Instruct
git clone https://huggingface.co/MahmoodLab/CONCH
```

### Checkpoint Merging

```bash
CUDA_VISIBLE_DEVICES=0 python SlideBench/convert_checkpoint.py \
    ./Models/SlideChat_Weight/stage2_pth/ \
    ./Models/SlideChat_Weight/stage2_pth/slidechat_merged.pt
```

## 🚀 Evaluation

### SlideBench-VQA (BCNB)

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=./SlideBench python test_SlideChat.py SlideBench/xtuner/configs/slidechat/stage_2.py \
    --checkpoint ./Models/SlideChat_Weight/stage2_pth/slidechat_merged.pt \
    --llm_name_or_path ./Models/Qwen2.5-7B-Instruct/ \
    --conch_checkpoint ./Models/CONCH/pytorch_model.bin \
    --test_slide_csv ./data/SlideBench-VQA-BCNB.csv \
    --slide_dir ./Datasets/BCNB/WSIs/ \
    --slide_ext .jpg \
    --cache_dir ./results/SlideChat_BCNB/wsi_cache \
    --work_dir ./results/SlideChat_BCNB/work_dirs \
    --test_output_csv ./results/SlideChat_BCNB/output.csv
```

### SlideBench-VQA (CPTAC)

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=./SlideBench python test_SlideChat.py SlideBench/xtuner/configs/slidechat/stage_2.py \
    --checkpoint ./Models/SlideChat_Weight/stage2_pth/slidechat_merged.pt \
    --llm_name_or_path ./Models/Qwen2.5-7B-Instruct/ \
    --conch_checkpoint ./Models/CONCH/pytorch_model.bin \
    --test_slide_csv ./data/SlideBench-VQA-CPTAC.csv \
    --slide_dir ./Datasets/CPTAC/ \
    --slide_ext .svs \
    --cache_dir ./results/SlideChat_CPTAC/wsi_cache \
    --work_dir ./results/SlideChat_CPTAC/work_dirs \
    --test_output_csv ./results/SlideChat_CPTAC/output.csv
```
