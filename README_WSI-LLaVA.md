# WSI-LLaVA

## 📦 Model Weights

```bash
cd ./Models/
git clone https://huggingface.co/Lucas-yuc/wsi-llava-v1.5-7b-e1
git clone https://huggingface.co/prov-gigapath/prov-gigapath
```

## 🧩 Preprocessing

### BCNB

```bash
# run preprocessing
CUDA_VISIBLE_DEVICES=0 python gigapath/preprocess_gigapath.py \
    --wsi_dir ./Datasets/BCNB/WSIs/ \
    --out_dir ./results/gigapath_bcnb \
    --tile_encoder_ckpt ./Models/prov-gigapath/pytorch_model.bin \
    --slide_encoder_ckpt ./Models/prov-gigapath/slide_encoder.pth \
    --ext .jpg \
    --level 0 --tile_size 256 \
    --order yx
```

### CPTAC

```bash
python tools/symlink_slides.py \
    --csv data/SlideBench-VQA-CPTAC.csv \
    --slide_dir ./Datasets/CPTAC/ \
    --out_dir ./results/gigapath_cptac/CPTAC_symlink \
    --ext .svs

# run preprocessing
CUDA_VISIBLE_DEVICES=0 python gigapath/preprocess_gigapath.py \
    --wsi_dir ./results/gigapath_cptac/CPTAC_symlink/ \
    --out_dir ./results/gigapath_cptac \
    --tile_encoder_ckpt ./Models/prov-gigapath/pytorch_model.bin \
    --slide_encoder_ckpt ./Models/prov-gigapath/slide_encoder.pth \
    --ext .svs \
    --level 0 --tile_size 256 \
    --order yx
```

### Preprocessing Notes

1. The original WSI-LLaVA preprocessing magnification is unspecified. TRIDENT may still have been in early development or may not yet have existed when WSI-LLaVA was released. The original WSI-LLaVA preprocessing was therefore likely based on the Prov-GigaPath demo (`tile_one_slide(..., level=1)`).
2. The Prov-GigaPath demo states that the model was trained on slides preprocessed at 0.5 µm per pixel (20×) and recommends choosing the slide level accordingly. The example uses `level=1`.
3. For the 40× TCGA slides, `level=1` in the Prov-GigaPath demo yields patches at 10× (approximately 1.0 µm per pixel). Achieving 20× would have required changing the code to read from `level=0` and extract patches at 20×.
4. For slides without magnification metadata, such as BCNB, the original pipeline likely used `level=0`, which we assume corresponds to 20×.
5. The Prov-GigaPath demo reads patches in file-system order via `os.listdir`. If WSI-LLaVA used the same ordering, the patch order could vary across machines and affect both LongNet and 576-token pooling, so exact reproduction could not be guaranteed. We use a fixed `(y, x)` order, following TRIDENT's row-major patch order.
6. The Prov-GigaPath demo uses the last slide encoder output (`[-1]`). TRIDENT uses `[11]`, one layer earlier. We use the last layer.
7. We follow WSI-LLaVA's changes to `LongNetViT.forward` for 576-token pooling and zero padding to a shape of `(576, 1024)`.
8. In our evaluation, we extract 256 × 256 pixel patches at 20×, use Otsu thresholding with an occupancy threshold of 0.1, and apply 576-token pooling with zero padding. We use a fixed `(y, x)` patch order.

We assume 20× magnification at level 0 for BCNB and verified 20× for all CPTAC slides used in the evaluation.

## 🚀 Evaluation

On BCNB, we omit the answer options (`--open_ended`) and map free-text responses to the answer options by string matching. On CPTAC, we provide the answer options in the original SlideBench-VQA order and use the model response directly as the predicted option.

### SlideBench-VQA (BCNB)

```bash
export HF_HOME=./Models/cache/torch
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=./WSI-LLaVA python test_WSI-LLaVA.py \
    --model-path ./Models/wsi-llava-v1.5-7b-e1/ \
    --feature_dir ./results/gigapath_bcnb/pt/ \
    --test_slide_csv data/SlideBench-VQA-BCNB.csv \
    --test_output_csv ./results/WSI-LLaVA_BCNB_open/output.csv \
    --conv-mode llava_v1 \
    --open_ended \
    --temperature 0.2
```

### SlideBench-VQA (CPTAC)

```bash
export HF_HOME=./Models/cache/torch
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=./WSI-LLaVA python test_WSI-LLaVA.py \
    --model-path ./Models/wsi-llava-v1.5-7b-e1/ \
    --feature_dir ./results/gigapath_cptac/pt/ \
    --test_slide_csv data/SlideBench-VQA-CPTAC.csv \
    --test_output_csv ./results/WSI-LLaVA_CPTAC/output.csv \
    --conv-mode llava_v1 \
    --temperature 0.2
```
