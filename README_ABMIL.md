# ABMIL

## 📦 Model Weights

```bash
cd ./Models/
git clone https://huggingface.co/MahmoodLab/UNI2-h
```

## 🧩 Preprocessing

### TCGA-BRCA

```bash
# Some TCGA-BRCA slides have no MPP in their metadata (e.g. TCGA-OL-A5RU-01Z-00-DX1);
# for those we assume level 0 is 20x (mpp=0.5) and print them.
python -c "import csv, glob, os
import openslide
wsi_dir = './Datasets/TCGA/BRCA'
from tools.wsi_vqa_ids import WSI_VQA_TRAIN_IDS, WSI_VQA_VAL_IDS, WSI_VQA_TEST_IDS
os.makedirs('./results', exist_ok=True)
with open('./results/tcga_brca_slides.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['wsi', 'mpp'])
    for p in sorted(glob.glob(wsi_dir + '/*/*.svs')):
        fn = os.path.basename(p)
        if '-'.join(fn.split('-')[:3]) in WSI_VQA_TRAIN_IDS + WSI_VQA_VAL_IDS + WSI_VQA_TEST_IDS:
            props = openslide.OpenSlide(p).properties
            if 'openslide.mpp-x' in props:
                mpp = (float(props['openslide.mpp-x']) + float(props['openslide.mpp-y'])) / 2
            else:
                mpp = 0.5
                print('no mpp, assuming 0.5:', fn)
            w.writerow([os.path.relpath(p, wsi_dir), mpp])"

# run preprocessing
export TRIDENT_HOME=./Models/cache/trident
export TORCH_HOME=./Models/cache/torch
export HF_HOME=./Models/cache/torch
ulimit -n 65536
CUDA_VISIBLE_DEVICES=0 python _run_batch_of_slides.py --task all \
    --wsi_dir ./Datasets/TCGA/BRCA \
    --job_dir ./results/trident_uni2h_tcga \
    --patch_encoder uni_v2 \
    --patch_encoder_ckpt_path ./Models/UNI2-h/pytorch_model.bin \
    --mag 20 --patch_size 256 \
    --custom_list_of_wsis ./results/tcga_brca_slides.csv
```

### BCNB

```bash
python -c "import os, csv
wsi_dir = './Datasets/BCNB/WSIs/'
os.makedirs('./results', exist_ok=True)
with open('./results/bcnb_slides.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['wsi', 'mpp'])
    for fn in sorted(os.listdir(wsi_dir)):
        if fn.lower().endswith('.jpg'):
            w.writerow([fn, 0.5])"

# run preprocessing
export TRIDENT_HOME=./Models/cache/trident
export TORCH_HOME=./Models/cache/torch
export HF_HOME=./Models/cache/torch
ulimit -n 65536
CUDA_VISIBLE_DEVICES=0 python _run_batch_of_slides.py --task all \
    --wsi_dir ./Datasets/BCNB/WSIs/ \
    --job_dir ./results/trident_uni2h_bcnb \
    --patch_encoder uni_v2 \
    --patch_encoder_ckpt_path ./Models/UNI2-h/pytorch_model.bin \
    --mag 20 --patch_size 256 \
    --custom_list_of_wsis ./results/bcnb_slides.csv
```

## 🚀 Training & Evaluation

```bash
for SEED in 42 43 44; do
    CUDA_VISIBLE_DEVICES=0 python test_ABMIL.py \
        --seed $SEED \
        --feature_dir ./results/trident_uni2h_tcga/20x_256px_0px_overlap \
        --bcnb_feature_dir ./results/trident_uni2h_bcnb/20x_256px_0px_overlap \
        --output_dir ./results/ABMIL_TCGA_tumor_seed$SEED
done
```
