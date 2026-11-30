# WSI-VQA

## 📦 Model Weights

Download the [released WSI-VQA checkpoint](https://drive.google.com/file/d/16Pp4qVI32se2h8nOpcY6Wbf_fTNviExz/view) and save it as `./Models/WSI-VQA/W2T_resnet.pth`.

## 🧩 Preprocessing

### BCNB

```bash
# Use the CLAM breast biopsy preset values below with Otsu thresholding enabled.
# https://github.com/mahmoodlab/CLAM/blob/master/presets/bwh_biopsy.csv
mkdir -p ./results/clam_resnet_10x_bcnb
(echo slide_id,sthresh,mthresh,close,use_otsu,a_t,a_h,max_n_holes,line_thickness; ls ./Datasets/BCNB/WSIs/ | grep -i '\.jpg$' | sed 's/$/,15,11,2,TRUE,1,1,2,50/') > ./results/clam_resnet_10x_bcnb/bcnb_slides.csv

# run preprocessing
export TORCH_HOME=./Models/cache/torch
export HF_HOME=./Models/cache/torch
python clam/create_patches_fp.py \
    --source ./Datasets/BCNB/WSIs/ \
    --save_dir ./results/clam_resnet_10x_bcnb \
    --patch_size 512 --step_size 512 --patch_level 0 --seg --patch --stitch \
    --process_list ./results/clam_resnet_10x_bcnb/bcnb_slides.csv
CUDA_VISIBLE_DEVICES=0 python clam/extract_features_fp.py \
    --data_h5_dir ./results/clam_resnet_10x_bcnb \
    --data_slide_dir ./Datasets/BCNB/WSIs/ \
    --csv_path ./results/clam_resnet_10x_bcnb/process_list_autogen.csv \
    --feat_dir ./results/clam_resnet_10x_bcnb/features \
    --slide_ext .jpg --batch_size 512
```

### CPTAC

```bash
python tools/symlink_slides.py \
    --csv data/SlideBench-VQA-CPTAC.csv \
    --slide_dir ./Datasets/CPTAC/ \
    --out_dir ./results/clam_resnet_10x_cptac/CPTAC_symlink \
    --ext .svs
mkdir -p ./results/clam_resnet_10x_cptac
(echo slide_id,sthresh,mthresh,close,use_otsu,a_t,a_h,max_n_holes,line_thickness; ls ./results/clam_resnet_10x_cptac/CPTAC_symlink/ | grep -i '\.svs$' | sed 's/$/,15,11,2,TRUE,1,1,2,50/') > ./results/clam_resnet_10x_cptac/cptac_slides.csv

# run preprocessing
export TORCH_HOME=./Models/cache/torch
export HF_HOME=./Models/cache/torch
python clam/create_patches_fp.py \
    --source ./results/clam_resnet_10x_cptac/CPTAC_symlink/ \
    --save_dir ./results/clam_resnet_10x_cptac \
    --patch_size 512 --step_size 512 --patch_level 0 --seg --patch --stitch \
    --process_list ./results/clam_resnet_10x_cptac/cptac_slides.csv
CUDA_VISIBLE_DEVICES=0 python clam/extract_features_fp.py \
    --data_h5_dir ./results/clam_resnet_10x_cptac \
    --data_slide_dir ./results/clam_resnet_10x_cptac/CPTAC_symlink/ \
    --csv_path ./results/clam_resnet_10x_cptac/process_list_autogen.csv \
    --feat_dir ./results/clam_resnet_10x_cptac/features \
    --slide_ext .svs --batch_size 512
```

### Preprocessing Notes

We checked the preprocessing pipeline against the [released feature file](https://github.com/cpystan/WSI-VQA/tree/master/dataset/WSI_features/) for the 40× SVS slide `TCGA-BH-A202-01Z-00-DX1.8CECDB74-5E6F-4CE8-B52C-A89E574F38FB`.

1. Using CLAM (`resnet50_trunc`) with 256 × 256 pixel patches, we extracted 43,800 patches at level 0 (40×) and 3,884 at level 1 (10×). Both the patch count and the feature values at level 1 matched those in the released file.
2. We assume 20× magnification at level 0 for BCNB and verified 20× for the CPTAC slides. At 20×, a 512 × 512 pixel patch covers the same tissue area as a 256 × 256 pixel patch at 10×. CLAM resizes the extracted patches to 224 × 224 pixels for the ResNet-50 patch encoder.

## 🚀 Evaluation

We replace each benchmark question with the corresponding question used during training and omit the answer options. We select the first answer option that appears in the free-text response. If none appears, we use `difflib` to select the option with the highest string similarity to the response.

### SlideBench-VQA (BCNB)

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=./WSI-VQA python test_WSI-VQA.py \
    --mode Test \
    --image_dir ./results/clam_resnet_10x_bcnb/features/pt_files \
    --ann_path data/SlideBench-VQA-BCNB.csv \
    --checkpoint_path ./Models/WSI-VQA/W2T_resnet.pth \
    --test_output_csv ./results/WSI-VQA_BCNB/output.csv \
    --output_dir ./results/WSI-VQA_BCNB
```

### SlideBench-VQA (CPTAC)

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=./WSI-VQA python test_WSI-VQA.py \
    --mode Test \
    --image_dir ./results/clam_resnet_10x_cptac/features/pt_files \
    --ann_path data/SlideBench-VQA-CPTAC.csv \
    --checkpoint_path ./Models/WSI-VQA/W2T_resnet.pth \
    --test_output_csv ./results/WSI-VQA_CPTAC/output.csv \
    --output_dir ./results/WSI-VQA_CPTAC
```
