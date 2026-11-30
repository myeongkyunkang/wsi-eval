# 📌 CPTAC CM Exclusion

We checked the answers in [`SlideBench-VQA-CPTAC.csv`](data/SlideBench-VQA-CPTAC.csv) against the `Tumor_Histological_Type` field in the TCIA CPTAC pathology metadata ([`cptac_metadata_07-09-2024.csv`](https://pathdb.cancerimagingarchive.net/system/files/collectionmetadata/202407/cptac_metadata_07-09-2024.csv)). The metadata uses the `Subtype:` prefix for `Amelanotic melanoma`, `Nodular melanoma`, and `Epithelioid cell melanoma`. For slides with one of the listed subtypes, both `Malignant melanoma` and the corresponding subtype are valid answer options. We therefore exclude CM because its answer options are not mutually exclusive.

## 📊 Class Distribution

Number of cases and slides per class in [`SlideBench-VQA-CPTAC.csv`](data/SlideBench-VQA-CPTAC.csv).

| Cohort | Class | Cases | Slides |
|---|---|---:|---:|
| CM | Malignant melanoma | 18 | 47 |
| CM | Amelanotic melanoma | 3 | 6 |
| CM | Nodular melanoma | 2 | 5 |
| CM | Epithelioid cell melanoma | 1 | 2 |
| | | | |
| LSCC | Squamous cell carcinoma | 42 | 50 |
| LSCC | Adenosquamous carcinoma | 2 | 4 |
| LSCC | Solid adenocarcinoma | 1 | 4 |
| LSCC | Spindle cell carcinoma | 1 | 2 |
| | | | |
| LUAD | Acinar adenocarcinoma | 12 | 31 |
| LUAD | Solid adenocarcinoma | 6 | 19 |
| LUAD | Adenosquamous carcinoma | 3 | 5 |
| LUAD | Colloid adenocarcinoma | 3 | 5 |
| | | | |
| UCEC | Endometrioid carcinoma | 23 | 36 |
| UCEC | Serous carcinoma | 9 | 19 |
| UCEC | Clear cell carcinoma | 2 | 2 |
| UCEC | Mucinous carcinoma | 1 | 3 |
