# 📌 HISTAI Exclusion

The SlideBench-VQA answers in [`SlideBench-VQA-Histai.csv`](https://huggingface.co/datasets/General-Medical-AI/SlideChat/blob/main/SlideBench-VQA-Histai.csv) frequently contradict the corresponding conclusion in the [HISTAI metadata](https://huggingface.co/datasets/histai/HISTAI-metadata).
Each case below shows the Question, Options and Answer from the CSV and the `conclusion` field from the metadata.

#### Breast: `HISTAI-breast/case_0872`

- **Question**: Does the lesion show smooth borders, organized architecture, and no nuclear atypia?
- **Options**: A Benign tumor / B Malignant carcinoma / C Benign non-neoplastic disease
- **Answer**: A (Benign tumor)
- **conclusion (HISTAI metadata)**: Invasive carcinoma of the breast, NOS, G1. pT1b R1. Luminal A.

#### Colorectum: `HISTAI-colorectal-b2/case_16`

- **Question**: Which colorectal pathology is demonstrated in this image?
- **Options**: A Malignant carcinoma / B Benign tumor / C Inflammatory diseases
- **Answer**: B (Benign tumor)
- **conclusion (HISTAI metadata)**: Low-grade rectal adenocarcinoma.

#### Skin: `HISTAI-skin-b1/case_0731`

- **Question**: What is the most suitable diagnosis for this pathology sample?
- **Options**: A BCC / B Benign melanocytic nevus / C Malignant melanoma
- **Answer**: B (Benign melanocytic nevus)
- **conclusion (HISTAI metadata)**: Superficial spreading melanoma of the skin of the back, pT1a.
