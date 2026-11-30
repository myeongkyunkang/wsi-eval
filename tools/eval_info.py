# ===== Columns & labels =====

OPTION_COLS = ["A", "B", "C", "D"]
ANSWER_COL = "Answer"
PRED_COL = "Output"
TASK_COL = "Task"

UNPARSED_LABEL = "Unparsed"
OVERALL_CLASS = "Overall (Macro Avg)"

METRIC_COLS = [
    "Reported Accuracy",
    "Majority Class",
    "Accuracy",
    "Balanced Accuracy",
    "Random Guess",
    "Balanced Accuracy Gain",
    "Macro F1",
    "Weighted Kappa",
    "Sensitivity",
    "Specificity",
    "Positive Predictive Value",
    "Negative Predictive Value",
]

# ===== Datasets & methods =====

BASE_METHODS = ["SlideChat", "WSI-LLaVA", "WSI-VQA"]

# ref_csv: Task/Tumor of each question; truth_csv: ground truth table (BCNB); exclude_tasks: tasks left out of the evaluation
DATASET_CONFIG = {
    "BCNB": dict(ref_csv="SlideBench-VQA-BCNB.csv", group_col=TASK_COL, truth_csv="patient-clinical-data.xlsx"),
    "CPTAC": dict(ref_csv="SlideBench-VQA-CPTAC.csv", group_col="Tumor", exclude_tasks=["CM"]),
}

# ===== Accuracy reported in the papers =====

REPORTED_SLIDECHAT_ACCURACY = {
    # BCNB (per Task)
    "Tumor": 0.894,
    "ER": 0.791,
    "PR": 0.703,
    "HER2": 0.768,

    # CPTAC (per Tumor)
    "CM": 0.487,
    "LSCC": 0.681,
    "LUAD": 0.418,
    "UCEC": 0.482,
}

REPORTED_WSI_LLAVA_ACCURACY = {
    # BCNB (per Task)
    "Tumor": 0.905,
    "Histological grading": 0.463,
    "Molecular subtype": 0.292,
}

# ===== BCNB =====

BCNB_TASK_ORDER = ["Tumor", "ER", "PR", "HER2", "HER2 Expression", "Molecular subtype", "Histological grading"]

# Task -> column of patient-clinical-data.xlsx
BCNB_CLINICAL_COLS = {
    "Tumor": "Tumour Type",
    "ER": "ER",
    "PR": "PR",
    "HER2": "HER2",
    "HER2 Expression": "HER2 Expression",
    "Molecular subtype": "Molecular subtype",
    "Histological grading": "Histological grading",
}

# option wording in VQA csv -> wording in xlsx
BCNB_LABEL_ALIASES = {"Tumor": {"Other": "Other type"}}

# weighted kappa tasks
BCNB_ORDINAL_TASKS = ["HER2 Expression", "Histological grading"]

BCNB_CLASS_ORDER = {
    "ER": ["Positive", "Negative"],
    "PR": ["Positive", "Negative"],
    "HER2": ["Positive", "Negative"],
    "HER2 Expression": ["0", "1+", "2+", "3+"],
    "Histological grading": ["1", "2", "3"],
    "Molecular subtype": ["Luminal A", "Luminal B", "HER2(+)", "Triple negative"],
}
