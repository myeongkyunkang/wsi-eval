import argparse
import os

import pandas as pd

from eval_info import (ANSWER_COL, BASE_METHODS, BCNB_CLASS_ORDER, BCNB_CLINICAL_COLS, BCNB_LABEL_ALIASES, BCNB_ORDINAL_TASKS,
                       BCNB_TASK_ORDER, DATASET_CONFIG, METRIC_COLS, OPTION_COLS, OVERALL_CLASS, PRED_COL, REPORTED_SLIDECHAT_ACCURACY,
                       REPORTED_WSI_LLAVA_ACCURACY, TASK_COL, UNPARSED_LABEL)
from eval_metrics import compute_metrics, compute_per_class_metrics
from eval_utils import (get_option_text, get_pred_text, match_option_by_letter, match_option_by_similarity, match_option_by_text)


def make_metric_row(task_name, cls, **values):
    return {"Task": task_name, "Class": cls, **dict.fromkeys(METRIC_COLS), **values}


def compute_task_metrics(task_df, task_name, reported_accuracy):
    y_true = task_df["_true_text"]
    y_pred = task_df["_pred_text"]

    present = set(y_true) | set(y_pred)
    classes = [c for c in BCNB_CLASS_ORDER.get(task_name, []) if c in present]  # fixed order (kappa needs it for ordinal tasks)
    classes += sorted(present - set(classes))
    metrics = compute_metrics(y_true, y_pred, classes, ordinal=task_name in BCNB_ORDINAL_TASKS)
    per_class = compute_per_class_metrics(y_true, y_pred, classes)

    class_rows = [
        make_metric_row(task_name, cls, Sensitivity=per_class["sensitivity"][i], Specificity=per_class["specificity"][i],
                        **{"Positive Predictive Value": per_class["ppv"][i], "Negative Predictive Value": per_class["npv"][i]})
        for i, cls in enumerate(classes)
    ]

    random_guess = (1 / task_df[OPTION_COLS].notna().sum(axis=1)).mean()
    overall_row = make_metric_row(task_name, OVERALL_CLASS, **{
        "Reported Accuracy": reported_accuracy.get(task_name),
        "Majority Class": y_true.value_counts(normalize=True).max(),
        "Accuracy": metrics["acc"],
        "Balanced Accuracy": metrics["bacc"],
        "Random Guess": random_guess,
        "Balanced Accuracy Gain": metrics["bacc"] - random_guess,
        "Macro F1": metrics["macro_f1"],
        "Weighted Kappa": metrics.get("weighted_kappa"),
        "Sensitivity": metrics["macro_recall"],
        "Specificity": metrics["macro_specificity"],
        "Positive Predictive Value": metrics["macro_precision"],
        "Negative Predictive Value": metrics["macro_npv"],
    })

    return pd.DataFrame(class_rows + [overall_row])


def get_clinical_label(value):
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text


def apply_clinical_truth(df, truth_csv):
    clinical_df = pd.read_excel(truth_csv, dtype=str).set_index("Patient ID")
    clinical_df.index = clinical_df.index.astype(int)
    df["_true_text"] = [get_clinical_label(clinical_df.at[int(slide), BCNB_CLINICAL_COLS[task]]) for slide, task in zip(df["Slide"], df[TASK_COL])]
    aliases = [BCNB_LABEL_ALIASES.get(task, {}) for task in df[TASK_COL]]
    df["_pred_text"] = [alias.get(text, text) for text, alias in zip(df["_pred_text"], aliases)]
    return df


def load_predictions(output_csv, ref_csv, group_col, open_ended_text_match, truth_csv=None, exclude_tasks=()):
    df = pd.read_csv(output_csv)
    ref_df = pd.read_csv(ref_csv)
    keys = ["ID", "Slide"]
    df = df.merge(ref_df[keys + [group_col]].rename(columns={group_col: TASK_COL}), on=keys, how="left")
    missing = df[TASK_COL].isna().sum()
    if missing:
        print(f"Warning: {missing} row(s) could not be matched to a Task in {ref_csv} and will be dropped.")
        df = df.dropna(subset=[TASK_COL])
    if exclude_tasks:
        df = df[~df[TASK_COL].isin(exclude_tasks)]

    df["_true_text"] = df.apply(lambda row: get_option_text(row, row[ANSWER_COL]), axis=1)
    if open_ended_text_match:
        pred_letter = df.apply(match_option_by_text, axis=1).fillna(df.apply(match_option_by_similarity, axis=1))
    else:
        pred_letter = df[PRED_COL].apply(match_option_by_letter)
    if pred_letter.isna().any():
        print(f"Warning: could not parse a predicted letter for {pred_letter.isna().sum()} row(s); treating them as '{UNPARSED_LABEL}'.")
    df["_pred_text"] = [get_pred_text(row, letter) for (_, row), letter in zip(df.iterrows(), pred_letter)]
    return apply_clinical_truth(df, truth_csv) if truth_csv else df


def evaluate(output_csv, ref_csv, group_col=TASK_COL, open_ended_text_match=False, truth_csv=None, exclude_tasks=()):
    output_dir = os.path.dirname(os.path.abspath(output_csv))
    folder_name = os.path.basename(output_dir)
    df = load_predictions(output_csv, ref_csv, group_col, open_ended_text_match, truth_csv, exclude_tasks)
    reported_accuracy = (REPORTED_WSI_LLAVA_ACCURACY if "WSI-LLaVA" in folder_name
                         else REPORTED_SLIDECHAT_ACCURACY if "SlideChat" in folder_name else {})

    present = set(df[TASK_COL])
    tasks = [task for task in BCNB_TASK_ORDER if task in present] + sorted(present - set(BCNB_TASK_ORDER))
    metrics_df = pd.concat([compute_task_metrics(df[df[TASK_COL] == task], task, reported_accuracy) for task in tasks], ignore_index=True).round(6)
    print(metrics_df.to_string(index=False))
    metrics_df.to_csv(os.path.join(output_dir, "output_metrics.csv"), index=False)
    return metrics_df


def parse_folder_name(folder_name):
    for dataset in DATASET_CONFIG:
        if f"_{dataset}" in folder_name:
            method = folder_name.replace(f"_{dataset}", "", 1)
            return (dataset, method) if method.split("_")[0] in BASE_METHODS else None
    return None


def merge_results(results_dir, data_dir):
    merged_dir = os.path.join(results_dir, "merged")
    os.makedirs(merged_dir, exist_ok=True)
    overmerged_dfs = []
    for folder_name in sorted(os.listdir(results_dir)):
        output_csv = os.path.join(results_dir, folder_name, "output.csv")
        parsed = parse_folder_name(folder_name)
        if parsed is None or not os.path.isfile(output_csv):
            continue
        dataset, method = parsed
        print(f"===== {folder_name} (dataset={dataset}, method={method})")

        config = DATASET_CONFIG[dataset]
        ref_csv = os.path.join(data_dir, config["ref_csv"])
        truth_csv = os.path.join(data_dir, config["truth_csv"]) if "truth_csv" in config else None
        base_method, *variants = method.split("_")
        open_ended_text_match = base_method == "WSI-VQA" or "open" in variants

        metrics_df = evaluate(
            output_csv,
            ref_csv,
            group_col=config["group_col"],
            open_ended_text_match=open_ended_text_match,
            truth_csv=truth_csv,
            exclude_tasks=config.get("exclude_tasks", ()),
        )
        overmerged_df = metrics_df[metrics_df["Class"] == OVERALL_CLASS].copy()
        overmerged_df.insert(0, "Method", method)
        overmerged_df.insert(0, "dataset", dataset)
        overmerged_dfs.append(overmerged_df)

    merged_df = pd.concat(overmerged_dfs, ignore_index=True)
    merged_csv = os.path.join(merged_dir, "merged.csv")
    merged_df.to_csv(merged_csv, index=False)
    print(f"Saved merged overall metrics ({len(merged_df)} rows) to {merged_csv}")
    return merged_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Per-Task VQA eval over a results directory.")
    parser.add_argument("--results_dir", type=str, default="./results", help="Directory of <Method>_<dataset>[_variants] folders, each with output.csv.")
    parser.add_argument("--data_dir", type=str, default="./data", help="Directory with the SlideBench-VQA-*.csv reference files.")
    args = parser.parse_args()
    merge_results(args.results_dir, args.data_dir)
