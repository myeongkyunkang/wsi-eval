import argparse
import ast
import os

import h5py
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init

SLIDE_SEQ_LEN = 576
SLIDE_FEAT_DIM = 1024
VISION_TOWER = "openai/clip-vit-large-patch14-336"

# Class values per task, most frequent first (from data/patient-clinical-data.xlsx)
BCNB_FREQ_ORDER = {
    "Tumor": ["Invasive ductal carcinoma", "Other", "Invasive lobular carcinoma"],  # 957, 76, 25
    "ER": ["Positive", "Negative"],  # 831, 227
    "PR": ["Positive", "Negative"],  # 790, 268
    "HER2": ["Negative", "Positive"],  # 781, 277
    "HER2 Expression": ["2+", "1+", "3+", "0"],  # 483, 242, 206, 127
    "Molecular subtype": ["Luminal B", "Luminal A", "HER2(+)", "Triple negative"],  # 372, 288, 273, 125
    "Histological grading": ["2", "3", "1"],  # 518, 370, 38
}


def iter_cases_from_csv(csv_path: str):
    df = pd.read_csv(csv_path, encoding="utf-8", encoding_errors="replace")
    if os.path.basename(csv_path) == "SlideBench-VQA-BCNB_5b53692.csv":
        # patient_id/task/question/answer -> Slide/Task/Question/Answer
        df = df.rename(columns={"patient_id": "Slide", "task": "Task", "question": "Question", "answer": "Answer"})
        df.insert(0, "ID", range(len(df)))
        # ID = row number, so row order must match SlideBench-VQA-BCNB.csv (eval merges on ID + Slide)
        ref = pd.read_csv(os.path.join(os.path.dirname(csv_path), "SlideBench-VQA-BCNB.csv"))
        task_names = {"Tumor Type": "Tumor", "ER Status": "ER", "PR Status": "PR", "HER2 Status": "HER2"}
        if not (len(df) == len(ref) and (df["Slide"].values == ref["Slide"].values).all()
                and (df["Task"].replace(task_names).values == ref["Task"].values).all()):
            raise ValueError(f"Row order of {csv_path} differs from SlideBench-VQA-BCNB.csv (Slide/Task mismatch)")
    if "Slide" not in df.columns:
        df["Slide"] = None
    for i in range(df.shape[0]):
        row = df.loc[i]
        slide_raw = row.get("Slide")
        case_names = []
        if isinstance(slide_raw, list):
            case_names = slide_raw
        elif isinstance(slide_raw, str):
            slide_raw = slide_raw.strip()
            if slide_raw.startswith("[") and slide_raw.endswith("]"):
                try:
                    case_names = ast.literal_eval(slide_raw)
                except Exception:
                    case_names = [slide_raw]
            else:
                case_names = [slide_raw]
        elif isinstance(slide_raw, (int, float, np.integer, np.floating)) and not pd.isna(slide_raw):
            case_names = [str(int(slide_raw))]
        final_case_names = [str(cn) for cn in case_names if cn]
        yield {"index": i, "meta": row.to_dict(), "question": row.get("Question", ""), "case_names": final_case_names}


def load_slide_feature(feature_dir: str, slide_id: str) -> torch.Tensor:
    """Load <slide_id>.pt, or <slide_id>.h5 from TRIDENT (zero-padded to 1024 dims)."""
    pt_path = os.path.join(feature_dir, f"{slide_id}.pt")
    h5_path = os.path.join(feature_dir, f"{slide_id}.h5")
    if os.path.exists(pt_path):
        feat = torch.load(pt_path, map_location="cpu").float()
        path = pt_path
    elif os.path.exists(h5_path):
        with h5py.File(h5_path, "r") as f:
            feat = torch.from_numpy(f["features"][:]).float()
        path = h5_path
        if feat.ndim == 2 and feat.shape[0] == SLIDE_SEQ_LEN and feat.shape[1] < SLIDE_FEAT_DIM:
            feat = torch.nn.functional.pad(feat, (0, SLIDE_FEAT_DIM - feat.shape[1]))
    else:
        raise FileNotFoundError(f"Feature file not found: {pt_path} (or .h5)")
    if feat.ndim != 2 or feat.shape[1] != SLIDE_FEAT_DIM:
        raise ValueError(f"Unexpected feature shape {tuple(feat.shape)} in {path}")
    return feat


def build_image_tensor(case_names, feature_dir: str) -> torch.Tensor:
    if not case_names:
        raise ValueError("No feature arrays loaded.")
    return torch.cat([load_slide_feature(feature_dir, sid) for sid in case_names], dim=0)


def eval_model(args):
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, args.model_base, model_name,
        mm_vision_tower=VISION_TOWER,
    )

    # ===== 1) Load question CSV =====
    cases = list(iter_cases_from_csv(args.test_slide_csv))

    # ===== 2) Check and load existing output CSV =====
    os.makedirs(os.path.dirname(args.test_output_csv), exist_ok=True)
    columns = ["ID", "Slide", "Question", "A", "B", "C", "D", "Answer", "Output"]
    if args.test_output_csv and os.path.exists(args.test_output_csv):
        df_output = pd.read_csv(args.test_output_csv, encoding="utf-8", encoding_errors="replace")
        done_keys = set(zip(df_output["Slide"].astype(str), df_output["Question"].astype(str)))
        print(f"Resuming from {args.test_output_csv}, skipping {len(done_keys)} already-processed row(s)")
    else:
        df_output = pd.DataFrame(columns=columns)
        done_keys = set()

    # ===== 3) Iterate over questions =====
    for case in tqdm(cases, desc="Inferring"):
        idx = case["index"]
        meta = case["meta"]
        question = case["question"]
        case_names = case["case_names"]

        slide_key = ", ".join(case_names) if case_names else ""
        if (slide_key, str(question)) in done_keys:
            continue

        try:
            image = build_image_tensor(case_names[:1], args.feature_dir)  # first slide only
        except Exception as e:
            print(f"Error loading data for case {idx}: {e}")
            continue

        opt_vals = {opt: meta.get(opt, "") for opt in ["A", "B", "C", "D"]}
        answer = meta.get("Answer", "")
        if args.abl_bcnb_option:
            valid = [o for o in opt_vals if isinstance(opt_vals[o], str) and opt_vals[o].strip()]
            order = BCNB_FREQ_ORDER[meta["Task"]]
            # least frequent -> A, ..., most frequent -> last option
            ranked = sorted(valid, key=lambda o: order.index(opt_vals[o].strip()), reverse=True)
            moved = dict(zip(ranked, valid))  # old letter -> new letter
            opt_vals.update({dst: opt_vals[src] for src, dst in moved.items()})
            answer = moved.get(str(answer).strip(), answer)

        content = question
        if not args.open_ended:
            options = []
            for opt in ["A", "B", "C", "D"]:
                val = opt_vals[opt]
                if val and isinstance(val, str) and val.strip():
                    options.append(f"{opt}) {val}")
            if options:
                content = f"{question} " + " ".join(options)

        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + content
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + content

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(
            prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
        ).unsqueeze(0).cuda()

        image_tensor = image.to(model.device, dtype=torch.float16)

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=image_tensor.unsqueeze(0).half().cuda(),
                do_sample=True if args.temperature > 0 else False,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                no_repeat_ngram_size=3,
                max_new_tokens=2048,
                use_cache=True,
            )

        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

        row_save = {
            "ID": meta.get("ID", idx + 1),
            "Slide": slide_key,
            "Question": question,
            "Answer": answer,
            "Output": outputs,
        }
        for opt in ["A", "B", "C", "D"]:
            row_save[opt] = opt_vals[opt]

        df_output.loc[len(df_output)] = row_save

        if args.test_output_csv:
            df_output.to_csv(args.test_output_csv, index=False)

    print("All samples processed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--feature_dir", type=str, default="", help="dir with <slide_id>.pt features")
    parser.add_argument("--test_slide_csv", type=str, required=True, help="path to input CSV, e.g. data/SlideBench-VQA-BCNB.csv")
    parser.add_argument("--test_output_csv", type=str, required=True, help="path to output CSV")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--open_ended", action="store_true", help="do not append the A-D options to the question")
    parser.add_argument("--abl_bcnb_option", action="store_true", help="BCNB only: put the most frequent class last, least frequent first")
    args = parser.parse_args()
    if args.abl_bcnb_option:
        assert os.path.basename(args.test_slide_csv) == "SlideBench-VQA-BCNB.csv", "--abl_bcnb_option is only for BCNB"

    eval_model(args)
