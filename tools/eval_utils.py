import pandas as pd

from eval_info import OPTION_COLS, PRED_COL, UNPARSED_LABEL


def match_option_by_letter(text):
    if not isinstance(text, str):
        return None
    text = text.strip()
    return text[0] if text[:1] in OPTION_COLS else None


def match_option_by_text(row):
    output = row[PRED_COL]
    if not isinstance(output, str):
        return None
    low = output.lower()
    candidates = [
        (letter, pos, len(text))
        for letter in OPTION_COLS
        if (text := str(get_option_text(row, letter) or "").strip())
        if (pos := low.find(text.lower())) != -1
    ]
    return max(candidates, key=lambda c: (-c[1], c[2]))[0] if candidates else None


def match_option_by_similarity(row, threshold=0.0):
    from difflib import get_close_matches

    output = row[PRED_COL]
    options = {get_option_text(row, letter): letter for letter in OPTION_COLS if get_option_text(row, letter) is not None}
    if not isinstance(output, str) or not options:
        return None
    closest = get_close_matches(output, list(options), n=1, cutoff=threshold)
    return options[closest[0]] if closest else None


def get_option_text(row, letter):
    if letter not in OPTION_COLS or pd.isna(row[letter]):
        return None
    return row[letter]


def get_pred_text(row, letter):
    if letter is None:
        return UNPARSED_LABEL
    text = get_option_text(row, letter)
    return text if text is not None else UNPARSED_LABEL
