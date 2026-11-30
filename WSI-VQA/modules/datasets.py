import json
import os

import pandas as pd
import torch
from torch.utils.data import Dataset


class BaseDataset(Dataset):
    def __init__(self, args, tokenizer, split):
        self.image_dir = args.image_dir
        self.ann_path = args.ann_path

        self.max_seq_length = args.max_seq_length
        self.max_fea_length = args.max_fea_length
        self.split = split
        self.tokenizer = tokenizer
        self.examples = []

        with open(f'{self.ann_path}/WsiVQA_{split}.json', 'r', encoding='utf-8') as file:
            data = json.load(file)

        ids = [item['Id'] for item in data]

        count = 0

        max_seq_length = 0
        for dir in os.listdir(self.image_dir):
            if not 'DX1' in dir:
                continue

            image_path = os.path.join(self.image_dir, dir)

            pairs = []
            case_id = dir[:12]
            for idx, name in enumerate(ids):
                if name == case_id:
                    pairs.append(data[idx])
                    assert data[idx]['Id'] == case_id
            if len(pairs) > 0:
                count += 1

            for item in pairs:

                question_ids = self.tokenizer.encode_input(item['Question'])
                answer_ids = self.tokenizer.encode_output(item['Answer'])
                choice = item.get('Choice')

                question_ids, question_masks = self.pad_questions(question_ids)
                answer_ids, answer_masks, seq_length = self.pad_answers(answer_ids)

                if seq_length > max_seq_length:
                    max_seq_length = seq_length

                self.examples.append({'id': dir, 'image_path': image_path, 'Questions': question_ids, 'Answers': answer_ids,
                                      'Question_Masks': question_masks, 'Answer_Masks': answer_masks, 'split': self.split, 'Choices': choice})

        print(f'The size of {self.split} dataset: {count} sample with {len(self.examples)} vqa pairs')
        print(f'max seq length of answers {max_seq_length}')

    def __len__(self):
        return len(self.examples)


class BrcaImageDataset(BaseDataset):
    def __getitem__(self, idx):
        example = self.examples[idx]
        image_id = example['id']
        image_path = example['image_path']

        image = torch.load(image_path)
        image = image[:self.max_fea_length]
        question_ids = example['Questions']

        answer_ids = example['Answers']

        question_masks = example['Question_Masks']
        answer_masks = example['Answer_Masks']

        choice_ids = example['Choices']
        sample = (image_id, image, question_ids, question_masks, answer_ids, answer_masks, choice_ids)
        return sample

    def pad_questions(self, questions):
        seq_len = len(questions)
        mask = [1] * seq_len
        return questions, mask

    def pad_answers(self, answers):
        seq_len = len(answers)
        mask = [1] * seq_len
        return answers, mask, seq_len


# Closest TCGA-style question per task / option set; # = exact matches in WSI_captions
TASK_QUESTIONS = {
    'Tumor': 'what is histological_type according to the slide?',  # 166 QAs (train 139 / val 14 / test 13); (Infiltrating Ductal 119 / Infiltrating Lobular 39 / Other, specify 7 / Medullary 1)
    'ER': 'what is the result of estrogen_receptor in the slide?',  # 0 QAs (train 0 / val 0 / test 0)
    'PR': 'what is the result of progesterone_receptor in the slide?',  # 158 QAs (train 135 / val 12 / test 11); (Positive 85 / Negative 73)
    'HER2': 'what is the her2 status of the tumor?',  # 8 QAs (train 7 / val 1 / test 0); (negative 6 / positive 1 / equivocal 1)
    'HER2 Expression': 'what is her2 according to the slide?',  # 86 QAs (train 79 / val 3 / test 4); (0 / 1+ / 2+ / 3+)
    'Histological grading': 'what is the grade of the tumor?',  # 54 QAs (train 48 / val 3 / test 3); (grade 2/ii/g2 ~ 25 / grade 3/iii ~ 22 / grade 1 2 / others (free text))
    'Molecular subtype': 'what is the molecular subtype of the tumor?',  # 0 QAs (train 0 / val 0 / test 0)
}

CPTAC_QUESTIONS = {
    'CM': 'what is the histologic type of the tumor?',  # 7 QAs (train 7 / val 0 / test 0)
    'LSCC': 'what type of carcinoma was identified in the tumor?',  # 4 QAs (train 3 / val 0 / test 1); (invasive/infiltrating ductal carcinoma 3 / squamous cell carcinoma 1)
    'LUAD': 'what type of carcinoma was identified in the tumor?',  # 4 QAs (train 3 / val 0 / test 1); (invasive/infiltrating ductal carcinoma 3 / squamous cell carcinoma 1)
    'UCEC': 'what type of carcinoma was identified in the tumor?',  # 4 QAs (train 3 / val 0 / test 1); (invasive/infiltrating ductal carcinoma 3 / squamous cell carcinoma 1)
}


def short_question(row):
    if row.get('Task') in TASK_QUESTIONS:  # BCNB
        return TASK_QUESTIONS[row['Task']]
    if 'Task' in row and pd.isna(row['Task']) and row.get('Tumor') in CPTAC_QUESTIONS:  # CPTAC
        return CPTAC_QUESTIONS[row['Tumor']]
    return row['Question']


class SlideBenchDataset(Dataset):
    """Multiple-choice questions of the SlideBench-VQA CSVs (BCNB / CPTAC)."""

    def __init__(self, args, tokenizer):
        self.image_dir = args.image_dir
        self.max_fea_length = args.max_fea_length
        self.tokenizer = tokenizer
        self.rows, self.examples = [], []

        df = pd.read_csv(args.ann_path, encoding='utf-8', encoding_errors='replace', dtype={'Slide': str})
        missing = set()
        for _, row in df.iterrows():
            slide = str(row['Slide']).strip()
            image_path = os.path.join(self.image_dir, f'{slide}.pt')
            if not os.path.isfile(image_path):
                missing.add(slide)
                continue

            options = [str(row[o]) for o in ['A', 'B', 'C', 'D'] if o in row and pd.notna(row[o])]
            answer = str(row[row['Answer']])

            row = row.to_dict()
            self.rows.append(row)
            self.examples.append({'id': slide, 'image_path': image_path, 'options': options,
                                  'question_ids': tokenizer.encode_input(short_question(row)),
                                  'answer_ids': tokenizer.encode_output(answer)})

        print(f'The size of SlideBench dataset: {len(self.examples)} questions ({len(missing)} slides without feature file)')

    def normalize(self, text):
        # same normalization as the model's answers (lower-case, punctuation removed, unknown words -> <unk>)
        return self.tokenizer.decode(self.tokenizer.encode_output(text)[1:])

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]
        image = torch.load(example['image_path'])[:self.max_fea_length]
        question_ids, answer_ids = example['question_ids'], example['answer_ids']
        choices = [self.normalize(o) for o in example['options']]
        return (example['id'], image, question_ids, [1] * len(question_ids),
                answer_ids, [1] * len(answer_ids), choices)
