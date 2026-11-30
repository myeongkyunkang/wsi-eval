import torch
from torch.utils.data import DataLoader

from .datasets import SlideBenchDataset, BrcaImageDataset


class R2DataLoader(DataLoader):
    def __init__(self, args, tokenizer, split, shuffle):
        self.args = args
        self.dataset_name = args.dataset_name
        self.batch_size = 1
        self.shuffle = shuffle
        self.num_workers = args.num_workers
        self.tokenizer = tokenizer
        self.split = split

        if self.dataset_name == 'BRCA':
            print('brca dataset')
            self.dataset = BrcaImageDataset(self.args, self.tokenizer, self.split)
        elif self.dataset_name == 'SlideBench':
            self.dataset = SlideBenchDataset(self.args, self.tokenizer)

        self.init_kwargs = {
            'dataset': self.dataset,
            'batch_size': self.batch_size,
            'shuffle': self.shuffle,
            'collate_fn': self.collate_fn,
            'num_workers': self.num_workers,
        }
        super().__init__(**self.init_kwargs)

    @staticmethod
    def collate_fn(data):
        images_id, images, question_ids, question_masks, answer_ids, answer_masks, choice_ids = zip(*data)

        images = images[0].unsqueeze(0)

        return images_id, images, torch.LongTensor(question_ids), torch.FloatTensor(question_masks), torch.LongTensor(answer_ids), torch.FloatTensor(answer_masks), choice_ids
