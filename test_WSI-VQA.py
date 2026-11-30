import argparse
import os
import random
import warnings

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from modules.dataloaders import R2DataLoader
from modules.r2gen import VQA_model
from modules.text_extractor import create_text_extractor

warnings.filterwarnings("ignore")

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def parse_agrs():
    parser = argparse.ArgumentParser()

    # Data input settings
    parser.add_argument('--image_dir', type=str, default='./dataset/WSI_features', help='the path to the directory containing the encoded wsi patches.')
    parser.add_argument('--ann_path', type=str, default='./data/SlideBench-VQA-BCNB.csv', help='the path to the SlideBench-VQA question CSV (BCNB / CPTAC); <Slide>.pt is read from --image_dir.')
    parser.add_argument('--test_output_csv', type=str, default=None, help='output CSV path (default: <output_dir>/output.csv).')

    # Data loader settings
    parser.add_argument('--dataset_name', type=str, default='SlideBench', choices=['BRCA', 'SlideBench'], help='the dataset to be used.')
    parser.add_argument('--max_fea_length', type=int, default=10000, help='the maximum sequence length of the patch embeddings.')
    parser.add_argument('--max_seq_length', type=int, default=60, help='the maximum sequence length of the reports.')
    parser.add_argument('--num_workers', type=int, default=2, help='the number of workers for dataloader.')

    # Model settings (for Transformer)
    parser.add_argument('--d_model', type=int, default=512, help='the dimension of Transformer.')
    parser.add_argument('--d_ff', type=int, default=512, help='the dimension of FFN.')
    parser.add_argument('--d_vf', type=int, default=1024, help='the dimension of the patch features.')
    parser.add_argument('--num_heads', type=int, default=4, help='the number of heads in Transformer.')
    parser.add_argument('--num_layers', type=int, default=3, help='the number of layers of Transformer.')
    parser.add_argument('--bos_idx', type=int, default=1243, help='the index of <bos>.')
    parser.add_argument('--eos_idx', type=int, default=0, help='the index of <eos>.')
    parser.add_argument('--pad_idx', type=int, default=0, help='the index of <pad>.')
    parser.add_argument('--use_bn', type=int, default=0, help='whether to use batch normalization.')
    parser.add_argument('--n_classes', type=int, default=2, help='how many classes to predict')

    # Sample related
    parser.add_argument('--sample_method', type=str, default='beam_search', help='the sample methods to sample a report.')
    parser.add_argument('--beam_size', type=int, default=3, help='the beam size when beam searching.')
    parser.add_argument('--temperature', type=float, default=1.0, help='the temperature when sampling.')
    parser.add_argument('--sample_n', type=int, default=1, help='the sample number per image.')
    parser.add_argument('--group_size', type=int, default=1, help='the group size.')
    parser.add_argument('--output_logsoftmax', type=int, default=1, help='whether to output the probabilities.')
    parser.add_argument('--decoding_constraint', type=int, default=1, help='whether decoding constraint.')
    parser.add_argument('--suppress_UNK', type=int, default=0, help='suppress UNK tokens in the decoding.')
    parser.add_argument('--block_trigrams', type=int, default=1, help='whether to use block trigrams.')

    # Runner settings
    parser.add_argument("--mode", type=str, default='Test', choices=['Test'], help='inference only; kept for command-line compatibility.')
    parser.add_argument("--checkpoint_path", type=str, default='./W2T_resnet.pth', help='path to the trained model checkpoint (.pth).')
    parser.add_argument("--output_dir", type=str, default='./output', help='the directory to save test outputs.')

    # Others
    parser.add_argument('--seed', type=int, default=2024, help='.')

    return parser.parse_args()


def init_seeds(seed=0, cuda_deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Speed-reproducibility tradeoff https://pytorch.org/docs/stable/notes/randomness.html
    if cuda_deterministic:  # slower, more reproducible
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:  # faster, less reproducible
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


class Tester(object):
    def __init__(self, model, args, test_dataloader):
        self.args = args
        self.test_dataloader = test_dataloader
        self.model = model
        self.output_dir = args.output_dir

    def test(self):
        rows = self.test_dataloader.dataset.rows

        self.model.eval()
        with torch.no_grad():
            for batch_idx, (images_id, images, question_ids, question_masks, answer_ids, answer_masks, choice_ids) in enumerate(tqdm(self.test_dataloader, desc='Testing', mininterval=300)):
                images, question_ids, question_masks = images.cuda(), question_ids.cuda(), question_masks.cuda()

                output = self.model(images=images, question_ids=question_ids, question_masks=question_masks, mode='sample')

                answers = self.model.tokenizer.decode_batch(output.cpu().numpy())[0]

                rows[batch_idx]['Output'] = answers

        self.save_results(rows)

    def save_results(self, rows):
        df = pd.DataFrame(rows)
        if 'ID' not in df.columns:
            df['ID'] = range(1, len(df) + 1)
        output_csv = self.args.test_output_csv or os.path.join(self.output_dir, 'output.csv')
        os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
        df.reindex(columns=['ID', 'Slide', 'Question', 'A', 'B', 'C', 'D', 'Answer', 'Output']).to_csv(output_csv, index=False)
        print(f'saved {output_csv}')


def main(args):
    torch.cuda.set_device(0)

    # fix random seeds
    init_seeds(args.seed)

    print("Loading checkpoint: {} ...".format(args.checkpoint_path))
    ckpt = torch.load(args.checkpoint_path, map_location='cpu', weights_only=False)
    print('saved at epoch {}'.format(ckpt['epoch']))

    # use the tokenizer saved in the checkpoint so vocabulary indices always match the trained embeddings
    tokenizer = ckpt['tokenizer']

    # create data loader
    test_dataloader = R2DataLoader(args, tokenizer, split='test', shuffle=False)

    # text_extractor
    text_extractor = create_text_extractor()

    # build model architecture
    model = VQA_model(args, tokenizer, text_extractor).cuda()

    model_dict = model.state_dict()
    model_dict.update(ckpt['state_dict'])
    model.load_state_dict(model_dict)

    # build trainer and run inference
    trainer = Tester(model, args, test_dataloader)

    os.makedirs(args.output_dir, exist_ok=True)

    trainer.test()


if __name__ == '__main__':
    args = parse_agrs()
    n_gpus = torch.cuda.device_count()
    main(args)
