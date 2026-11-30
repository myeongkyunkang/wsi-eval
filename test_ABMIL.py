import argparse
import glob
import os
import random
from collections import defaultdict

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from trident.slide_encoder_models import ABMILSlideEncoder

from tools.eval_metrics import compute_metrics
from tools.wsi_vqa_ids import WSI_VQA_TEST_IDS, WSI_VQA_TRAIN_IDS, WSI_VQA_VAL_IDS

# tumor: 0 IDC, 1 ILC, 2 Other, -1 excluded. TCGA-BRCA (mmc3), comments are #patients train/val/test
TCGA_TUMOR = {
    'invasive ductal carcinoma': 0,  # 502/53/58
    'invasive lobular carcinoma': 1,  # 141/16/16
    'invasive micropapillary carcinoma': 2,  # 12/2/0
    'mucinous carcinoma': 2,  # 7/2/0
    'metaplastic carcinoma': 2,  # 5/0/0
    'tubular carcinoma': 2,  # 3/0/0
    'cribriform carcinoma': 2,  # 2/0/3
    'carcinoma with apocrine differentiation': 2,  # 1/0/0
    'carcinoma with apocrine differentiation/ lipid-rich pattern': 2,  # 1/0/0
    'mixed': -1,  # 100/13/6
    'normal': -1,  # 1/0/0
    'papillary neoplasm': -1,  # 12/0/2
    'invasive carcinoma, type cannot be determined': -1,  # 1/0/0
    'invasive carcinoma with medullary features': -1,  # 10/0/1
    'not available': -1,  # 2/0/0
    'adenoid cystic carcinoma': -1,  # 0/0/0
    'neuroendocrine carcinoma': -1,  # 0/0/0
    'phyllodes tumor': -1,  # 0/0/0
    'secretory carcinoma': -1,  # 0/0/0
}

# BCNB, comments are #patients
BCNB_TUMOR = {
    'invasive ductal carcinoma': 0,  # 957
    'invasive lobular carcinoma': 1,  # 25
    'other type': 2,  # 76
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--feature_dir', type=str, required=True, help='TRIDENT 20x_256px_0px_overlap dir (TCGA-BRCA).')
    parser.add_argument('--bcnb_feature_dir', type=str, required=True, help='TRIDENT 20x_256px_0px_overlap dir (BCNB).')
    parser.add_argument('--data_dir', type=str, default='./data', help='dir with mmc3.xlsx, patient-clinical-data.xlsx.')
    parser.add_argument('--output_dir', type=str, required=True, help='checkpoints, log and test results.')

    # Patho-Bench (https://github.com/mahmoodlab/Patho-Bench) ABMIL settings (UNI2-h: 1536-d)
    parser.add_argument('--input_feature_dim', type=int, default=1536)
    parser.add_argument('--n_heads', type=int, default=1)
    parser.add_argument('--head_dim', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.25)
    parser.add_argument('--gated', type=int, default=0)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--bag_size', type=int, default=2048, help='max patches per patient in training (eval uses all).')
    parser.add_argument('--balanced', type=int, default=1, help='class-weighted loss.')

    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def find_features(feature_dir):
    sub = os.path.join(feature_dir, 'features_uni_v2')
    patient_files = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(sub if os.path.isdir(sub) else feature_dir, '*.h5'))):
        name = os.path.splitext(os.path.basename(path))[0]
        patient_files['-'.join(name.split('-')[:3]) if name.startswith('TCGA-') else name].append(path)
    return patient_files


def load_tcga_labels(data_dir):
    df = pd.read_excel(os.path.join(data_dir, 'mmc3.xlsx'))
    return {r['Sample CLID'][:12]: TCGA_TUMOR[str(r['2016 Histology Annotations']).strip().lower()] for _, r in df.iterrows()}


def load_bcnb_labels(data_dir):
    df = pd.read_excel(os.path.join(data_dir, 'patient-clinical-data.xlsx'))
    return {str(r['Patient ID']): BCNB_TUMOR[str(r['Tumour Type']).strip().lower()] if pd.notna(r['Tumour Type']) else -1 for _, r in df.iterrows()}


class PatientBags(Dataset):
    def __init__(self, name, labels, patient_files, ids=None, bag_size=None):
        self.labels = labels
        self.patient_files, self.bag_size = patient_files, bag_size
        self.patients = sorted(p for p in (ids or labels) if p in self.labels and p in patient_files and self.labels[p] >= 0)
        self.counts = np.bincount([self.labels[p] for p in self.patients], minlength=3)
        print(f'[{name}] {len(self.patients)} patients, class counts {self.counts.tolist()}')

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, idx):
        pid = self.patients[idx]
        feats = []
        for path in self.patient_files[pid]:
            with h5py.File(path, 'r') as f:
                feats.append(torch.from_numpy(f['features'][:]))
        feats = torch.cat(feats)
        if self.bag_size and feats.shape[0] > self.bag_size:  # random sample; smaller bags are kept as is (no padding)
            feats = feats[torch.randperm(feats.shape[0])[:self.bag_size]]
        return pid, feats, self.labels[pid]


class ABMILCls(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.encoder = ABMILSlideEncoder(freeze=False, input_feature_dim=args.input_feature_dim, n_heads=args.n_heads,
                                         head_dim=args.head_dim, dropout=args.dropout, gated=bool(args.gated))
        self.head = nn.Linear(args.input_feature_dim, 3)  # Patho-Bench: single linear classification head

    def forward(self, features, device):
        return self.head(self.encoder({'features': features}, device=device))  # (B, 3)


def run_epoch(model, loader, device, optimizer=None, scheduler=None, weight=None, desc=''):
    model.train(optimizer is not None)
    loss_sum, n_batches, rows = 0., 0, []
    with torch.set_grad_enabled(optimizer is not None):
        for pids, feats, labels in tqdm(loader, desc=desc, leave=False):
            logits, labels = model(feats.to(device), device), labels.to(device)
            if optimizer is not None:
                loss = F.cross_entropy(logits, labels, weight=weight)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                loss_sum += loss.item()
                n_batches += 1
            rows += [{'Id': pid, 'label': y, 'pred': p} for pid, y, p in zip(pids, labels.tolist(), logits.argmax(1).tolist())]
    df = pd.DataFrame(rows)
    y, p = df['label'].values, df['pred'].values
    return loss_sum / max(n_batches, 1), compute_metrics(y, p, [0, 1, 2]), df


def fmt(metrics, keys):
    return '/'.join(f'{metrics[k]:.4f}' for k in keys)


def flat(metrics, prefix=''):
    row = {}
    for k, v in metrics.items():
        if isinstance(v, list):
            row.update({f'{prefix}{k}_{i}': x for i, x in enumerate(v)})
        else:
            row[f'{prefix}{k}'] = v
    return row


def main():
    args = parse_args()
    for seed_fn in (random.seed, np.random.seed, torch.manual_seed, torch.cuda.manual_seed_all):
        seed_fn(args.seed)
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log_file = open(os.path.join(output_dir, 'log.txt'), 'a')

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + '\n')
        log_file.flush()

    log(str(vars(args)))

    # TCGA-BRCA is split by the WSI-VQA ids, BCNB is used for evaluation only
    tcga_files, bcnb_files = find_features(args.feature_dir), find_features(args.bcnb_feature_dir)
    tcga_labels, bcnb_labels = load_tcga_labels(args.data_dir), load_bcnb_labels(args.data_dir)
    train_dataset = PatientBags('train', tcga_labels, tcga_files, WSI_VQA_TRAIN_IDS, args.bag_size)
    val_dataset = PatientBags('val', tcga_labels, tcga_files, WSI_VQA_VAL_IDS)
    test_dataset = PatientBags('test', tcga_labels, tcga_files, WSI_VQA_TEST_IDS)
    bcnb_dataset = PatientBags('bcnb', bcnb_labels, bcnb_files)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=1, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=1, num_workers=args.num_workers)
    bcnb_loader = DataLoader(bcnb_dataset, batch_size=1, num_workers=args.num_workers)
    counts = train_dataset.counts
    present = counts > 0  # balanced weights over the classes in train (0 for absent classes)
    weight = torch.tensor(np.where(present, counts.sum() / (present.sum() * np.maximum(counts, 1)), 0.), dtype=torch.float32, device=device) if args.balanced else None

    model = ABMILCls(args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(train_loader) * args.epochs, eta_min=1e-8)  # stepped every iteration

    # best model per validation metric
    keys = ['acc', 'bacc']
    best = {k: {'value': -1., 'epoch': 0, 'val': None} for k in keys}
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_m, _ = run_epoch(model, train_loader, device, optimizer, scheduler, weight, desc=f'train {epoch}')
        _, val_m, _ = run_epoch(model, val_loader, device, desc=f'val {epoch}')
        _, test_m, _ = run_epoch(model, test_loader, device, desc=f'test {epoch}')
        _, bcnb_m, _ = run_epoch(model, bcnb_loader, device, desc=f'bcnb {epoch}')
        log(f'Epoch {epoch}/{args.epochs} loss {train_loss:.4f} | train {fmt(train_m, keys)} | val {fmt(val_m, keys)} | test {fmt(test_m, keys)} | bcnb {fmt(bcnb_m, keys)}  ({"/".join(keys)})')

        history.append({'epoch': epoch, 'loss': train_loss, 'train': train_m, 'val': val_m, 'test': test_m, 'bcnb': bcnb_m})
        ckpt = {'model': model.state_dict(), 'epoch': epoch, 'val': val_m, 'args': vars(args)}
        torch.save(ckpt, os.path.join(output_dir, 'last.pt'))
        for k in keys:
            if val_m[k] > best[k]['value']:
                best[k] = {'value': val_m[k], 'epoch': epoch, 'val': val_m}
                torch.save(ckpt, os.path.join(output_dir, f'best_{k}.pt'))
                log(f'  -> best val {k} {val_m[k]:.4f} (epoch {epoch}), saved best_{k}.pt')

    # test every best model
    rows = []  # one row per (best model, split)
    for k in keys:
        log(f'Testing best_{k}.pt (epoch {best[k]["epoch"]}, val {k} {best[k]["value"]:.4f})')
        model.load_state_dict(torch.load(os.path.join(output_dir, f'best_{k}.pt'), map_location=device)['model'])
        _, test_m, test_df = run_epoch(model, test_loader, device, desc=f'test {k}')
        _, bcnb_m, bcnb_df = run_epoch(model, bcnb_loader, device, desc=f'bcnb {k}')
        log(f'  Test tcga {fmt(test_m, keys)} (N={test_m["n"]}) | bcnb {fmt(bcnb_m, keys)} (N={bcnb_m["n"]})  ({"/".join(keys)})')
        test_df.to_csv(os.path.join(output_dir, f'test_output_{k}.csv'), index=False)
        bcnb_df.to_csv(os.path.join(output_dir, f'bcnb_output_{k}.csv'), index=False)
        rows += [{'selected_by': k, 'best_epoch': best[k]['epoch'], 'split': split, **flat(m)}
                 for split, m in (('val', best[k]['val']), ('test', test_m), ('bcnb', bcnb_m))]
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, 'test_result.csv'), index=False)
    pd.DataFrame([{'epoch': h['epoch'], 'loss': h['loss'], **flat(h['train'], 'train_'), **flat(h['val'], 'val_'), **flat(h['test'], 'test_'),
                   **flat(h['bcnb'], 'bcnb_')}
                  for h in history]).to_csv(os.path.join(output_dir, 'history.csv'), index=False)
    log_file.close()


if __name__ == '__main__':
    main()
