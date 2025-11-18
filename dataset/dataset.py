import pdb
import os

import numpy as np
import pandas as pd
import torch
import torch.utils.data as data
from torch.utils.data import Dataset
from tqdm import tqdm


class MyDataset(Dataset):
    def __init__(self, args, mode):
        self.data = pd.read_csv(os.path.join(args.csv_path, f'{mode}.csv'))
        self.feature = []
        for i in tqdm(range(len(self.data)), desc=f"Loading {mode} features"):
            feat = np.fromfile(self.data.file_path[i], dtype=np.float32)
            self.feature.append(feat)
        # self.feature = [np.fromfile(self.data.file_path[i], dtype=np.float32) for i in range(len(self.data))]

        self.label_to_idx = {
            'bass':0,
            'brass':1,
            'flute':2,
            'guitar':3,
            'keyboard':4,
            'mallet':5,
            'organ':6,
            'reed':7,
            'string':8,
            'synth':9,
            'vocal':10
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        #指定したインデックスのデータとラベルを返す
        feature = self.feature[idx]
        label = self.data.label[idx]

        #スペクトル
        feature = torch.tensor(feature, dtype=torch.float32)

        #ラベル
        label_idx = self.label_to_idx[label]
        label = torch.tensor(label_idx, dtype=torch.long)

        return feature, label

def build_dataloader(args, mode):
    mydataset = MyDataset(args, mode)

    bs = 1 if mode == "test" else args.batch_size
    shuffle_ok = True if mode == "train" else False
    g = torch.Generator().manual_seed(args.seed) if shuffle_ok else None
    mydataloader = data.DataLoader(
        mydataset,
        shuffle=shuffle_ok,
        batch_size=args.batch_size,
        generator=g,
    )
    return mydataloader, len(mydataset)

if __name__ == "__main__":
    import sys
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, ".."))
    sys.path.append(project_root)

    from args.set_up_args import get_args
    args = get_args()

    mydataset = MyDataset(args)
    print("check start")
    train_loader, train_len = build_dataloader(args, 'train')
    print("train_loader:{}".format(train_len))
    valid_loader, valid_len = build_dataloader(args, 'valid')
    print("valid_loader:{}".format(valid_len))
    test_loader, test_len = build_dataloader(args, 'test')
    print("test_loader:{}".format(test_len))

    for ep in range(args.epochs):
        for i, (feature, label) in enumerate(train_loader):
            pdb.set_trace()

