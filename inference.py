import pdb
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from args.set_up_args import get_args
from dataset.dataset import build_dataloader
from models.model import DNN, DNN_ND

def main(args):
    #GPUが使用可能なら使用
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    #モデルの読み込み
    if args.models == "DNN":
        model = DNN(dim_in=args.dim_in,
                dim_hidden=args.hidden_dim,
                dim_out=args.dim_out,
                num_layers=args.num_layers)

    elif args.models == "DNN+Norm+Drop":
        model = DNN_ND(dim_in=args.dim_in,
            dim_hidden=args.hidden_dim,
            dim_out=args.dim_out,
            num_layers=args.num_layers) 

    model = model.to(device)

    model.load_state_dict(torch.load(args.pt_path, map_location=device))
    model.eval()

    #評価データ作成
    test_loader, test_len = build_dataloader(args, 'test')

    all_preds = []
    all_labels = []

    #評価ループ
    with torch.no_grad():
        for features, labels in tqdm(test_loader):

            features, labels = features.to(device), labels.to(device)

            outputs = model(features)
            #index番号を取得
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    #スコア計算
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds)

    print("Accuracy:", acc)
    print("F1 Score (macro):", f1)
    print("Confusion Matrix:\n", cm)
    print("Classification Report:\n", report)        

if __name__=="__main__":
    args = get_args('inference')
    main(args)