import os
import pdb
from tqdm import tqdm

import torch
import torch.nn as nn
from torch import optim

from args.set_up_args import get_args
from dataset.dataset import build_dataloader
from models.model import DNN, DNN_ND

def main(args):

    #resultの出力先
    os.makedirs(args.result_path, exist_ok=True)
    output_dir = args.result_path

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
    print(model)

    #optimizer定義
    optimizer = optim.Adam(model.parameters(),lr=args.lr)

    #訓練データ，検証データ作成
    train_loader, train_len = build_dataloader(args, 'train')
    valid_loader, valid_len = build_dataloader(args, 'valid')

    #損失関数
    criterion = nn.CrossEntropyLoss()

    #GPU or CPUを配置
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    model = model.to(device)

    #モデルをトレーニングモードに設定
    model.train()

    #訓練データ・検証データの処理を辞書データ化
    dataset_loader = {'train': train_loader, 'validation': valid_loader}

    #各エポックでの損失値の履歴
    loss_history = {'train': [], 'validation': []}

    #検証データの損失値が最小の重みを保存
    best_loss = -1
    best_model = None
    best_epoch = 0
    early_stop_flag = False
    counter_for_early_stop = 0

    for epoch in range(args.epochs):
        #early stop process
        if early_stop_flag:
            print("Early stopping")
            break

        #print("epoch %d/%d:" % (epoch+1, args.epochs))

        for phase in ['train', 'validation']:
            total_loss = 0
            total_utt = 0
            total_error = 0
            total_frames = 0

            for (features, labels) in tqdm(dataset_loader[phase], desc=f"Epoch {epoch+1}/{args.epochs}"):
                #gpu or cpuにデータを配置
                features, labels = features.to(device), labels.to(device)

                #勾配リセット
                optimizer.zero_grad()

                #forward process
                outputs = model(features)

                #viewを用いてoutputsを2次元テンソルに変形(cross entropyの計算で必要)
                # b_size, f_size, _ = outputs.size()
                # outputs = outputs.view(b_size * f_size, args.dim_out)

                #viewを用いてlabelsを1次元テンソルに変形(cross entropyの計算で必要)
                labels = labels.view(-1)

                #損失の計算
                loss = criterion(outputs, labels)

                #損失値の累積
                total_loss += loss.item()
                total_utt +=  outputs.shape[0]

                if phase == 'train':
                    loss.backward()
                    optimizer.step()

            #1エポック分の結果を出力
            epoch_loss = total_loss / total_utt
            print("%s loss: %f" % (phase, epoch_loss))
            loss_history[phase].append(epoch_loss)

            #validation process
            if phase == 'validation':
                if epoch == 0 or best_loss > epoch_loss:
                    best_loss = epoch_loss
                    torch.save(model.state_dict(), f'{output_dir}/best_model_{args.models}.pt')
                    best_epoch = epoch
                    counter_for_early_stop = 0
                else:
                    counter_for_early_stop += 1
                    if counter_for_early_stop >= args.early_stopping:
                        early_stop_flag = True
                    else:
                        pass

    #重みファイルの保存
    torch.save(model.state_dict(), os.path.join(output_dir, f'final_model_{args.models}.pt'))
    print(f'Final epoch model -> {output_dir}/final_model_{args.models}.pt')

    #最終エポックの情報を出力
    for phase in ['train', 'validation']:
        print('%s loss: %f' % (phase, loss_history[phase][-1]))

    #ベストエポックの情報を出力
    print(f"Best epoch model ({best_epoch+1}-th epoch) -> {output_dir}/best_model_{args.models}.pt")
    for phase in ['train', 'validation']:
        print('%s loss: %f' % (phase, loss_history[phase][best_epoch]))


if __name__=="__main__":
    args = get_args()
    main(args)