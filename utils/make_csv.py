import pdb
import os
import pandas as pd
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

from args.set_up_args import get_args

def main(args):
    spe_dir_path = os.path.join(args.data_path, f'nsynth-{args.mode}/spectrum')
    spe_file_list = os.listdir(spe_dir_path)

    spe_path_all = [] #データパスリスト
    label_list = [] #正解ラベルリスト
    for i in range(len(spe_file_list)):
        spe_path_all.append(os.path.join(spe_dir_path, spe_file_list[i]))
        #10分類よりも厳密に分類したい場合に使用
        #label_list.append(spe_file_list[i].split('_')[0] + '_' + spe_file_list[i].split('_')[1])
        label_list.append(spe_file_list[i].split('_')[0])
    
    data = {
        'file_path': spe_path_all,
        'label': label_list
    }

    df = pd.DataFrame(data)
    csv_dir_path = os.path.join(args.data_path, 'csv')
    os.makedirs(csv_dir_path, exist_ok=True)
    df.to_csv(f'{csv_dir_path}/{args.mode}.csv', index=False)

if __name__ =="__main__":
    args = get_args('make_csv')
    main(args)
