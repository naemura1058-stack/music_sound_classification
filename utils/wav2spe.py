import pdb
import os
import numpy as np
import argparse
import librosa
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

from args.set_up_args import get_args

def main(args):

    wav_dir_path = os.path.join(args.data_path, f'nsynth-{args.mode}/audio')
    file_list=os.listdir(wav_dir_path)
    for i in range(len(file_list)):
        print(f"processing file : {file_list[i]}")
        wav_file =f'{wav_dir_path}/{file_list[i]}'
        y, sr = librosa.load(wav_file, sr=args.sr)

        #スペクトル取得
        D = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=512, fmax=sr/2)

        spe_dir_path = os.path.join(args.data_path, f'nsynth-{args.mode}/spectrum')
        os.makedirs(spe_dir_path, exist_ok=True)
        out_file = os.path.splitext(os.path.basename(file_list[i]))[0]
        out_file = os.path.join(spe_dir_path, f"{out_file}.bin")
        D = D.astype(np.float32)
        D.tofile(out_file)

if __name__=="__main__":
    args = get_args('wav2spe')
    main(args)