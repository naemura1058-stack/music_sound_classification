import argparse

def add_common_args(parser):
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--mode", type=str, default='train', help="train or valid or test")
    parser.add_argument("--csv_path", type=str, default="/sp/work4/nkoumei/music_sound_classification/data/csv")
    parser.add_argument("--result_path", type=str, default="/sp/work4/nkoumei/music_sound_classification/data/result")
    parser.add_argument("--seed", type=int, default=1234)

    #model
    parser.add_argument("--models", type=str, default="DNN")
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--dim_in", type=int, default=16128)
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--dim_out", type=int, default=11)
    parser.add_argument("--lr", type=float, default=1.0e-2)
    parser.add_argument("--early_stopping", type=int, default=10)

def wav2spe_args(parser):
    parser.add_argument("--data_path", type=str, default="/sp/work4/nkoumei/music_sound_classification/data")
    parser.add_argument("--sr", type=int, default=16000)

def make_csv_args(parser):
    parser.add_argument("--data_path", type=str, default="/sp/work4/nkoumei/music_sound_classification/data")

def inference_args(parser):
    parser.add_argument("--pt_path", type=str, default="/sp/work4/nkoumei/music_sound_classification/result/best_model.pt")

def get_args(mode=None):
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    if mode == 'wav2spe':
        wav2spe_args(parser)
    elif mode == 'make_csv':
        make_csv_args(parser)
    elif mode == 'inference':
        inference_args(parser)
    
    args = parser.parse_args()

    return args