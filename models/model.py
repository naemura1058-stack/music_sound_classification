import torch.nn as nn
import pdb

#線形層のみ
class DNN(nn.Module):
    '''
    fully connected layer
    dim_in : 入力特徴量の次元数
    dim_hidden : 隠れ状態の次元数
    dim_out : 出力次元数
    num_layers : 隠れ状態の数
    '''
    def __init__(self, dim_in, dim_hidden, dim_out, num_layers=2):
        super(DNN, self).__init__()

        self.num_layers = num_layers
        #入力層
        self.inp = nn.Sequential(nn.Linear(in_features=dim_in, out_features=dim_hidden), nn.ReLU())
        #隠れ層
        hidden = []
        for n in range(self.num_layers):
            hidden.append(nn.Linear(in_features=dim_hidden, out_features=dim_hidden))
            hidden.append(nn.ReLU())

        #hiddenリスト-> ModuleListに変換(Pytorchを用いる際に必要)
        self.hidden = nn.ModuleList(hidden)

        #出力層
        self.out = nn.Linear(in_features=dim_hidden, out_features=dim_out)

        #重みパラメータの初期化
        #lecun_

    def forward(self, frame):
        '''
        frame: 入力のフレームデータ
        output: 入力されたフレームに対する各状態の確率
        '''

        output = self.inp(frame)
        for layer in self.hidden:
            output = layer(output)
        output = self.out(output)

        return output


#平滑化＆ドロップアウト有
class DNN_ND(nn.Module):
    def __init__(self, dim_in, dim_hidden, dim_out, num_layers=2):
        super(DNN_ND, self).__init__()

        layers = []

        #入力層
        layers += [
            nn.Linear(dim_in, dim_hidden),
            nn.BatchNorm1d(dim_hidden),
            nn.ReLU(),
            nn.Dropout(0.2)
        ]

        #中間層
        for _ in range(num_layers):
            layers += [
                nn.Linear(dim_hidden, dim_hidden),
                nn.BatchNorm1d(dim_hidden),
                nn.ReLU(),
                nn.Dropout(0.2)
            ]

        #*layers内の中身を展開して渡す
        self.net = nn.Sequential(*layers)
        #出力層
        self.out = nn.Linear(dim_hidden, dim_out)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.net(x)
        x = self.out(x)
        return x
