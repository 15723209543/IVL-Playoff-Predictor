"""
本文件的作用是：构建唯一的 ANN + 1D-CNN + GRU 混合神经网络，统一提取统计、局部和时序特征。
本文件的外部依赖包（就是导包有哪些）：torch（张量计算）、torch.nn（神经网络模块）、setting（项目参数）。
本文件设计函数：__init__、tongji、jubu、shixu、encode、forward、get_config、main。
本文件的main运行作用：打印完整网络结构、每层参数形状、参数数量及示例输出形状。
"""

import torch
from torch import nn
import setting as s

# 每条比赛记录共7个特征：胜负、胜局率、败局率、小分差、平局率、有效记录标记、小分有效标记。
feature_num = 7


class net(nn.Module):
    # #函数名：__init__
    #函数作用：初始化三个特征分支、公共融合层及三个预测输出头。
    #输入参数：hidden 为隐藏维度；dropout 为失活概率；history_len、h2h_len 为两个历史窗口长度。
    #输出参数：无返回值；建立唯一模型的可训练参数和网络层。
    def __init__(self, hidden=16, dropout=0.2, history_len=8, h2h_len=4):
        super().__init__()
        self.kind = 'ann_cnn_gru'
        self.history_len = history_len
        self.h2h_len = h2h_len
        # 每条序列提取七维均值及最近一条七维记录；三条序列共42维。
        self.ann = nn.Sequential(nn.Linear(feature_num * 6, 32), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(32, hidden), nn.ReLU())
        # 卷积核仅沿比赛时间轴滑动，不在不同含义的特征之间滑动。
        self.cnn = nn.Sequential(nn.Conv1d(feature_num, hidden, 3, padding=1), nn.ReLU(),
                                 nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU())
        self.gru = nn.GRU(feature_num, hidden, batch_first=True)
        # ANN 输出一组；CNN、GRU 分别输出三组（A、B、双方交手）。
        self.fusion = nn.Sequential(nn.Linear(hidden * 7, 32), nn.ReLU(), nn.Dropout(dropout),
                                    nn.Linear(32, 16), nn.ReLU())
        # 统计特征的线性残差直达输出，避免小样本下深层特征使胜负信号过弱。
        self.skip = nn.Linear(feature_num * 6, 5, bias=False)
        nn.init.zeros_(self.skip.weight)
        self.map_head = nn.Linear(16, 3)
        self.win_head = nn.Linear(16, 1)
        self.point_head = nn.Linear(16, 1)

    # #函数名：tongji
    #函数作用：提取有效历史记录的均值及最后一条记录，单独处理小分缺失。
    #输入参数：x，形状为 (批大小, 历史长度, 7) 的左侧补零序列。
    #输出参数：形状为 (批大小, 14) 的统计特征张量。
    def tongji(self, x):
        mask = x[:, :, 5:6]
        mean = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
        point_mask = x[:, :, 6]
        point = (x[:, :, 3] * point_mask).sum(1) / point_mask.sum(1).clamp_min(1)
        mean = torch.cat((mean[:, :3], point.unsqueeze(1), mean[:, 4:]), 1)
        return torch.cat((mean, x[:, -1]), 1)

    # #函数名：jubu
    #函数作用：沿历史比赛时间轴卷积并对有效位置做平均池化，避免补零记录被当作真实比赛。
    #输入参数：x，形状为 (批大小, 历史长度, 7) 的序列。
    #输出参数：形状为 (批大小, hidden) 的局部时序特征。
    def jubu(self, x):
        mask = x[:, :, 5].unsqueeze(1)
        z = x.transpose(1, 2)
        for layer in self.cnn:
            z = layer(z) * mask
        return z.sum(2) / mask.sum(2).clamp_min(1)

    # #函数名：shixu
    #函数作用：使用 GRU 提取时间依赖；跳过左侧补零位置，不让空记录改变隐藏状态。
    #输入参数：x，形状为 (批大小, 历史长度, 7) 的序列。
    #输出参数：形状为 (批大小, hidden) 的最终隐藏状态。
    def shixu(self, x):
        # 将有效后缀移动到序列前端，GRU 在最后一个有效位置的输出即为所需状态。
        length = x[:, :, 5].sum(1).long()
        steps = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        idx = (steps + x.size(1) - length.unsqueeze(1)) % x.size(1)
        z = x.gather(1, idx.unsqueeze(2).expand_as(x))
        out, _ = self.gru(z)
        last = out[torch.arange(x.size(0), device=x.device), (length - 1).clamp_min(0)]
        return last * (length > 0).unsqueeze(1)

    # #函数名：encode
    #函数作用：联合提取三个分支特征，拼接后通过公共融合层输出原始预测值。
    #输入参数：a、b 为双方历史序列；h 为双方直接交手序列（以 A 为视角）。
    #输出参数：形状为 (批大小, 5) 的原始输出，依次为胜平败、全场胜负、小分差。
    def encode(self, a, b, h):
        seq = (a, b, h)
        stats = torch.cat([self.tongji(x) for x in seq], 1)
        out = [self.ann(stats)]
        out.extend(self.jubu(x) for x in seq)
        out.extend(self.shixu(x) for x in seq)
        z = self.fusion(torch.cat(out, 1))
        return torch.cat((self.map_head(z), self.win_head(z), self.point_head(z)), 1) + self.skip(stats)

    # #函数名：forward
    #函数作用：共享同一网络进行正反视角计算，保证推理时交换双方后预测概率对称。
    #输入参数：a、b、h，含双方最近比赛及直接交手的批量张量。
    #输出参数：maps 为三项局结果 logits；win 为全场胜负 logit；point 为归一化小分差。
    def forward(self, a, b, h):
        h_rev = h[:, :, [0, 2, 1, 3, 4, 5, 6]].clone()
        h_rev[:, :, 0] *= -1
        h_rev[:, :, 3] *= -1
        x = self.encode(a, b, h)
        y = self.encode(b, a, h_rev)
        maps = (x[:, :3] + y[:, [2, 1, 0]]) / 2
        win = (x[:, 3] - y[:, 3]) / 2
        point = torch.tanh((x[:, 4] - y[:, 4]) / 2)
        return maps, win, point


# #函数名：get_config
#函数作用：读取配置文件中的网络参数，确保训练和模型创建使用相同结构。
#输入参数：无。
#输出参数：可直接传给 net 构造函数的字典。
def get_config():
    return dict(hidden=s.hidden, dropout=s.dropout if s.use_dropout else 0.0,
                history_len=s.history_len, h2h_len=s.h2h_len)


# #函数名：main
#函数作用：创建混合模型并显示网络结构、参数数量和示例输出。
#输入参数：无。
#输出参数：无返回值；向终端打印模型信息。
def main():
    model = net(**get_config()).eval()
    print('唯一模型：ANN + 1D-CNN + GRU\n', model)
    for name, value in model.named_parameters():
        print(f'{name:36s} shape={str(tuple(value.shape)):20s} 参数量={value.numel()}')
    print('总参数量：', sum(x.numel() for x in model.parameters()))
    a = torch.zeros(1, s.history_len, feature_num)
    h = torch.zeros(1, s.h2h_len, feature_num)
    with torch.no_grad():
        print('示例输出形状：', [tuple(x.shape) for x in model(a, a, h)])


if __name__ == '__main__':
    main()
