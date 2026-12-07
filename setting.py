"""
本文件的作用是：统一管理项目路径、训练参数、网络结构参数和日志设置。
本文件的外部依赖包（就是导包有哪些）：pathlib（Python 标准库，用于管理路径）。
本文件设计函数：main（打印当前配置）。
本文件的main运行作用：直接运行本文件时，显示当前项目的全部主要参数，不启动训练。
"""

from pathlib import Path

# 所有路径以本文件所在目录为基准，不受 IDE 工作目录影响。
root = Path(__file__).resolve().parent
data_dir = root / 'data'
model_dir = root / 'model'
result_dir = root / 'result'
log_dir = root / 'log'       # 每次训练建立独立时间目录
model_path = model_dir / 'best.pth'

# 只定义一种网络：ANN + 1D-CNN + GRU，三个分支统一训练。
epochs = 1000               # 最大训练轮数
patience = 100              # 连续多少轮未改善则早停；0 表示关闭早停
lr = 0.001                  # 初始学习率
batch_size = 16
hidden = 16                 # CNN、GRU 的隐藏维度
use_dropout = True
dropout = 0.2               # use_dropout 为 False 时不使用失活
weight_decay = 0.004         # 小样本正则化
seed = 2026
history_len = 8             # 每支战队最近比赛数
h2h_len = 4                 # 两队最近直接交手次数
summer_weight = 0.65        # 夏季训练样本权重；秋季为 1
loss_win = 0.65             # 全场胜负损失权重
loss_point = 0.25           # 小分差辅助损失权重
loss_map = 1.0              # 单局胜平败损失权重
log_interval = 20           # 心跳日志间隔（秒）
device = 'auto'             # auto / cpu / cuda
cpu_threads = 1

# #函数名：main
#函数作用：输出当前项目配置，便于检查参数是否设置正确。
#输入参数：无。
#输出参数：无返回值；向终端打印参数。
def main():
    for name, value in sorted(globals().items()):
        if not name.startswith('_') and isinstance(value, (str, int, float, bool, Path)):
            print(f'{name} = {value}')


if __name__ == '__main__':
    main()
