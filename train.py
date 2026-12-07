"""
本文件的作用是：使用夏秋两季常规赛训练唯一 ANN + 1D-CNN + GRU 模型，加载已有最佳模型、逐轮验证及选择最佳模型。
本文件的外部依赖包（就是导包有哪些）：random、threading、time、datetime、traceback（随机与日志）；torch、torch.nn.functional、torch.utils.data（训练）；setting、model、predict（内部模块）。
本文件设计函数：main、emit（内部）、xin_tiao（内部）、val_emit（内部）。
本文件的main运行作用：创建独立时间日志目录，检查已有模型，按指定格式打印训练、验证、模型选择和最终总结；有模型则先验证再继续训练，无模型则直接训练。
"""

import random
import threading
import time
import traceback
from datetime import datetime

import torch
from torch.nn import functional as f
from torch.utils.data import DataLoader, TensorDataset

import setting as s
from model import net, get_config
from predict import get_rows, make_samples, validate, signature, get_device


# #函数名：main
#函数作用：检查已有模型，进行训练与验证，只比较当前最佳模型，按指定排版打印并归档日志。
#输入参数：无；读取 setting.py、常规赛数据、夏季验证数据以及可选的 best.pth。
#输出参数：无返回值；生成最佳模型及本次时间目录中的训练日志和验证结果；不写入 result。
def main():
    run_time = datetime.now().astimezone()
    run_dir = s.log_dir / run_time.strftime('%Y-%m-%d_%H-%M-%S_%f')
    run_dir.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    line_sep = '=' * 39
    done = threading.Event()
    lock = threading.Lock()
    log_lock = threading.Lock()
    zhuangtai = dict(active=False, epoch=0, num=0, total=1, loss=0., right=0, begin=0.)
    with (run_dir / 'train.txt').open('w', encoding='utf-8-sig') as log:
        # #函数名：emit
        #函数作用：将信息同步写入终端和日志，支持空行。
        #输入参数：line，日志字符串。
        #输出参数：无返回值；立即刷新日志。
        def emit(line):
            with log_lock:
                print(line, flush=True)
                log.write(line + '\n')
                log.flush()

        # #函数名：xin_tiao
        #函数作用：每隔指定秒数输出训练轮次、进度、损失、准确率及时间，仅在训练区段输出。
        #输入参数：无；读取 main 内共享状态。
        #输出参数：无返回值；训练结束后退出。
        def xin_tiao():
            while not done.wait(s.log_interval):
                # 持锁输出，防止心跳日志插入验证或模型选择区段。
                with lock:
                    if not zhuangtai['active']:
                        continue
                    v = zhuangtai.copy()
                    loss = f'{v["loss"]/v["num"]:.5f}' if v['num'] else '暂无'
                    acc = f'{v["right"]/v["num"]:.2%}' if v['num'] else '暂无'
                    emit(f'第{v["epoch"]}/{s.epochs}轮 | 进度 {v["num"]}/{v["total"]} ({v["num"]/v["total"]:.1%}) | loss={loss} | acc={acc} | 本轮已用 {time.monotonic()-v["begin"]:.1f}s')

        # #函数名：val_emit
        #函数作用：打印验证信息并收集当前验证结果。
        #输入参数：line，验证字符串。
        #输出参数：无返回值；向 val_lines 追加并调用 emit。
        def val_emit(line):
            val_lines.append(line)
            emit(line)

        if s.epochs < 1 or s.log_interval <= 0:
            raise ValueError('epochs 至少为1，log_interval 必须大于0')
        thread = threading.Thread(target=xin_tiao, daemon=True)
        thread.start()
        try:
            emit(line_sep)
            emit('确认当前模型信息：')
            random.seed(s.seed)
            torch.manual_seed(s.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(s.seed)
            torch.set_num_threads(s.cpu_threads)
            device = get_device()
            summer, autumn = get_rows()
            data = TensorDataset(*make_samples(summer, autumn))
            s.model_dir.mkdir(exist_ok=True)
            sha = signature()
            val_sha = signature(validation=True)
            config = get_config()
            model = net(**config).to(device)
            best = None
            best_info = None
            saved_num = 0
            wait = 0

            # 有模型先复验并继续训练，无模型直接训练，不验证随机权重。
            if s.model_path.exists():
                emit(f'已存在模型：{s.model_path.name}')
                try:
                    old = torch.load(s.model_path, map_location='cpu', weights_only=True)
                    if old.get('signature') != sha or old.get('validation_signature') != val_sha or old.get('config') != config:
                        raise ValueError('数据指纹或模型配置不兼容')
                    model.load_state_dict(old['state'], strict=True)
                except Exception as exc:
                    raise RuntimeError('已有模型无法加载或不兼容。请先备份并移出 best.pth，或恢复原配置；程序不会覆盖它。') from exc
                emit(f'模型来源：{old.get("run_time", "旧版未记录")} | 原第{old.get("epoch", "未知")}轮')
                emit('使用验证集验证当前模型：')
                val_lines = ['训练前已有最佳模型验证']
                best = validate(model, summer, device, val_emit)
                best_info = dict(epoch=old.get('epoch', '未知'), run_time=old.get('run_time', '旧版未记录'), run_dir=old.get('run_dir', '旧版未记录'))
                for name in ('previous_best.txt', 'best_validation.txt'):
                    (run_dir / name).write_text('\n'.join(val_lines) + '\n', encoding='utf-8-sig')
                if best != (old.get('auc'), old.get('auc_point')):
                    emit('模型记录与复验结果不一致，以本次实际复验为准。')
                emit(f'当前最佳模型：auc={best[0]:.4f} | auc_point={best[1]:.4f}')
            else:
                emit('未发现已有模型，将直接开始训练。')
            emit(line_sep)
            for _ in range(5):
                emit('')

            # 指标日志仅记录本轮和选择前最佳模型的对比，不再比较首轮或上一轮。
            header = 'epoch\tauc\tauc_point\tbest_before_auc\tbest_before_point\tdelta_auc_best\tdelta_point_best\tbest_after_auc\tbest_after_point\ttrain_loss\ttrain_acc\tsaved\n'
            if best is not None:
                header += f'pretrain\t{best[0]:.8f}\t{best[1]:.8f}\t-\t-\t-\t-\t{best[0]:.8f}\t{best[1]:.8f}\t-\t-\tno\n'
            (run_dir / 'metrics.txt').write_text(header, encoding='utf-8-sig')
            optimizer = torch.optim.AdamW(model.parameters(), lr=s.lr, weight_decay=s.weight_decay)
            loader = DataLoader(data, batch_size=s.batch_size, shuffle=True, generator=torch.Generator().manual_seed(s.seed))
            for epoch in range(1, s.epochs + 1):
                if epoch > 1:
                    for _ in range(3):
                        emit('')
                emit(line_sep)
                emit(f'现在开始第{epoch}轮训练，一共{s.epochs}轮')
                begin = time.monotonic()
                model.train()
                num = right = 0
                loss_sum = 0.
                with lock:
                    zhuangtai.update(active=True, epoch=epoch, num=0, total=len(data), loss=0., right=0, begin=begin)
                for batch in loader:
                    a, b, h, y_map, y_win, y_point, mask, weight = (x.to(device) for x in batch)
                    optimizer.zero_grad(set_to_none=True)
                    maps, win, point = model(a, b, h)
                    loss_map = -(y_map * f.log_softmax(maps, dim=1)).sum(1)
                    loss_win = f.binary_cross_entropy_with_logits(win, y_win, reduction='none')
                    loss_point = f.smooth_l1_loss(point, y_point, reduction='none') * mask
                    loss = ((s.loss_map * loss_map + s.loss_win * loss_win + s.loss_point * loss_point) * weight).sum() / weight.sum()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
                    optimizer.step()
                    n = len(a)
                    num += n
                    right += ((win.detach() >= 0) == (y_win >= .5)).sum().item()
                    loss_sum += loss.item() * n
                    with lock:
                        zhuangtai.update(num=num, loss=loss_sum, right=right)
                with lock:
                    zhuangtai.update(active=False)
                emit(f'第{epoch}/{s.epochs}轮训练完成 | 进度 {num}/{len(data)} (100%) | 本轮时长 {time.monotonic()-begin:.2f}s | loss={loss_sum/num:.5f} | acc={right/num:.2%}')
                emit(line_sep)
                emit(f'现在进行第{epoch}轮验证')
                val_lines = [f'第{epoch}轮验证']
                score = validate(model, summer, device, val_emit)
                emit(line_sep)
                emit(f'现在进行第{epoch}轮模型选择')

                # 比较对象始终是本轮选择前已经保存的最佳模型。
                best_before = best
                if best_before is None:
                    emit('当前没有已保存模型，本轮验证后直接保存。')
                    before_auc = before_point = delta_auc = delta_point = '-'
                else:
                    before_auc = f'{best_before[0]:.8f}'
                    before_point = f'{best_before[1]:.8f}'
                    delta_auc = f'{score[0]-best_before[0]:+.8f}'
                    delta_point = f'{score[1]-best_before[1]:+.8f}'
                    emit(f'当前最佳模型 | auc={best_before[0]:.4f} | auc_point={best_before[1]:.4f}')
                    emit(f'本轮验证模型 | auc={score[0]:.4f} | auc_point={score[1]:.4f}')
                    emit(f'相对当前最佳模型 | auc {100*(score[0]-best_before[0]):+.2f}个百分点 | auc_point {100*(score[1]-best_before[1]):+.2f}个百分点')
                saved = best_before is None or score > best_before
                if saved:
                    # 先比较 auc，再比较 auc_point；完全相同不覆盖。
                    ckpt = dict(state={k: v.detach().cpu() for k, v in model.state_dict().items()}, config=config, auc=score[0], auc_point=score[1], epoch=epoch, signature=sha, validation_signature=val_sha, run_time=run_time.isoformat(), run_dir=run_dir.name)
                    tmp = s.model_path.with_suffix('.tmp')
                    torch.save(ckpt, tmp)
                    tmp.replace(s.model_path)
                    best = score
                    best_info = dict(epoch=epoch, run_time=run_time.isoformat(), run_dir=run_dir.name)
                    wait = 0
                    saved_num += 1
                    (run_dir / 'best_validation.txt').write_text('\n'.join(val_lines) + '\n', encoding='utf-8-sig')
                    emit('模型选择结果：保存首个模型。' if best_before is None else '模型选择结果：指标提高，更新最佳模型。')
                else:
                    wait += 1
                    emit('模型选择结果：指标未提高，保留原最佳模型。')
                emit(f'保留的最佳模型 | auc={best[0]:.4f} | auc_point={best[1]:.4f} | 来源第{best_info["epoch"]}轮')
                with (run_dir / 'metrics.txt').open('a', encoding='utf-8') as metrics:
                    metrics.write(f'{epoch}\t{score[0]:.8f}\t{score[1]:.8f}\t{before_auc}\t{before_point}\t{delta_auc}\t{delta_point}\t{best[0]:.8f}\t{best[1]:.8f}\t{loss_sum/num:.8f}\t{right/num:.8f}\t{"yes" if saved else "no"}\n')
                emit(line_sep)
                if s.patience > 0 and wait >= s.patience:
                    break

            for _ in range(5):
                emit('')
            emit(line_sep)
            summary = [
                '当前最佳模型信息：',
                f'模型：ann_cnn_gru | 文件：{s.model_path.name}',
                f'auc={best[0]:.4f} | auc_point={best[1]:.4f}',
                f'模型来源：{best_info["run_time"]} | 第{best_info["epoch"]}轮 | 日志目录：{best_info["run_dir"]}',
                '本次训练总信息：',
                f'启动时间：{run_time.isoformat()}',
                f'实际训练轮数：{epoch}/{s.epochs} | 模型保存次数：{saved_num}',
                f'结束原因：{"达到最大轮数" if epoch == s.epochs else f"连续{wait}轮指标未提高，提前停止"}',
                f'训练设备：{device} | 常规赛场次：夏季{len(summer)}、秋季{len(autumn)} | 训练样本：{len(data)}',
                f'总耗时：{time.monotonic()-start:.1f}s',
                f'本次日志目录：{run_dir}',
            ]
            for line in summary:
                emit(line)
            emit(line_sep)
            (run_dir / 'summary.txt').write_text('\n'.join(summary) + '\n', encoding='utf-8-sig')
        except BaseException:
            with lock:
                zhuangtai.update(active=False)
            emit(traceback.format_exc())
            raise
        finally:
            done.set()
            thread.join()


if __name__ == '__main__':
    main()
