"""
本文件的作用是：读取 TXT 数据、构造历史特征、完成 BO3 到 BO5 概率迁移，以及夏季验证和秋季预测递推。
本文件的外部依赖包（就是导包有哪些）：hashlib（指纹）、collections（字典）、functools（缓存）、torch（推理）、setting、model（内部模块）。
本文件设计函数：read_txt、read_match、get_rows、record、zhengli、feature、make_samples、get_device、signature、overtime_rate、bo_paths、walk（内部）、get_bo_dist、predict_one、run_bracket、resolve（内部）、validate、main、emit（内部）。
本文件的main运行作用：加载最佳混合模型，按秋季赛程逐场预测，并将终端内容写入 result/predict.txt。
"""

import hashlib
from collections import defaultdict
from functools import lru_cache
import torch
import setting as s
from model import net, feature_num


# #函数名：read_txt
#函数作用：读取 TXT，去掉注释和空行并按空白切分。
#输入参数：name，data 目录中的文件名。
#输出参数：二维字符串列表。
def read_txt(name):
    return [line.split('#',1)[0].split() for line in (s.data_dir / name).read_text(encoding='utf-8-sig').splitlines()
            if line.split('#',1)[0].strip()]


# #函数名：read_match
#函数作用：解析某季常规赛，验证比分并识别加赛及小分有效性。
#输入参数：season，summer 或 autumn。
#输出参数：按日期排序的比赛字典列表。
def read_match(season):
    rows = []
    for date,a,b,p,q,x,d,y,w in read_txt(season + '.txt'):
        p,q,x,d,y = map(int,(p,q,x,d,y))
        if a == b or w not in (a,b) or min(x,d,y) < 0 or max(x,y) > 2 or x+d+y not in (2,3,4):
            raise ValueError(f'非法常规赛记录：{date} {a} {b}')
        # 06-12 DOU5 vs Wolves 的小分 16:0 明显异常；不把它当真实分差训练。
        point_ok = not (date == '2026-06-12' and {a,b} == {'dou5','wolves'}) and min(p,q) >= 0
        # WIKI的完整比分包含加赛。保留真实三项；训练常规局概率时单独剥离加赛。
        n = x+d+y
        regular = [x,d,y]
        if n == 4:
            regular[0 if x>y else 2 if y>x else 1] -= 1
            if regular[0] != regular[2]:
                raise ValueError(f'加赛前大分不相等：{date} {a} {b}')
        rows.append(dict(date=date,a=a,b=b,p=p,q=q,x=x,d=d,y=y,w=w,n=n,
                         regular=regular,point_ok=point_ok,season=season))
    return sorted(rows,key=lambda r:r['date'])


# #函数名：get_rows
#函数作用：读取固定的夏秋常规赛数据。
#输入参数：无。
#输出参数：(summer, autumn)，两季比赛列表。
def get_rows():
    return read_match('summer'), read_match('autumn')


# #函数名：record
#函数作用：将比赛转成指定战队视角的七维特征。
#输入参数：r，比赛字典；team，指定战队。
#输出参数：七维数值列表。
def record(r, team):
    if team == r['a']:
        x,y,p,q = r['x'],r['y'],r['p'],r['q']
    else:
        x,y,p,q = r['y'],r['x'],r['q'],r['p']
    return [1.0 if r['w']==team else -1.0, x/r['n'], y/r['n'],
            max(-1.,min(1.,(p-q)/(5*r['n']))) if r['point_ok'] else 0.,
            r['d']/r['n'],1.,float(r['point_ok'])]


# #函数名：zhengli
#函数作用：截取最近 n 场，不足在左侧补零。
#输入参数：rows，比赛列表；team，战队；n，窗口长度。
#输出参数：n×7 的数值列表。
def zhengli(rows, team, n):
    v = [record(r,team) for r in rows[-n:]]
    return [[0.]*feature_num for _ in range(n-len(v))]+v


# #函数名：feature
#函数作用：提取双方近况和直接交手的时间序列。
#输入参数：rows，历史比赛；a、b，战队；history_len、h2h_len，窗口长度（可选）。
#输出参数：三个 float32 张量，分别对应 A、B 和直接交手。
def feature(rows,a,b,history_len=None,h2h_len=None):
    history_len = s.history_len if history_len is None else history_len
    h2h_len = s.h2h_len if h2h_len is None else h2h_len
    ra = [r for r in rows if a in (r['a'],r['b'])]
    rb = [r for r in rows if b in (r['a'],r['b'])]
    h = [r for r in rows if {a,b}=={r['a'],r['b']}]
    return tuple(torch.tensor(x,dtype=torch.float32) for x in
                 (zhengli(ra,a,history_len),zhengli(rb,b,history_len),zhengli(h,a,h2h_len)))


# #函数名：make_samples
#函数作用：将180场常规赛转为监督学习样本，目标场及未来场不进入特征。
#输入参数：summer、autumn，两季常规赛记录。
#输出参数：八个张量：A历史、B历史、交手历史、局结果标签、胜负标签、小分标签、小分掩码及权重。
def make_samples(summer, autumn):
    all_rows = summer + autumn
    if len(summer)!=90 or len(autumn)!=90 or any(r['season']!='summer' for r in summer) or any(r['season']!='autumn' for r in autumn):
        raise ValueError('训练集必须为夏秋常规赛各90场')
    samples = []
    for r in all_rows:
        # 同一天比赛也不进入历史，保证没有用目标场次或未来比分做特征。
        history = [z for z in all_rows if z['date'] < r['date']]
        a,b,h = feature(history,r['a'],r['b'])
        v = record(r,r['a'])
        samples.append((a,b,h,torch.tensor([x/sum(r['regular']) for x in r['regular']]),torch.tensor(float(r['w']==r['a'])),
                        torch.tensor(v[3]),torch.tensor(v[6]),torch.tensor(s.summer_weight if r['season']=='summer' else 1.)))
    return tuple(torch.stack(x) for x in zip(*samples))


# #函数名：get_device
#函数作用：依据设置和 CUDA 可用性选择计算设备。
#输入参数：无。
#输出参数：torch.device 对象。
def get_device():
    if s.device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(s.device)


# #函数名：signature
#函数作用：计算数据与模型版本指纹，防止使用不兼容权重。
#输入参数：validation，是否额外纳入验证与赛程文件。
#输出参数：SHA-256 十六进制字符串。
def signature(validation=False):
    sha=hashlib.sha256()
    files = ('summer.txt','autumn.txt')
    if validation:
        files += ('summer_rank.txt','validation.txt','schedule.txt')
    for name in files:
        sha.update((s.data_dir/name).read_bytes())
    sha.update(b'ivl_v3_ann_cnn_gru_wdl_skip')
    return sha.hexdigest()


# #函数名：overtime_rate
#函数作用：根据常规赛同分记录估计加赛频率。
#输入参数：rows，常规赛历史。
#输出参数：拉普拉斯平滑后的加赛概率。
def overtime_rate(rows):
    # 只从常规赛中统计常规局同分后进入加赛的频率；拉普拉斯平滑。
    ties = [r for r in rows if r['regular'][0] == r['regular'][2]]
    return (sum(r['n']==4 for r in ties)+1)/(len(ties)+2)


# #函数名：bo_paths
#函数作用：枚举赛制的常规局终局比分与路径数量。
#输入参数：bo，常规赛制局数（3或5）。
#输出参数：(三项比分, 路径数) 元组的集合。
@lru_cache(None)
def bo_paths(bo):
    # 枚举合法终局；a/d/b 分别为 A 胜/平/B 胜的局数。
    paths=defaultdict(int)
    # #函数名：walk
    #函数作用：递归枚举胜平败三种下一局结果，终局时记录路径。
    #输入参数：a、d、b，A胜、平、败局数。
    #输出参数：无返回值；更新 paths 字典。
    def walk(a,d,b):
        n=a+d+b
        stop = n==bo or (bo==3 and n==2 and max(a,b)==2)
        if bo==5:
            stop = stop or (n==3 and max(a,b)==3) or (n==4 and (max(a,b)==3 or (max(a,b)==2 and d==2)))
        if stop:
            paths[(a,d,b)]+=1
            return
        walk(a+1,d,b); walk(a,d+1,b); walk(a,d,b+1)
    walk(0,0,0)
    return tuple(paths.items())


# #函数名：get_bo_dist
#函数作用：将单局概率转换为含决胜和加赛的整场联合概率。
#输入参数：probs，单局胜平败概率；tie_win，同分时A胜概率；extra_rate，加赛概率；bo，赛制。
#输出参数：以 (胜者下标, 胜, 平, 败) 为键的概率字典。
def get_bo_dist(probs,tie_win,extra_rate,bo=5):
    # WIKI口径：加赛也计入胜/平/败三项。只在常规局同分时可能加赛。
    dist=defaultdict(float)
    for (a,d,b),count in bo_paths(bo):
        prob=count*probs[0]**a*probs[1]**d*probs[2]**b
        if a>b:
            dist[(0,a,d,b)]+=prob
        elif b>a:
            dist[(1,a,d,b)]+=prob
        else:
            dist[(0,a,d,b)]+=prob*(1-extra_rate)*tie_win
            dist[(1,a,d,b)]+=prob*(1-extra_rate)*(1-tie_win)
            dist[(0,a+1,d,b)]+=prob*extra_rate*probs[0]
            dist[(1,a,d,b+1)]+=prob*extra_rate*probs[2]
            dist[(0,a,d+1,b)]+=prob*extra_rate*probs[1]*tie_win
            dist[(1,a,d+1,b)]+=prob*extra_rate*probs[1]*(1-tie_win)
    return dist


# #函数名：predict_one
#函数作用：预测整场胜者概率和对应最可能的三项比分。
#输入参数：model，网络；rows，历史；a、b，战队；device，设备；bo，赛制。
#输出参数：包含双方、胜负战队、比分及置信度的字典。
@torch.inference_mode()
def predict_one(model, rows, a, b, device, bo=5):
    f=feature(rows,a,b,model.history_len,model.h2h_len)
    maps,win,point=model(*(x.unsqueeze(0).to(device) for x in f))
    probs=maps.softmax(1)[0].cpu().tolist()
    # 胜负头与小分差头共同估计大分同分时的胜负。
    tie_win=torch.sigmoid(win + 2*point).item()
    dist=get_bo_dist(probs,tie_win,overtime_rate(rows),bo)
    pa=sum(v for k,v in dist.items() if k[0]==0)
    side=0 if pa>=0.5 else 1
    best=max((k for k in dist if k[0]==side),key=lambda k:dist[k])
    return dict(a=a,b=b,w=(a,b)[side],l=(b,a)[side],score=best[1:],conf=pa if side==0 else 1-pa)


names={'act':'ACT','asc':'ASC','dou5':'DOU5','fpx.zq':'FPX.ZQ','gg':'成都GG','gr':'GR','gw':'GW','mrc':'MRC','te':'TE','wbg':'北京WBG','wolves':'成都Wolves'}


# #函数名：run_bracket
#函数作用：按排名和已预测晋级关系逐场递推季后赛。
#输入参数：model，网络；rows，常规赛历史；season，赛季；device，设备；emit，输出回调。
#输出参数：以场次编号为键的预测字典。
def run_bracket(model,rows,season,device,emit=print):
    model.eval()
    rank=read_txt(season+'_rank.txt')[0]
    games={}
    # #函数名：resolve
    #函数作用：将排名或晋级席位转换为具体战队。
    #输入参数：slot，席位代码。
    #输出参数：战队名称字符串。
    def resolve(slot):
        if slot.startswith('r'): return rank[int(slot[1:])-1]
        if slot in ('high','low'):
            losers=sorted([games['m2']['l'],games['m3']['l']],key=rank.index)
            return losers[0 if slot=='high' else 1]
        return games[slot[1:]][slot[0]]
    for mid,ds,da,sa,sb in read_txt('schedule.txt'):
        a,b=resolve(sa),resolve(sb)
        if a==b: raise ValueError(f'{mid} 出现同队对阵')
        g=predict_one(model,rows,a,b,device)
        games[mid]=g
        date=ds if season=='summer' else da
        date=('2027-' if season=='autumn' and date.startswith('01-') else '2026-')+date
        score=g['score']
        emit(f'{mid} {date} {names[a]} vs {names[b]} | 胜：{names[g["w"]]} 负：{names[g["l"]]} | 大比分(胜:平:败)：{score[0]}:{score[1]}:{score[2]} | 预测胜者置信度：{g["conf"]:.2%}')
    emit(f'附加赛晋级：{names[games["p1"]["w"]]}、{names[games["p3"]["w"]]}；冠军：{names[games["m8"]["w"]]}；亚军：{names[games["m8"]["l"]]}')
    return games


# #函数名：validate
#函数作用：递推夏季季后赛，与实际结果比较计算指标。
#输入参数：model，网络；summer，夏季常规赛；device，设备；emit，输出回调。
#输出参数：(auc, auc_point)，两个命中率。
@torch.inference_mode()
def validate(model,summer,device,emit=print):
    games=run_bracket(model,summer,'summer',device,emit)
    n=ok=ok_point=0
    emit('—— 与夏季实际结果比较 ——')
    for mid,date,a,b,x,d,y,w in read_txt('validation.txt'):
        x,d,y=int(x),int(d),int(y)
        g=games[mid]
        same_w=g['w']==w
        same_pair={a,b}=={g['a'],g['b']}
        actual=(x,d,y) if g['a']==a else (y,d,x)
        same_score=same_pair and g['score']==actual
        ok+=same_w; ok_point+=same_score; n+=1
        emit(f'{mid} 实际 {names[a]} {x}:{d}:{y} {names[b]} 胜者 {names[w]} | 胜者{"正确" if same_w else "错误"} | 比分{"正确" if same_score else "错误"}{"（对阵不同）" if not same_pair else ""}')
    if n!=len(games): raise ValueError('验证场次与赛程不一致')
    emit(f'auc={ok}/{n}={ok/n:.4f} | auc_point={ok_point}/{n}={ok_point/n:.4f}')
    return ok/n,ok_point/n


# #函数名：main
#函数作用：读取唯一最佳模型，递推秋季季后赛并输出 TXT。
#输入参数：无。
#输出参数：无返回值；生成 result/predict.txt。
def main():
    device=get_device()
    torch.set_num_threads(s.cpu_threads)
    if not s.model_path.exists():
        raise SystemExit('找不到最佳模型，请先运行 train.py。')
    ckpt=torch.load(s.model_path,map_location=device,weights_only=True)
    if ckpt['signature'] != signature() or ckpt.get('validation_signature') != signature(validation=True):
        raise SystemExit('数据或模型版本已更改，请重新训练。')
    model=net(**ckpt['config']).to(device)
    model.load_state_dict(ckpt['state'])
    summer,autumn=get_rows()
    lines=[]
    # #函数名：emit
    #函数作用：打印预测信息并收集文本。
    #输入参数：line，输出字符串。
    #输出参数：无返回值；打印并向 lines 追加。
    def emit(line):
        print(line,flush=True);lines.append(line)
    emit(f'2026 IVL 秋季赛预测 | 模型 {model.kind} | 夏季验证 auc={ckpt["auc"]:.4f}, auc_point={ckpt["auc_point"]:.4f}')
    emit(f'模型来源：{ckpt.get("run_time", "旧版未记录训练启动时间")} | 保存轮次：{ckpt.get("epoch", "未知")} | 训练日志目录：{ckpt.get("run_dir", "旧版未记录")}')
    emit('数据截止 2026-12-06；预测胜者置信度为模型概率，不是已知准确率。')
    emit('秋季赛单场日期按已公布阶段日期及夏季同赛制暂排，最终以官方赛程为准。')
    run_bracket(model,summer+autumn,'autumn',device,emit)
    s.result_dir.mkdir(exist_ok=True)
    (s.result_dir/'predict.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')

if __name__=='__main__':
    main()
