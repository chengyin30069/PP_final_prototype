"""Figure: Qwen2.5-1.5B tokens/s with the exact shared-read kernel, the approx kernel and attention skipped. usage: fig_qwen.py <run folder> <out png>"""
import os, sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in ('/mnt/c/Windows/Fonts/msjh.ttc', '/mnt/c/Windows/Fonts/msjhbd.ttc'):
    if os.path.exists(f): fm.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'DejaVu Sans']; plt.rcParams['axes.unicode_minus'] = False
D, OUT = sys.argv[1:3]; FG, MU, GRID = '#14181f', '#56606e', '#c9ced6'
ROWS = (('exact N=128', '精確共用讀取 kernel', '#5b6b80'), ('approx', '近似 kernel', '#e34948'), ('no attention (upper bound)', '完全不算 attention\n（任何 attention kernel 的上限）', '#b7bec8'))
fig, axs = plt.subplots(1, 2, figsize=(14.2, 4.9), layout='constrained', facecolor='white', sharex=True)
for ax, S in zip(axs, (32768, 65536)):
    t = pd.read_csv(f'{D}/time_{S}.csv'); t['key'] = t.method.where(~t.method.str.startswith('approx'), 'approx'); med = t.groupby(['key', 'article']).tokens_per_second.median()
    q = pd.read_csv(f'{D}/quality_{S}.csv'); q = q[q.method.str.startswith('approx')]
    base = med['exact N=128'].mean()
    for y, (k, lab, col) in enumerate(ROWS[::-1]):
        x = med[k]; ax.barh(y, x.mean(), height=.56, color=col, zorder=2)
        ax.scatter(x.values, [y] * len(x), s=16, color='white', edgecolor=FG, linewidth=.8, zorder=3)
        note = f'{x.mean():.0f} tok/s' + ('' if k == 'exact N=128' else f'（{x.mean() / base:.2f} 倍）')
        ax.text(max(x.max(), x.mean()) + 5, y, note, va='center', fontsize=11, color=FG)
    ax.set_yticks(range(3)); ax.set_yticklabels([r[1] for r in ROWS[::-1]], fontsize=11, color=FG); ax.set_xlim(0, 225)
    ax.set_title(f'{S // 1024}K', fontsize=14, weight='bold', color=FG, loc='left', pad=22)
    ax.text(0, 1.02, f'近似 kernel 的品質：下一個字相同 {int(q.top1_same.sum())}/{len(q)}，KL {q.kl.mean():.3f}', transform=ax.transAxes, ha='left', va='bottom', fontsize=10.5, color=MU)
    ax.set_xlabel('tokens/s（B=1，越高越好）', color=MU)
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.spines['bottom'].set_color(GRID); ax.tick_params(length=0, colors=MU); ax.tick_params(axis='y', colors=FG); ax.grid(axis='x', alpha=.18, zorder=0)
fig.suptitle('Qwen2.5-1.5B 實際解碼：近似 kernel 在 64K 快 1.24 倍、32K 快 1.10 倍', fontsize=15, weight='bold', color=FG)
fig.supxlabel('RTX 5070 Ti，B=1，FP16，預先配置 KV＋CUDA Graph（整步錄成一張圖）。組裡 3 篇 LongBench 文章，每篇 5 輪、每輪 128 個 token；長條是平均，白點是每篇文章。\n'
              '判定標準在第一次跑真實 Qwen 文章前鎖定：32K「稍快」、64K「明顯快」，品質兩個長度都通過。attention 以外（MLP、投影等）每個 token 約 5.5 ms，所以上限約 181 tok/s。', fontsize=10, color=MU)
fig.savefig(OUT, dpi=150); print('wrote', OUT)
