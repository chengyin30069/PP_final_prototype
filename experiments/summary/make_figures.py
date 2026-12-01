"""整理結果：從 repo 裡已經有的結果檔畫 6 張圖，並寫出 summary.md（圖裡的數字和倍數）。
不跑任何量測，只讀 experiments/ 底下的 CSV / JSONL。
Draws the 6 result figures and a number table (summary.md) from the result files already in the repo. Runs no measurements.

用法 / usage（在 repo 根目錄 / from the repo root）：
    python experiments/summary/make_figures.py                 # 中文，輸出到 experiments/summary/figures/
    python experiments/summary/make_figures.py --lang en       # English, written to experiments/summary/figures_en/
    python experiments/summary/make_figures.py --out 某個資料夾

圖 / figures：
    1_speed_qwen.png         Qwen2.5-1.5B 整個模型的 tokens/s（32K、64K，B=1）：從 main 到近似 kernel
    2_speed_vs_length.png    整個模型的 tokens/s 隨長度變化（128～64K，B=1，兩個模型）
    3_kernel_bandwidth.png   attention kernel 時間和「把 KV 讀一遍」的下限
    4_ablation.png           拆解實驗：拿掉一項做法後慢幾倍
    5_approx_vs_papers.png   Llama-3.1-8B：近似 kernel 跟 FFD、S²ANTA 比（時間、KL）
    6_longbench_v2.png       LongBench v2：答案有沒有變、答對率

顏色只標我們的兩個 kernel（藍：共用讀取 kernel，橘：近似 kernel），其他都是灰色。
Only our two kernels are colored (blue: shared-read kernel, orange: approximate kernel); everything else is gray.
"""
import argparse, collections, csv, json, os, statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.path.abspath(os.path.join(HERE, '..', '..')), help='repo 根目錄 / repo root')
ap.add_argument('--lang', choices=('zh', 'en'), default='zh')
ap.add_argument('--out', default=None, help='預設 figures/（en：figures_en/）')
A = ap.parse_args()
EN = A.lang == 'en'
A.out = A.out or os.path.join(HERE, 'figures_en' if EN else 'figures')
SR = f'{A.root}/experiments/shared_read_kernel/results'
AK = f'{A.root}/experiments/approx_kernel'
os.makedirs(A.out, exist_ok=True)


def T(zh, en):
    """同一個位置的中文和英文；--lang 決定用哪個。"""
    return en if EN else zh


def X(v, d=2):
    """倍數：中文寫「2.50 倍」，英文寫「2.50×」。"""
    return f'{v:.{d}f}×' if EN else f'{v:.{d}f} 倍'


# ---------- 樣式 ----------
EXACT, APPROX = '#2a78d6', '#eb6834'          # 我們的兩個 kernel（色盲檢查通過）
GRAY, GRAY_DARK = '#b0afa8', '#6f6e69'         # 其他方法、精確對照
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#898781', '#e1e0d9'


def setup_font():
    if EN:
        for f in ('/mnt/c/Windows/Fonts/arial.ttf', '/mnt/c/Windows/Fonts/arialbd.ttf', 'C:/Windows/Fonts/arial.ttf', 'C:/Windows/Fonts/arialbd.ttf'):
            if os.path.exists(f):
                fm.fontManager.addfont(f)
        have = {f.name for f in fm.fontManager.ttflist}
        for name in ('Arial', 'Liberation Sans', 'Helvetica'):
            if name in have:
                plt.rcParams['font.family'] = [name, 'DejaVu Sans']
                return
        return                                  # matplotlib 內建的 DejaVu Sans
    for f in ('/mnt/c/Windows/Fonts/msjh.ttc', '/mnt/c/Windows/Fonts/msjhbd.ttc', 'C:/Windows/Fonts/msjh.ttc', 'C:/Windows/Fonts/msjhbd.ttc'):
        if os.path.exists(f):
            fm.fontManager.addfont(f)
    have = {f.name for f in fm.fontManager.ttflist}
    for name in ('Noto Sans CJK TC', 'Noto Sans TC', 'Source Han Sans TC', 'Microsoft JhengHei', 'PingFang TC', 'Heiti TC'):
        if name in have:
            plt.rcParams['font.family'] = [name, 'DejaVu Sans']
            return
    print('警告：找不到中文字型，圖裡的中文會變成方框。請安裝 Noto Sans CJK TC。')


setup_font()
plt.rcParams.update({
    'font.size': 10.5, 'axes.edgecolor': '#c3c2b7', 'axes.linewidth': 0.8, 'axes.labelcolor': INK2,
    'xtick.color': MUTED, 'ytick.color': INK, 'xtick.labelsize': 9.5, 'ytick.labelsize': 10.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    'savefig.dpi': 200, 'axes.unicode_minus': False})
med = statistics.median


def read(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def title(fig, text, note=None):
    fig.text(0.012, 0.985, text, ha='left', va='top', fontsize=13.5, color=INK, fontweight='bold')
    if note:
        fig.text(0.012, 0.012, note, ha='left', va='bottom', fontsize=8.5, color=MUTED)


def style_hbar(ax):
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)


def hbars(ax, labels, vals, colors, texts, xmax, room=False):
    """水平長條：由上往下照 labels 的順序；texts 寫在長條右邊（白底，參考線從後面經過）。
    room=True 時上方多留一列，給參考線的說明文字。"""
    y = list(range(len(labels)))
    ax.barh(y, vals, height=0.62, color=colors, edgecolor='white', linewidth=1.5)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(labels) - 0.5, -1.15 if room else -0.5)
    ax.set_xlim(0, xmax)
    style_hbar(ax)
    for yi, v, t in zip(y, vals, texts):
        ax.text(v + xmax * 0.012, yi, t, va='center', ha='left', fontsize=9.5, color=INK2, zorder=4,
                bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none'))


def ref_line(ax, x, text, color=INK2, left=False):
    """參考線（例如上限、下限），說明文字放在上方留白那一列（left=True 時寫在線的左邊）。"""
    ax.axvline(x, color=color, lw=1, zorder=3)
    ax.text(x, -0.88, f'{text} ' if left else f' {text}', ha='right' if left else 'left', va='center', fontsize=8.5, color=color)


def emphasize(ax, ours):
    """我們的方法的標籤用黑色粗體，其他用灰色。"""
    for t in ax.get_yticklabels():
        if t.get_text() in ours:
            t.set_fontweight('bold')
        else:
            t.set_color(INK2)


def save(fig, name):
    fig.savefig(os.path.join(A.out, name))
    plt.close(fig)
    print(T('寫出', 'wrote'), os.path.join(A.out, name))


md = [T('# 結果整理（自動產生，請不要手改）', '# Results (generated; do not edit by hand)'), '',
      T(f'由 `experiments/summary/make_figures.py` 從 repo 裡的結果檔算出。RTX 5070 Ti（16 GB，WSL2），FP16。',
        'Computed by `experiments/summary/make_figures.py --lang en` from the result files in the repo. RTX 5070 Ti (16 GB, WSL2), FP16.'), '']

# ---------- 資料 ----------
def graph_long(model):
    """8K–64K，B=1，CUDA Graph 那一輪（同一輪裡有 HF、main、main＋Graph、共用讀取＋Graph）。
    3 篇文章 × 3 次一起取中位數，跟 shared_read_kernel/README.md 的表一樣（llm_summary.csv 是先每篇取中位數，數字會差一點）。"""
    d = collections.defaultdict(list)
    for r in read(f'{SR}/graph_{model}_b1/llm.csv'):
        n = int(r['n_split']) if r['method'] == 'custom_split' else 0
        d[(int(r['target_seq_len']), n)].append(float(r['tokens_per_second']))
    out = {}
    for S in sorted({k[0] for k in d}):
        best = lambda *ns: max(med(d[(S, n)]) for n in ns if (S, n) in d)
        out[S] = dict(hf=med(d[(S, 0)]), main=best(64, 128), main_g=best(8064, 8128), sr_g=best(7064))
    return out


def short(model):
    """128–4K，B=1（3 篇文章 × 3 次取中位數）。"""
    d = collections.defaultdict(list)
    for r in read(f'{SR}/short_{model}_b1.csv'):
        d[(int(r['target_seq_len']), r['method'], int(r['n_split']))].append(float(r['tokens_per_second']))
    out = {}
    for S in sorted({k[0] for k in d}):
        m = lambda n: med(d[(S, 'custom_split', n)])
        out[S] = dict(hf=med(d[(S, 'hf_sdpa_default', 0)]), main=max(m(16), m(64)), main_g=m(8064), sr_g=m(7064))
    return out


def qwen_run(S):
    """近似 kernel 接進 Qwen2.5-1.5B 那一輪：每篇文章取中位數，再對 3 篇平均。"""
    g = collections.defaultdict(list)
    for r in read(f'{AK}/qwen/results/run/time_{S}.csv'):
        g[(r['method'], r['article'])].append(float(r['tokens_per_second']))
    per = collections.defaultdict(list)
    for (m, _), v in g.items():
        per[m].append(med(v))
    avg = {m: sum(v) / len(v) for m, v in per.items()}
    exact = max((m for m in avg if m.startswith('exact')), key=avg.get)
    pick = lambda p: avg[next(m for m in avg if m.startswith(p))]
    q = [r for r in read(f'{AK}/qwen/results/run/quality_{S}.csv') if r['method'].startswith('approx')]
    return dict(exact=avg[exact], approx=pick('approx'), bound=pick('no attention'),
                top1=sum(int(r['top1_same']) for r in q), n=len(q), kl=sum(float(r['kl']) for r in q) / len(q))


LONG = {m: graph_long(m) for m in ('qwen25', 'llama32')}
SHORT = {m: short(m) for m in ('qwen25', 'llama32')}
QRUN = {S: qwen_run(S) for S in (32768, 65536)}
K = lambda S: f'{S // 1024}K'

# ---------- 圖 1：Qwen2.5-1.5B 整個模型 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
labels = T(['HF 預設', 'main', 'main + 預先配置 KV + Graph', '共用讀取 kernel + 預先配置 KV + Graph', '近似 kernel + 預先配置 KV + Graph'],
           ['HF default', 'main (team kernel)', 'main + prealloc KV + Graph', 'Shared-read + prealloc KV + Graph', 'Approximate + prealloc KV + Graph'])
colors = [GRAY, GRAY, GRAY, EXACT, APPROX]
md += [T('## 1. Qwen2.5-1.5B 整個模型的解碼速度（tokens/s，B=1；組裡的 baseline 是 HF 預設）', '## 1. Qwen2.5-1.5B whole-model decoding speed (tokens/s, B=1; the team baseline is HF default)'), '',
       T('| 長度 | HF 預設 | main | main＋預先配置＋Graph | 共用讀取 kernel＋預先配置＋Graph | 近似 kernel＋預先配置＋Graph | 精確 ÷ HF | 近似 ÷ HF | 近似 ÷ main | attention 不花時間的上限 |',
         '| Length | HF default | main | main + prealloc KV + Graph | Shared-read + prealloc KV + Graph | Approximate + prealloc KV + Graph | Exact ÷ HF | Approx. ÷ HF | Approx. ÷ main | Upper bound if attention took no time |'),
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for ax, S in zip(axes, (32768, 65536)):
    L, Q = LONG['qwen25'][S], QRUN[S]
    vals = [L['hf'], L['main'], L['main_g'], L['sr_g'], Q['approx']]
    texts = [f'{v:.0f}' for v in vals[:3]] + [T(f'{v:.0f}   (HF 的 {v / L["hf"]:.1f} 倍)', f'{v:.0f}   ({v / L["hf"]:.1f}× HF)') for v in vals[3:]]
    hbars(ax, labels, vals, colors, texts, xmax=255, room=True)
    ref_line(ax, Q['bound'], T(f'attention 完全不花時間的上限 {Q["bound"]:.0f}', f'upper bound if attention took no time: {Q["bound"]:.0f}'), MUTED, left=True)
    ax.set_title(K(S), loc='left', fontsize=12, color=INK)
    ax.set_xlabel(T('tokens/s (越高越好)', 'tokens/s (higher is better)'))
    md.append(f'| {K(S)} | {L["hf"]:.1f} | {L["main"]:.1f} | {L["main_g"]:.1f} | {L["sr_g"]:.1f} | {Q["approx"]:.1f} | {X(L["sr_g"] / L["hf"])} | {X(Q["approx"] / L["hf"])} | {X(Q["approx"] / L["main"])} | {Q["bound"]:.0f} |')
emphasize(axes[0], labels[3:])
title(fig, T('Qwen2.5-1.5B 整個模型的解碼速度 (B=1)', 'Qwen2.5-1.5B whole-model decoding speed (B=1)'),
      T(f'近似 kernel 是另一輪量測，同一輪的精確共用讀取 kernel 是 {QRUN[32768]["exact"]:.0f} / {QRUN[65536]["exact"]:.0f} tok/s。main 取試過最快的 N。',
        f'The approximate kernel was measured in a separate run; the exact shared-read kernel gave {QRUN[32768]["exact"]:.0f} / {QRUN[65536]["exact"]:.0f} tok/s in that run. main uses its fastest tried N.'))
fig.subplots_adjust(left=0.27, right=0.98, top=0.80, bottom=0.2, wspace=0.08)
save(fig, '1_speed_qwen.png')
md += ['', T(f'近似 kernel 是另一輪量測（`approx_kernel/qwen/results/run/`），同一輪的精確共用讀取 kernel 是 {QRUN[32768]["exact"]:.1f}／{QRUN[65536]["exact"]:.1f} tok/s，'
             f'跟上表的 {LONG["qwen25"][32768]["sr_g"]:.1f}／{LONG["qwen25"][65536]["sr_g"]:.1f} 對得上。近似 kernel 的品質：下一個字相同 '
             f'{QRUN[32768]["top1"]}/{QRUN[32768]["n"]}（32K）、{QRUN[65536]["top1"]}/{QRUN[65536]["n"]}（64K），KL {QRUN[32768]["kl"]:.3f}、{QRUN[65536]["kl"]:.3f}。',
             f'The approximate kernel was measured in a separate run (`approx_kernel/qwen/results/run/`); the exact shared-read kernel gave {QRUN[32768]["exact"]:.1f} / {QRUN[65536]["exact"]:.1f} tok/s in that run, '
             f'matching {LONG["qwen25"][32768]["sr_g"]:.1f} / {LONG["qwen25"][65536]["sr_g"]:.1f} in the table above. Approximate kernel quality: same next token '
             f'{QRUN[32768]["top1"]}/{QRUN[32768]["n"]} (32K) and {QRUN[65536]["top1"]}/{QRUN[65536]["n"]} (64K); KL {QRUN[32768]["kl"]:.3f} and {QRUN[65536]["kl"]:.3f}.'), '']

# ---------- 圖 2：各長度 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
series = [('hf', T('HF 預設 (組裡的 baseline)', 'HF default (team baseline)'), GRAY, 'o'), ('main', T('main', 'main (team kernel)'), GRAY_DARK, 's'),
          ('sr_g', T('共用讀取 kernel + 預先配置 KV + Graph', 'Shared-read + prealloc KV + Graph'), EXACT, 'o')]
md += [T('## 2. 整個模型的解碼速度隨長度變化（tokens/s，B=1）', '## 2. Whole-model decoding speed vs. context length (tokens/s, B=1)'), '',
       T('| 模型 | 長度 | HF 預設 | main | main＋預先配置＋Graph | 共用讀取 kernel＋預先配置＋Graph | ÷ HF | ÷ main | ÷ main＋Graph |',
         '| Model | Length | HF default | main | main + prealloc KV + Graph | Shared-read + prealloc KV + Graph | ÷ HF | ÷ main | ÷ main + Graph |'), '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for ax, (model, name) in zip(axes, (('qwen25', 'Qwen2.5-1.5B'), ('llama32', 'Llama-3.2-1B'))):
    D = {**SHORT[model], **LONG[model]}
    Ss = sorted(D)
    for key, lab, c, mk in series:
        ax.plot(Ss, [D[S][key] for S in Ss], color=c, lw=2 if key == 'sr_g' else 1.6, marker=mk, ms=4, label=lab)
    for S in Ss:
        r = D[S]
        md.append(f'| {name} | {S if S < 1024 else K(S)} | {r["hf"]:.1f} | {r["main"]:.1f} | {r["main_g"]:.1f} | {r["sr_g"]:.1f} | {X(r["sr_g"] / r["hf"])} | {X(r["sr_g"] / r["main"])} | {X(r["sr_g"] / r["main_g"])} |')
    last = Ss[-1]
    ratio = D[last]['sr_g'] / D[last]['hf']
    ax.annotate(T(f'HF 的\n{ratio:.1f} 倍', f'{ratio:.1f}×\nHF'), (last, D[last]['sr_g']), xytext=(7, 0), textcoords='offset points', ha='left', va='center', fontsize=9.5, color=INK2)
    ax.set_xscale('log', base=2)
    ax.set_xlim(Ss[0] / 1.3, last * 2.4)
    ax.set_xticks(Ss, [str(S) if S < 1024 else K(S) for S in Ss])
    ax.minorticks_off()
    ax.set_ylim(0, None)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(name, loc='left', fontsize=12, color=INK)
    ax.set_xlabel(T('context 長度 (token)', 'context length (tokens)'))
    ax.tick_params(axis='y', colors=MUTED)
axes[0].set_ylabel(T('tokens/s (越高越好)', 'tokens/s (higher is better)'))
axes[0].legend(loc='upper center', bbox_to_anchor=(1.05, 1.22), ncol=3, frameon=False, fontsize=10)
title(fig, T('整個模型的解碼速度和 context 長度 (B=1)', 'Whole-model decoding speed vs. context length (B=1)'),
      T('128–4K 和 8K–64K 是兩輪量測，3 篇文章 × 3 次取中位數。main 取試過最快的 N。',
        '128–4K and 8K–64K are two separate runs; each point is the median of 3 articles × 3 trials. main uses its fastest tried N.'))
fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.17, wspace=0.18)
save(fig, '2_speed_vs_length.png')
md.append('')

# ---------- 圖 3：kernel 時間和頻寬下限 ----------
P = {(r['model'], int(r['batch_size']), int(r['seq_len']), r['method']): r for r in read(f'{SR}/pytorch_flash.csv')}
cases = [('qwen25', 1, 65536, T('Qwen2.5-1.5B，64K，B=1', 'Qwen2.5-1.5B, 64K, B=1')), ('llama32', 1, 65536, T('Llama-3.2-1B，64K，B=1', 'Llama-3.2-1B, 64K, B=1')),
         ('qwen25', 4, 32768, T('Qwen2.5-1.5B，32K，B=4', 'Qwen2.5-1.5B, 32K, B=4')), ('llama32', 4, 32768, T('Llama-3.2-1B，32K，B=4', 'Llama-3.2-1B, 32K, B=4'))]
fig, axes = plt.subplots(2, 2, figsize=(11, 5.4), sharey=True)
labels = T(['main', 'PyTorch 內建 Flash', '共用讀取 kernel'], ['main (team kernel)', 'PyTorch built-in Flash', 'Shared-read kernel'])
md += [T('## 3. attention kernel 時間（µs，一層，N=64，量之前清 L2）', '## 3. Attention kernel time (µs, one layer, N=64, L2 flushed before timing)'), '',
       T('| 情況 | main | PyTorch 內建 Flash | 共用讀取 kernel | 讀一遍 KV 的下限（896 GB/s） | 共用讀取 ÷ main | 共用讀取達到的頻寬 |',
         '| Case | main | PyTorch built-in Flash | Shared-read kernel | Floor: read KV once (896 GB/s) | Shared-read speedup over main | Bandwidth reached by shared-read |'), '|---|---:|---:|---:|---:|---:|---:|']
for ax, (m, B, S, name) in zip(axes.flat, cases):
    v = [float(P[(m, B, S, k)]['us_median']) for k in ('main', 'pytorch_flash_folded', 'shared_read')]
    floor = float(P[(m, B, S, 'shared_read')]['kv_read_once_us'])
    hbars(ax, labels, v, [GRAY, GRAY, EXACT], [T(f'{x:.0f} µs   (頻寬 {floor / x * 100:.0f}%)', f'{x:.0f} µs   ({floor / x * 100:.0f}% of peak)') for x in v], xmax=max(v) * 1.45, room=True)
    ref_line(ax, floor, T(f'讀一遍 KV 至少 {floor:.0f} µs', f'read KV once: ≥ {floor:.0f} µs'))
    ax.set_title(name, loc='left', fontsize=11.5, color=INK)
    md.append(f'| {name} | {v[0]:.0f} | {v[1]:.0f} | {v[2]:.0f} | {floor:.0f} | {X(v[0] / v[2], 1)} | {floor / v[2] * 100:.0f}% |')
for ax in axes[1]:
    ax.set_xlabel(T('一層的 attention kernel 時間 (µs，越短越好)', 'attention kernel time per layer (µs, lower is better)'))
for ax in axes[:, 0]:
    emphasize(ax, [labels[2]])
title(fig, T('attention kernel 時間和「把 KV 讀一遍」的下限', 'Attention kernel time vs. the time to read the KV cache once'),
      T('直線：用 896 GB/s 把 K、V 讀一遍至少要的時間。括號：達到這個頻寬的幾 %。三個 kernel 都用 N=64，量之前清 L2。',
        'Vertical line: minimum time to read K and V once at the 896 GB/s peak. In parentheses: share of that peak reached. All three kernels use N=64; L2 flushed before timing.'))
fig.subplots_adjust(left=0.15, right=0.98, top=0.86, bottom=0.14, wspace=0.08, hspace=0.5)
save(fig, '3_kernel_bandwidth.png')
md.append('')

# ---------- 圖 4：拆解實驗 ----------
AB = {(r['model'], int(r['batch_size']), r['variant']): float(r['us_median']) for r in read(f'{SR}/ablation.csv')}
items = [('one_row_in_flight', T('一次只送 1 列讀取 (原本 4 列)', '1 row of loads in flight (not 4)')),
         ('no_shared_read', T('每個 head 各讀各的 KV (不共用讀取)', 'Each head reads its own KV')),
         ('plain_all_reduce', T('一般加總 (原本 halving / doubling)', 'Plain reduction (not halving/doubling)')),
         ('load_2_bytes', T('一次讀 2 bytes (原本 8 bytes)', '2-byte loads (not 8-byte)')),
         ('first_version_merge', T('改回初版的合併', 'First-version merge')), ('barriers_back', T('加回整個 block 的同步', 'Block-wide barriers added back'))]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
md += [T('## 4. 拆解實驗：拿掉一項做法後慢幾倍（64K，B=1，N=64）', '## 4. Ablation: slowdown when one technique is removed (64K, B=1, N=64)'), '',
       T('| 拿掉的做法 | Qwen2.5-1.5B | Llama-3.2-1B |', '| Change | Qwen2.5-1.5B | Llama-3.2-1B |'), '|---|---:|---:|']
rows = {k: [] for k, _ in items}
for ax, (m, name) in zip(axes, (('qwen25', 'Qwen2.5-1.5B'), ('llama32', 'Llama-3.2-1B'))):
    base = AB[(m, 1, 'shared_read')]
    v = [AB[(m, 1, k)] / base for k, _ in items]
    for (k, _), x in zip(items, v):
        rows[k].append(x)
    hbars(ax, [lab for _, lab in items], v, [EXACT] * len(v), [X(x) for x in v], xmax=2.6, room=True)
    ref_line(ax, 1, T('1 = 沒差', '1 = no change'))
    ax.set_title(name, loc='left', fontsize=12, color=INK)
    ax.set_xlabel(T('拿掉後的 kernel 時間 ÷ 原本', 'kernel time after the change ÷ before'))
for (k, lab) in items:
    md.append(f'| {lab} | {X(rows[k][0])} | {X(rows[k][1])} |')
title(fig, T('拆解實驗：共用讀取 kernel 拿掉一項做法後慢幾倍 (64K，B=1)', 'Ablation: slowdown of the shared-read kernel when one technique is removed (64K, B=1)'),
      T('每次只拿掉一項，其他不變。Llama-3.2 已經碰到顯存頻寬，所以單獨拿掉一項幾乎看不出差別。',
        'One change at a time, everything else unchanged. Llama-3.2 is already at the memory-bandwidth limit, so removing any single technique barely shows.'))
fig.subplots_adjust(left=0.27, right=0.98, top=0.80, bottom=0.18, wspace=0.08)
save(fig, '4_ablation.png')
md.append('')

# ---------- 圖 5：近似 kernel 跟論文方法比（Llama-3.1-8B） ----------
OURS_APPROX = T('近似 kernel', 'Approximate kernel')
EXACT_FLASH = T('PyTorch 內建 Flash (精確)', 'PyTorch Flash (exact)')
meths = [('ours PCA64 2-bit', OURS_APPROX, APPROX), ('FFD delta=5', 'FFD δ=5', GRAY), ('FFD delta=7', 'FFD δ=7', GRAY),
         ('S2ANTA-flash S=2048', 'S²ANTA-flash S=2048', GRAY), ('S2ANTA-prop S=128', 'S²ANTA-prop S=128', GRAY),
         ('PyTorch Flash (folded)', EXACT_FLASH, GRAY_DARK)]
fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharey=True)
md += [T('## 5. Llama-3.1-8B：近似 kernel 跟 FFD、S²ANTA 比（一步解碼，32 層 attention 加總）', '## 5. Llama-3.1-8B: approximate kernel vs. FFD and S²ANTA (one decode step, sum over 32 attention layers)'), '',
       T('| 長度 | 方法 | kernel 時間（ms） | 近似 kernel 快幾倍 | KL（越低越好） | 下一個字相同 |',
         '| Length | Method | Kernel time (ms) | Approximate kernel speedup | KL (lower is better) | Same next token |'), '|---|---|---:|---:|---:|---:|']
for col, S in enumerate((32768, 65536)):
    per = collections.defaultdict(float)
    for r in read(f'{AK}/results/confirm_pca64/descr{S}_time.csv'):
        per[(r['method'], r['doc'])] += float(r['us_median'])
    tm = {m: statistics.mean(v for (mm, _), v in per.items() if mm == m) / 1000 for m, _, _ in meths}
    lg = read(f'{AK}/results/confirm_pca64/descr{S}_logit.csv')
    kl = {m: statistics.mean(float(r['kl']) for r in lg if r['method'] == m) for m, _, _ in meths}
    t1 = {m: sum(int(r['top1_same']) for r in lg if r['method'] == m) for m, _, _ in meths}
    n1 = sum(1 for r in lg if r['method'] == meths[0][0])
    labs, cols = [l for _, l, _ in meths], [c for _, _, c in meths]
    v = [tm[m] for m, _, _ in meths]
    ax = axes[0, col]
    hbars(ax, labs, v, cols, [f'{x:.2f} ms' if i == 0 else T(f'{x:.2f} ms   ({x / v[0]:.1f} 倍)', f'{x:.2f} ms   ({x / v[0]:.1f}×)') for i, x in enumerate(v)], xmax=max(v) * 1.35)
    ax.set_title(T(f'{K(S)}：kernel 時間 (越短越好)', f'{K(S)}: kernel time (lower is better)'), loc='left', fontsize=11.5, color=INK)
    ax.set_xlabel(T('ms (括號：是近似 kernel 的幾倍時間)', 'ms (in parentheses: time relative to the approximate kernel)'))
    ax = axes[1, col]
    k = [kl[m] for m, _, _ in meths]
    for i, (x, c) in enumerate(zip(k, cols)):
        ax.plot([1e-6, x], [i, i], color=GRID, lw=1, zorder=1)
        ax.plot([x], [i], 'o', color=c, ms=8, zorder=2, mec='white', mew=1.5)
        ax.text(x * 1.5, i, f'{x:.1e}' if x < 1e-3 else f'{x:.3f}', va='center', fontsize=9.5, color=INK2)
    ax.set_xscale('log')
    ax.set_xlim(1e-6, 2)
    ax.set_xticks([1e-5, 1e-3, 1e-1], ['0.00001', '0.001', '0.1'])
    ax.minorticks_off()
    ax.set_yticks(range(len(labs)), labs)
    ax.set_ylim(len(labs) - 0.5, -0.5)
    style_hbar(ax)
    ax.set_title(T(f'{K(S)}：下一個字的機率跟精確模型差多少 (KL，越低越好)', f'{K(S)}: next-token distribution vs. exact (KL, lower is better)'), loc='left', fontsize=11.5, color=INK)
    for (m, l, _), x, kk in zip(meths, v, k):
        md.append(f'| {K(S)} | {l} | {x:.2f} | {"—" if m == meths[0][0] else X(x / v[0])} | {kk:.1e} | {t1[m]}/{n1} |')
axes[1, 0].set_xlabel(T('KL (對數刻度)', 'KL (log scale)'))
axes[1, 1].set_xlabel(T('KL (對數刻度)', 'KL (log scale)'))
for ax in axes[:, 0]:
    emphasize(ax, [OURS_APPROX])
title(fig, T('Llama-3.1-8B：近似 kernel 跟兩篇論文的方法比 (一步解碼，32 層 attention)', 'Llama-3.1-8B: approximate kernel vs. two published methods (one decode step, 32 attention layers)'),
      T('同一輪量測：8 篇文章 × 32 層，KL 為 104 個位置的平均。FFD、S²ANTA 用作者公開的程式和論文的設定。B=1。',
        "One run: 8 articles × 32 layers; KL is the mean over 104 positions. FFD and S²ANTA use the authors' public code and the settings from their papers. B=1."))
fig.subplots_adjust(left=0.17, right=0.98, top=0.88, bottom=0.12, wspace=0.08, hspace=0.55)
save(fig, '5_approx_vs_papers.png')
md.append('')

# ---------- 圖 6：LongBench v2 ----------
R = [json.loads(l) for l in open(f'{AK}/longbench_v2/results/rows.jsonl', encoding='utf-8')]
n = len(R)
lb = [('exact', EXACT_FLASH, GRAY_DARK), ('ours', OURS_APPROX, APPROX), ('FFD delta=7', 'FFD δ=7', GRAY), ('FFD delta=5', 'FFD δ=5', GRAY),
      ('S2ANTA-flash S=2048', 'S²ANTA-flash S=2048', GRAY), ('S2ANTA-prop S=128', 'S²ANTA-prop S=128', GRAY)]
changed = [sum(r['methods'][m]['pred'] != r['methods']['exact']['pred'] for r in R) for m, _, _ in lb]
acc = [100 * sum(r['methods'][m]['pred'] == r['answer'] for r in R) / n for m, _, _ in lb]
labs, cols = [l for _, l, _ in lb], [c for _, _, c in lb]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
hbars(axes[0], labs, changed, cols, [T('(對照)', '(reference)') if i == 0 else T(f'{c} 題', f'{c}') for i, c in enumerate(changed)], xmax=40, room=True)
axes[0].set_title(T(f'跟精確版選不同答案的題數 (共 {n} 題，越少越好)', f'Answers that differ from exact (of {n}; fewer is better)'), loc='left', fontsize=11.5, color=INK)
axes[0].set_xlabel(T('題數', 'questions'))
hbars(axes[1], labs, acc, cols, [f'{a:.1f}%' for a in acc], xmax=40, room=True)
ref_line(axes[1], 25, T('亂猜 25%', 'random guess 25%'), MUTED)
axes[1].set_title(T('答對率', 'Accuracy'), loc='left', fontsize=11.5, color=INK)
axes[1].set_xlabel('%')
emphasize(axes[0], [OURS_APPROX])
title(fig, T(f'LongBench v2 ({n} 題，Llama-3.1-8B-Instruct)', f'LongBench v2 ({n} questions, Llama-3.1-8B-Instruct)'),
      T('整段 prompt 用精確 attention；選答案那一步，32 層 attention 換成各個方法。標準在回答第一題之前鎖定。',
        'The prompt is prefilled with exact attention; at the answer step, attention in all 32 layers is replaced by each method. Pass/fail criteria were fixed before the first question.'))
fig.subplots_adjust(left=0.17, right=0.98, top=0.80, bottom=0.18, wspace=0.08)
save(fig, '6_longbench_v2.png')
md += [T(f'## 6. LongBench v2（{n} 題，Llama-3.1-8B-Instruct）', f'## 6. LongBench v2 ({n} questions, Llama-3.1-8B-Instruct)'), '',
       T('| 方法 | 跟精確版選不同答案 | 答對率 |', '| Method | Answers different from exact | Accuracy |'), '|---|---:|---:|']
md += [f'| {l} | {"—" if i == 0 else T(f"{c} 題", f"{c}")} | {a:.1f}% |' for i, ((_, l, _), c, a) in enumerate(zip(lb, changed, acc))]
md += ['', T('鎖定判定的全文在 `experiments/approx_kernel/longbench_v2/results/verdict.txt`。',
             'The full locked verdict is in `experiments/approx_kernel/longbench_v2/results/verdict.txt`.'), '']

with open(os.path.join(A.out, 'summary.md'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(md))
print(T('寫出', 'wrote'), os.path.join(A.out, 'summary.md'))
