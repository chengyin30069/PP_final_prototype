"""Print the N that auto_n.py chooses on this GPU: model, B, S, N for main, N for the shared-read kernel. usage: python pick_n.py 128,1024,8192"""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..')); sys.path.insert(0, H)
import torch
from flashdecoding.backends import make_method
from shared_read import SharedRead
from auto_n import AutoN, Timer
timer = Timer(); make = {'main': lambda q, k, v, n: make_method('custom_split', q, k, v, n)[0], 'shared': lambda q, k, v, n: SharedRead(q, k, v, n).run}
for m, Hq, Hkv, Dm in (('llama32', 32, 8, 64), ('qwen25', 12, 2, 128)):
    for B in (1, 4):
        a = AutoN(make['main'], B, Hq, Hkv, Dm, blocks=B * Hq, timer=timer); s = AutoN(make['shared'], B, Hq, Hkv, Dm, blocks=B * Hkv, timer=timer)
        for S in (int(x) for x in sys.argv[1].split(',')): print('PICK', m, B, S, min(a.pick(S), S // 2), min(s.pick(S), S // 2), flush=True)
