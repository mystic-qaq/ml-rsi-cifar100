import os, torch
from pathlib import Path
ws = Path('/workspace')
print('==== MODELS')
for p in sorted((ws/'runs').glob('r*/model.ts')):
    print(p, p.stat().st_size)
def walk(mod, depth=0, maxd=3):
    for name, ch in mod.named_children():
        print('  '*depth + '- %s :: %s :: %s' % (name, type(ch).__name__, getattr(ch, 'original_name', '')))
        if depth < maxd:
            walk(ch, depth+1, maxd)
for name in ['r4', 'r7', 'r8', 'r9']:
    p = ws/'runs'/name/'model.ts'
    if p.exists():
        try:
            m = torch.jit.load(str(p), map_location='cpu').eval()
            print('==== TREE', name)
            walk(m)
        except Exception as e:
            print('ERR', name, repr(e))
for mn in ['r7', 'r8']:
    f = ws/'runs'/mn/'metrics.json'
    if f.exists():
        print('==== METRICS', mn)
        print(f.read_text()[:2500])
print('==== FILES')
for root, dirs, files in os.walk(ws):
    dirs[:] = [d for d in dirs if d not in ('__pycache__', '.git')]
    for fn in files:
        fp = Path(root)/fn
        try:
            print(fp.relative_to(ws), fp.stat().st_size)
        except Exception:
            pass
