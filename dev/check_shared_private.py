#!/usr/bin/env python3
"""Shared functions that reach a private variable: python3 dev/check_shared_private.py cf-af3.*.o

An inline function in a header is emitted by every file that uses it and the linker keeps one copy. If its code reads a
variable each file has for itself (an anonymous namespace, static), the other files then use the wrong one: the denoiser's
two Hopper units launched on each other's stream that way, and folds of 423 to 432 tokens stopped repeating.
Run it on one program's objects after splitting a unit: build.sh <port> --incremental keeps them as cf-<port>.<unit>.o.
Exit code 1 if there is one. The remedy is static, or the variable passed as an argument.
"""
import collections
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
def scan(o):
    sy=subprocess.run(['readelf','-sSW',o],capture_output=True,text=True).stdout.split('\n')
    sec={};loc={};weak={}
    for l in sy:
        m=re.match(r'\s*\[\s*(\d+)\]\s+(\S+)\s+(\S+)\s+\S+\s+\S+\s+(\S+)',l)
        if m: sec[m[1]]=(m[2],m[3]); continue
        f=l.split()
        if len(f)>=7 and f[0][:-1].isdigit() and f[0][-1]==':':
            name=f[7] if len(f)>7 else (sec.get(f[6],('',''))[0])
            if f[6] in sec and (f[4]=='LOCAL' or '_GLOBAL__N_' in name or '_INTERNAL_' in name): loc[name]=(sec[f[6]][0],f[3])
            if f[4]=='WEAK' and f[3]=='FUNC' and f[6] in sec: weak[sec[f[6]][0]]=(name,int(f[2],0))
    R=collections.defaultdict(set); cur=None
    p=subprocess.run(['readelf','-rW',o],capture_output=True,text=True).stdout
    for l in p.split('\n'):
        if l.startswith('Relocation section'):
            cur=re.search(r"'\.rela(\S+)'",l)[1]; continue
        if cur not in weak: continue
        f=l.split()
        if len(f)>=5 and f[2].startswith('R_X86_64'):
            s=f[4]
            if s in loc:
                se=loc[s][0]
                if re.match(r'\.(tbss|tdata|bss|data)(\.|$)',se) and not se.startswith('.data.rel.ro'): R[weak[cur][0]].add((s if not s.startswith('.') else s+' '+' '.join(f[5:7]))+' ['+se.split('.')[1]+']')
    return o,weak,R
O=sorted(sys.argv[1:])
if len(O)<2: sys.exit(__doc__)
with ThreadPoolExecutor(16) as ex: A=list(ex.map(scan,O))
have=collections.defaultdict(list)
for o,w,R in A:
    for s,(n,z) in w.items(): have[n].append((o,z,R.get(n,set())))
# (_ZTH: the compiler's own start of a file's thread_local variables, each behind its own guard)
bad={n:v for n,v in have.items() if len(v)>1 and not n.startswith('_ZTH') and any(r for _,_,r in v)}
print('objects',len(O),'weak functions in several',sum(len(v)>1 for v in have.values()),'of them with private variables',len(bad))
dem=dict(zip(bad,subprocess.run(['c++filt','-p'],input='\n'.join(bad),capture_output=True,text=True).stdout.split('\n')))
for n,v in sorted(bad.items(),key=lambda x:dem[x[0]]):
    print('-',dem[n][:150]); 
    for o,z,r in v[:6]: print('     ',os.path.basename(o).split('.')[-2],z,sorted(subprocess.run(['c++filt'],input=x,capture_output=True,text=True).stdout.strip()[:60] for x in r)[:5])
sys.exit(1 if bad else 0)
