import sys; sys.path[:0]=["."]
from pathlib import Path
import numpy as np, time
from arena.engine import Engine, HOG_BARREL, HOG, HOG_EVO, HOG_HERO, kata
a=Engine(); kata.BUILD=Path("tmp/engine_build/build"); b=Engine(); import json
decks=[(HOG_BARREL,(),()),(HOG,HOG_EVO,HOG_HERO)]+[(d["cards"],(),()) for d in json.load(open("data/top_decks.json"))["decks"][:6]]
bad=0; n=0; ta=tb=0
for g in range(8):
    rng=np.random.default_rng(g); X=[]
    for e in (a,b):
        m=kata.CrSimV4Battle(e.raw); m.init_paired_deck(g,e.deck(*decks[g]),e.deck(*decks[(g+3)%8])); X.append(m)
    for t in range(900):
        if X[0].is_over(): break
        for s in (0,1):
            t0=time.perf_counter(); w=X[0].extract_obs_v4_public(s); t1=time.perf_counter(); v=X[1].extract_obs_v4_public(s); ta+=t1-t0; tb+=time.perf_counter()-t1; n+=1
            bad+=not((w[0]==v[0]).all() and (w[1]==v[1]).all())
            ready=[k for k in range(6) if w[0][176]>>k&1]
            if ready and rng.random()<.12:
                k=int(rng.choice(ready)); bits=np.unpackbits(w[0][104:176].view(np.uint8),bitorder="little").reshape(4,576) if k<4 else None
                tile=int(rng.choice(np.flatnonzero(bits[k]))) if k<4 else 0
                assert X[0].submit_action(s,k+1,tile)==X[1].submit_action(s,k+1,tile)
        for m in X: m.step(5)
        if X[0].state_hash()!=X[1].state_hash(): print("ecart partie",g,"tick",t*5); bad+=1; break
    [m.close() for m in X]
print(n,"paquets compares, differents:",bad,"| ms/paquet original %.2f recompile %.2f"%(1000*ta/n,1000*tb/n))
