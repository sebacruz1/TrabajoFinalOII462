# Revisa la instancia elegida (semilla 136): latencia de varias rutas y los movimientos de la búsqueda local.
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # para importar base.py y main.py
from base import distance_matrix, latency, nearest_neighbor
from main import expert_complete
C=np.round(np.random.default_rng(136).random((6,2))*0.8+0.1,2); D=distance_matrix(C)
print(C.tolist()); print(D.round(2))
def br(t):
    N=len(t); return [(t[k-1],t[k],round(D[t[k-1],t[k]],2),N-k,round((N-k)*D[t[k-1],t[k]],2)) for k in range(1,N)]
for t in [[0,1,4,2,3,5],[0,1,5,3,2,4],[0,1,5,4,2,3],[0,1,4,2,5,3]]:
    print(t,round(latency(t,D),3),br(t), 'len',round(sum(D[t[k-1],t[k]] for k in range(1,6)),3))
# muestra cada movimiento que acepta la búsqueda local
best=[0,1,4,2,3,5]; value=latency(best,D); improved=True
while improved:
    improved=False
    for i in range(1,5):
        for j in range(i+1,6):
            cand=best[:i]+best[i:j+1][::-1]+best[j+1:]; v=latency(cand,D)
            if v<value-1e-9: print('2opt',i,j,best,'->',cand,round(v,3)); best,value,improved=cand,v,True
    for i in range(1,6):
        for j in range(1,6):
            if i==j: continue
            cand=best[:i]+best[i+1:]; cand.insert(j,best[i]); v=latency(cand,D)
            if v<value-1e-9: print('oropt',i,j,best,'->',cand,round(v,3)); best,value,improved=cand,v,True
for pre in [[0,1,4],[0,1,2]]: print(pre, expert_complete(C,pre))
