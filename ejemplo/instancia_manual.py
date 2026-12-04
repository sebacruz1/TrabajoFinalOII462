# Prueba con una instancia armada a mano para el ejemplo de la presentación.
import sys, itertools, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # para importar base.py y main.py
from base import distance_matrix, latency, nearest_neighbor, local_search
from main import expert_complete
C=np.array([[0.15,0.20],[0.30,0.55],[0.55,0.80],[0.85,0.70],[0.70,0.30],[0.45,0.15]])
D=distance_matrix(C)
nn=nearest_neighbor(D); ex,v=local_search(nn,D)
best=min(([0]+list(p) for p in itertools.permutations(range(1,6))),key=lambda t:latency(t,D))
def br(t): 
    N=len(t); return [dict(a=t[k-1],b=t[k],d=round(D[t[k-1],t[k]],3),r=N-k,contrib=round((N-k)*D[t[k-1],t[k]],3)) for k in range(1,N)]
print('NN',nn,latency(nn,D),br(nn)); print('expert',ex,v,br(ex)); print('opt',best,latency(best,D))
# otras rutas para comparar
for t in [[0,1,2,3,4,5],[0,5,4,3,2,1],[0,3,1,5,2,4]]: print(t,round(latency(t,D),3))
print('D from 0', D[0].round(2)); print('D', D.round(2))
for pre in [[0,1],[0,5],[0,1,3],[0,5,2]]: print(pre, expert_complete(C,pre))
