# Busca una instancia chica (N = 6) para el ejemplo de la presentación: el experto tiene que
# llegar al óptimo y ser bastante mejor que el vecino cercano.
import sys, itertools, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # para importar base.py y main.py
from base import distance_matrix, latency, nearest_neighbor, local_search
for s in range(400):
    C=np.round(np.random.default_rng(s).random((6,2))*0.8+0.1,2); D=distance_matrix(C)
    nn=nearest_neighbor(D); ex,v=local_search(nn,D)
    best=min(([0]+list(p) for p in itertools.permutations(range(1,6))),key=lambda t:latency(t,D))
    gap=(latency(nn,D)-v)/v
    # distancia mínima entre puntos, para que el dibujo se entienda
    md=min(D[i,j] for i in range(6) for j in range(i+1,6))
    if nn!=ex and abs(latency(best,D)-v)<1e-9 and gap>0.06 and md>0.17:
        print(s,C.tolist(),'nn',nn,round(latency(nn,D),3),'ex',ex,round(v,3),round(gap*100,1))
