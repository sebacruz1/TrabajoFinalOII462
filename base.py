import os, time, copy, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

# Parámetros de todos los experimentos. N cuenta también el depósito.
CFG = dict(n_train=10, train_instances=2000, val_instances=300,
           test_sizes=[10, 20, 30, 50], test_counts=[300, 100, 100, 50],
           epochs=15, batch_size=64, lr=1e-3, d=64, heads=4, ff=128,
           seed=42, train_seed=0, val_seed=1, test_seed=200,
           dropout=0.0)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUT = Path(__file__).resolve().parent / 'resultados'
OUT.mkdir(exist_ok=True)
torch.set_num_threads(min(4, os.cpu_count() or 1))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# Problema y experto
def distance_matrix(coords):
    return np.sqrt(((coords[:, None] - coords[None, :]) ** 2).sum(-1))


def latency(tour, D):
    # Suma el tiempo de llegada a cada cliente. La ruta no vuelve al depósito.
    return float(np.cumsum(D[np.array(tour[:-1]), np.array(tour[1:])]).sum())


def nearest_neighbor(D):
    route = [0]
    remaining = set(range(1, len(D)))
    while remaining:
        j = min(remaining, key=lambda j: (D[route[-1], j], j))
        route.append(j)
        remaining.remove(j)
    return route


def local_search(tour, D):
    # Experto: prueba movimientos 2-opt y or-opt, acepta el primero que mejora
    # y repite hasta que ningún movimiento mejora la ruta.
    best = list(tour)
    value = latency(best, D)
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                v = latency(cand, D)
                if v < value - 1e-9:
                    best, value, improved = cand, v, True
        for i in range(1, len(best)):
            for j in range(1, len(best)):
                if i == j:
                    continue
                cand = best[:i] + best[i + 1:]
                cand.insert(j, best[i])
                v = latency(cand, D)
                if v < value - 1e-9:
                    best, value, improved = cand, v, True
    return best, value


def dataset(n, count, seed, label):
    path = OUT / f'data_{label}_n{n}_m{count}_s{seed}.npz'
    if path.exists():
        z = np.load(path)
        return z['coords'], z['tours'], z['costs']
    coords = np.random.default_rng(seed).random((count, n, 2)).astype('float32')
    tours = []
    costs = []
    for k, x in enumerate(coords):
        D = distance_matrix(x)
        tour, cost = local_search(nearest_neighbor(D), D)
        tours.append(tour)
        costs.append(cost)
        if (k + 1) % max(1, count // 5) == 0:
            print(label, n, k + 1, '/', count, flush=True)
    tours = np.array(tours, dtype='int64')
    costs = np.array(costs)
    np.savez_compressed(path, coords=coords, tours=tours, costs=costs)
    return coords, tours, costs


# Modelo

def static_features(coords):
    depot = torch.zeros_like(coords[..., :1])
    depot[:, 0] = 1
    return torch.cat([coords, depot], -1)


# Encoder Transformer alternativo. No se usa en este experimento (usamos EGATEncoder).
class TransformerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        d = CFG['d']
        self.embed = nn.Linear(3, d)
        self.layer = nn.TransformerEncoderLayer(d, CFG['heads'], CFG['ff'],
                                                dropout=CFG['dropout'], batch_first=True, norm_first=False)

    def forward(self, coords):
        return self.layer(self.embed(static_features(coords)))


class EGATLayer(nn.Module):
    """Capa GAT que usa también las aristas (distancias) y las actualiza junto con los nodos."""

    def __init__(self):
        super().__init__()
        d = CFG['d']
        self.h = CFG['heads']
        self.dh = d // self.h
        self.W = nn.Linear(d, d, bias=False)
        self.E = nn.Linear(d, d, bias=False)
        self.aL = nn.Parameter(torch.randn(self.h, self.dh) * 0.1)
        self.aR = nn.Parameter(torch.randn(self.h, self.dh) * 0.1)
        self.aE = nn.Parameter(torch.randn(self.h, self.dh) * 0.1)
        self.out = nn.Linear(d, d)
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, CFG['ff']), nn.ReLU(), nn.Linear(CFG['ff'], d))
        self.eL = nn.Linear(d, d, bias=False)
        self.eR = nn.Linear(d, d, bias=False)
        self.eU = nn.Linear(d, d)
        self.en = nn.LayerNorm(d)

    def forward(self, h, e):
        B, N, D = h.shape
        z = self.W(h).view(B, N, self.h, self.dh)
        ze = self.E(e).view(B, N, N, self.h, self.dh)
        scores = ((z * self.aL).sum(-1)[:, :, None, :] + (z * self.aR).sum(-1)[:, None, :, :]
                  + (ze * self.aE).sum(-1))
        a = torch.softmax(torch.nn.functional.leaky_relu(scores, 0.2), dim=2)
        msg = z[:, None, :, :, :] + ze
        agg = (a[..., None] * msg).sum(2).reshape(B, N, D)
        hn = self.n1(h + self.out(agg))
        hn = self.n2(hn + self.ff(hn))
        en = self.en(e + torch.relu(self.eU(e) + self.eL(h)[:, :, None, :] + self.eR(h)[:, None, :, :]))
        return hn, en


class EGATEncoder(nn.Module):
    def __init__(self, depth):
        super().__init__()
        d = CFG['d']
        self.embed = nn.Linear(3, d)
        self.edge = nn.Linear(2, d)
        self.layers = nn.ModuleList([EGATLayer() for _ in range(depth)])

    def forward(self, coords):
        B, N, _ = coords.shape
        D = torch.cdist(coords, coords)
        loops = torch.eye(N, device=coords.device).expand(B, N, N)
        e = self.edge(torch.stack([D, loops], -1))
        h = self.embed(static_features(coords))
        for layer in self.layers:
            h, e = layer(h, e)
        return h


# variant: 'glimpse' es el que usamos. 'base' (sin glimpse) y 'sesgo' (glimpse + sesgo de latencia)
# son variantes alternativas que no se usan en este experimento.
class Decoder(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        d = CFG['d']
        self.d = d
        self.q = nn.Linear(3 * d + 2, d)
        self.key = nn.Linear(d, d)
        # Lo que cambia en cada paso (distancia al nodo actual, tiempo recorrido y clientes
        # que faltan) entra sólo al decoder.
        self.dynamic = nn.Sequential(nn.Linear(1, d), nn.Tanh(), nn.Linear(d, 1))
        if variant != 'base':
            self.glimpse = nn.MultiheadAttention(d, CFG['heads'], dropout=0, batch_first=True)
            self.norm = nn.LayerNorm(d)
        if variant == 'sesgo':
            self.raw_beta = nn.Parameter(torch.tensor(0.54132485))

    def cache(self, H):
        return H, self.key(H), H.mean(1)

    def forward(self, cache, coords, visited, current, elapsed):
        H, K, mean = cache
        B, N, _ = H.shape
        idx = torch.arange(B, device=H.device)
        remaining = (~visited).sum(1).float()
        state = torch.stack([elapsed / max(1, N - 1), remaining / max(1, N - 1)], -1)
        q = self.q(torch.cat([H[idx, current], H[:, 0], mean, state], -1))
        if self.variant != 'base':
            glimpse, _ = self.glimpse(q[:, None], H, H, key_padding_mask=visited, need_weights=False)
            q = self.norm(q + glimpse[:, 0])
        distance = torch.linalg.vector_norm(coords - coords[idx, current][:, None], dim=-1)
        logits = (K * q[:, None]).sum(-1) / self.d ** 0.5 + self.dynamic(distance[..., None]).squeeze(-1)
        if self.variant == 'sesgo':
            # Ir a j suma r*d(actual, j) a la latencia, con r = clientes que faltan.
            # Se divide por N-1 para que funcione con otros tamaños de instancia.
            beta = torch.nn.functional.softplus(self.raw_beta)
            logits = logits - beta * (remaining / max(1, N - 1))[:, None] * distance
        return logits.masked_fill(visited, float('-inf'))


class Policy(nn.Module):
    def __init__(self, variant='base', depth=None):
        super().__init__()
        self.encoder = TransformerEncoder() if depth is None else EGATEncoder(depth)
        self.decoder = Decoder(variant)

    def encode(self, coords):
        return self.decoder.cache(self.encoder(coords))


# Entrenamiento y evaluación

def trajectory_loss(model, x, tours):
    # El encoder se ejecuta una sola vez por lote; en cada paso sólo se llama al decoder.
    B, N, _ = x.shape
    cache = model.encode(x)
    visited = torch.zeros(B, N, dtype=torch.bool, device=x.device)
    visited[:, 0] = True
    cur = torch.zeros(B, dtype=torch.long, device=x.device)
    elapsed = x.new_zeros(B)
    loss = x.new_zeros(())
    correct = 0
    count = 0
    idx = torch.arange(B, device=x.device)
    for t in range(1, N - 1):  # el último paso se omite: sólo queda un cliente
        logits = model.decoder(cache, x, visited, cur, elapsed)
        target = tours[:, t]
        loss = loss + nn.functional.cross_entropy(logits, target)
        correct += (logits.argmax(-1) == target).sum().item()
        count += B
        elapsed = elapsed + torch.linalg.vector_norm(x[idx, cur] - x[idx, target], dim=-1)
        visited = visited.clone()
        visited[idx, target] = True
        cur = target
    return loss / (N - 2), correct, count


@torch.no_grad()
def rollout(model, coords):
    model.eval()
    x = torch.as_tensor(coords, dtype=torch.float32, device=DEVICE)
    B, N, _ = x.shape
    cache = model.encode(x)
    idx = torch.arange(B, device=DEVICE)
    visited = torch.zeros(B, N, dtype=torch.bool, device=DEVICE)
    visited[:, 0] = True
    cur = torch.zeros(B, dtype=torch.long, device=DEVICE)
    elapsed = x.new_zeros(B)
    cost = x.new_zeros(B)
    route = [cur]
    for _ in range(1, N):
        action = model.decoder(cache, x, visited, cur, elapsed).argmax(-1)
        elapsed += torch.linalg.vector_norm(x[idx, cur] - x[idx, action], dim=-1)
        cost += elapsed
        visited[idx, action] = True
        cur = action
        route.append(action)
    routes = torch.stack(route, 1).cpu().numpy()
    assert np.all(np.sort(routes, axis=1) == np.arange(N)) and np.all(routes[:, 0] == 0)
    return cost.cpu().numpy(), routes


def evaluate_costs(model, coords):
    return np.concatenate([rollout(model, coords[k:k + CFG['batch_size']])[0]
                           for k in range(0, len(coords), CFG['batch_size'])])


def train_model(name, variant, train, val, depth=None):
    seed_all(CFG['seed'])
    model = Policy(variant, depth).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=CFG['lr'])
    gen = torch.Generator().manual_seed(CFG['seed'])
    dl = DataLoader(TensorDataset(torch.from_numpy(train[0]), torch.from_numpy(train[1])),
                    batch_size=CFG['batch_size'], shuffle=True, generator=gen)
    vl = DataLoader(TensorDataset(torch.from_numpy(val[0]), torch.from_numpy(val[1])), batch_size=CFG['batch_size'])
    best = float('inf')
    history = []
    start = time.perf_counter()
    for epoch in range(1, CFG['epochs'] + 1):
        model.train()
        tr = 0
        for x, y in dl:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            opt.zero_grad()
            loss, _, _ = trajectory_loss(model, x, y)
            loss.backward()
            opt.step()
            tr += loss.item() * len(x)
        model.eval()
        v = 0
        correct = 0
        count = 0
        with torch.no_grad():
            for x, y in vl:
                loss, c, k = trajectory_loss(model, x.to(DEVICE), y.to(DEVICE))
                v += loss.item() * len(x)
                correct += c
                count += k
        costs = evaluate_costs(model, val[0])
        gap = float(np.mean(100 * (costs - val[2]) / val[2]))
        row = dict(model=name, epoch=epoch, train_loss=tr / len(train[0]), val_loss=v / len(val[0]),
                   val_acc=correct / count, val_gap=gap, seconds=time.perf_counter() - start)
        history.append(row)
        print(row, flush=True)
        if gap < best:
            best = gap
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        pd.DataFrame(history).to_csv(OUT / f'history_{name}.csv', index=False)
    model.load_state_dict(best_state)
    torch.save(dict(state=best_state, variant=variant, depth=depth, cfg=CFG, best_epoch=best_epoch,
                    val_gap=best), OUT / f'{name}.pt')
    return model, pd.DataFrame(history), dict(model=name, variant=variant, depth=depth,
                                              best_epoch=best_epoch, val_gap=best,
                                              parameters=sum(p.numel() for p in model.parameters()))


def evaluate_all(models, tests, task):
    rows = []
    detail = []
    for n, data in tests.items():
        for name, model in models.items():
            costs = evaluate_costs(model, data[0])
            gaps = 100 * (costs - data[2]) / data[2]
            rows.append(dict(model=name, n=n, instances=len(costs), reference_mean=data[2].mean(),
                             model_mean=costs.mean(), gap_mean=gaps.mean(), gap_std=gaps.std(ddof=1)))
            detail.extend(dict(model=name, n=n, instance=i, reference=float(e), cost=float(c), gap=float(g))
                          for i, (e, c, g) in enumerate(zip(data[2], costs, gaps)))
    table = pd.DataFrame(rows)
    pd.DataFrame(detail).to_csv(OUT / f'por_instancia_{task}.csv', index=False)
    print(table.to_string(index=False))
    return table

