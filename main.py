import argparse, json, os, time, copy
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from base import *

DAG = dict(iterations=15, patience=4, instances_per_iter=2000, epochs_per_iter=3, lr=5e-4,
           beta=0.0, seed_base=1000)
SL_LONG = dict(max_epochs=150, patience=20, patience_extra=40)
EXTRA_TEST = dict(n=100, count=50)
WORKERS = min(8, os.cpu_count() or 1)  # procesos para correr el experto en paralelo


# Experto con prefijo fijo
def local_search_suffix(tour, D, p):
    """Igual que local_search, pero sin mover los nodos que están antes de la posición p."""
    best = list(tour); value = latency(best, D); improved = True
    while improved:
        improved = False
        for i in range(max(1, p), len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                v = latency(cand, D)
                if v < value - 1e-9: best, value, improved = cand, v, True
        for i in range(max(1, p), len(best)):
            for j in range(max(1, p), len(best)):
                if i == j: continue
                cand = best[:i] + best[i + 1:]; cand.insert(j, best[i]); v = latency(cand, D)
                if v < value - 1e-9: best, value, improved = cand, v, True
    return best, value


def expert_complete(coords, prefix):
    D = distance_matrix(coords); route = list(prefix); remaining = set(range(len(D))) - set(route)
    while remaining:
        j = min(remaining, key=lambda j: (D[route[-1], j], j)); route.append(j); remaining.remove(j)
    return local_search_suffix(route, D, len(prefix))


def label_instance(args):
    coords, route = args
    N = len(route)
    return [expert_complete(coords, route[:t])[0][t] for t in range(1, N - 1)]


# Pérdida sobre las rutas del modelo
def state_loss(model, x, routes, labels):
    """El estado avanza según lo que hizo el modelo (routes) y cada paso se compara con la
    etiqueta del experto (labels)."""
    B, N, _ = x.shape; cache = model.encode(x); idx = torch.arange(B, device=x.device)
    visited = torch.zeros(B, N, dtype=torch.bool, device=x.device); visited[:, 0] = True
    cur = torch.zeros(B, dtype=torch.long, device=x.device); elapsed = x.new_zeros(B)
    loss = x.new_zeros(()); correct = 0; count = 0
    for t in range(1, N - 1):
        logits = model.decoder(cache, x, visited, cur, elapsed); target = labels[:, t - 1]
        loss = loss + nn.functional.cross_entropy(logits, target)
        correct += (logits.argmax(-1) == target).sum().item(); count += B
        step = routes[:, t]
        elapsed = elapsed + torch.linalg.vector_norm(x[idx, cur] - x[idx, step], dim=-1)
        visited = visited.clone(); visited[idx, step] = True; cur = step
    return loss / (N - 2), correct, count


def validate(model, val):
    model.eval(); v = 0; correct = 0; count = 0
    vl = DataLoader(TensorDataset(torch.from_numpy(val[0]), torch.from_numpy(val[1])), batch_size=CFG['batch_size'])
    with torch.no_grad():
        for x, y in vl:
            l, c, k = trajectory_loss(model, x.to(DEVICE), y.to(DEVICE)); v += l.item() * len(x); correct += c; count += k
    costs = evaluate_costs(model, val[0]); gaps = 100 * (costs - val[2]) / val[2]
    return v / len(val[0]), correct / count, float(gaps.mean())


def fit(model, opt, coords, routes, labels, epochs, gen):
    dl = DataLoader(TensorDataset(torch.from_numpy(coords), torch.from_numpy(routes), torch.from_numpy(labels)),
                    batch_size=CFG['batch_size'], shuffle=True, generator=gen)
    tot = 0; n = 0; steps = 0
    for _ in range(epochs):
        model.train()
        for x, r, y in dl:
            opt.zero_grad(); l, _, _ = state_loss(model, x.to(DEVICE), r.to(DEVICE), y.to(DEVICE))
            l.backward(); opt.step(); tot += l.item() * len(x); n += len(x); steps += 1
    return tot / n, steps


def d0_arrays(train):
    coords, tours = train[0], train[1]
    return coords, tours, tours[:, 1:-1].copy()


def run_dagger(sl_model, train, val, pool):
    model = copy.deepcopy(sl_model); opt = torch.optim.Adam(model.parameters(), lr=DAG['lr'])
    gen = torch.Generator().manual_seed(CFG['seed'])
    C, R, Y = d0_arrays(train)
    vloss, vacc, vgap = validate(model, val)
    hist = [dict(iteration=0, states_total=len(C) * (C.shape[1] - 2), new_states=0, disagreement=None,
                 train_loss=None, val_loss=vloss, val_acc=vacc, val_gap=vgap, steps=0, seconds=0.0)]
    print(hist[-1], flush=True)
    best = vgap; best_state = copy.deepcopy(model.state_dict()); best_it = 0; start = time.perf_counter(); total_steps = 0
    for k in range(1, DAG['iterations'] + 1):
        newc = np.random.default_rng(DAG['seed_base'] + k).random((DAG['instances_per_iter'], CFG['n_train'], 2)).astype('float32')
        routes = np.concatenate([rollout(model, newc[i:i + 256])[1] for i in range(0, len(newc), 256)]).astype('int64')
        labels = np.array(pool.map(label_instance, list(zip(newc, routes.tolist())), chunksize=50), dtype='int64')
        disagree = float((routes[:, 1:-1] != labels).mean())
        C = np.concatenate([C, newc]); R = np.concatenate([R, routes]); Y = np.concatenate([Y, labels])
        np.savez_compressed(OUT / f'dagger_iter{k}.npz', coords=newc, routes=routes, labels=labels)
        tl, st = fit(model, opt, C, R, Y, DAG['epochs_per_iter'], gen); total_steps += st
        vloss, vacc, vgap = validate(model, val)
        hist.append(dict(iteration=k, states_total=len(C) * (C.shape[1] - 2), new_states=labels.size,
                         disagreement=disagree, train_loss=tl, val_loss=vloss, val_acc=vacc, val_gap=vgap,
                         steps=total_steps, seconds=time.perf_counter() - start))
        print(hist[-1], flush=True)
        if vgap < best: best = vgap; best_state = copy.deepcopy(model.state_dict()); best_it = k
        elif k - best_it >= DAG['patience']: print('DAgger early stop', flush=True); break
    model.load_state_dict(best_state)
    torch.save(dict(state=best_state, best_iteration=best_it, val_gap=best, dag=DAG, cfg=CFG), OUT / 'dagger_egat2.pt')
    pd.DataFrame(hist).to_csv(OUT / 'history_dagger.csv', index=False)
    return model, pd.DataFrame(hist), best_it, total_steps


def run_sl_extra(sl_model, train, val, target_steps):
    """Control: sigue entrenando el SL sólo con D0, con el mismo máximo de pasos que usó DAgger."""
    model = copy.deepcopy(sl_model); opt = torch.optim.Adam(model.parameters(), lr=DAG['lr'])
    gen = torch.Generator().manual_seed(CFG['seed']); C, R, Y = d0_arrays(train)
    steps_per_epoch = int(np.ceil(len(C) / CFG['batch_size'])); epochs = int(np.ceil(target_steps / steps_per_epoch))
    vloss, vacc, vgap = validate(model, val)
    hist = [dict(epoch=0, val_loss=vloss, val_acc=vacc, val_gap=vgap)]
    best = vgap; best_state = copy.deepcopy(model.state_dict()); best_ep = 0
    for e in range(1, epochs + 1):
        tl, _ = fit(model, opt, C, R, Y, 1, gen); vloss, vacc, vgap = validate(model, val)
        hist.append(dict(epoch=e, train_loss=tl, val_loss=vloss, val_acc=vacc, val_gap=vgap))
        if e % 5 == 0: print('sl_extra', hist[-1], flush=True)
        if vgap < best: best = vgap; best_state = copy.deepcopy(model.state_dict()); best_ep = e
        elif e - best_ep >= SL_LONG['patience_extra']: print('sl_extra early stop', e, flush=True); break
    model.load_state_dict(best_state)
    pd.DataFrame(hist).to_csv(OUT / 'history_sl_extra.csv', index=False)
    return model, pd.DataFrame(hist), best_ep, len(hist) - 1  # épocas que corrió de verdad


def train_sl_long(train, val):
    """SL entrenado hasta que el gap de validación deja de mejorar."""
    seed_all(CFG['seed']); model = Policy('glimpse', 2).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=CFG['lr']); gen = torch.Generator().manual_seed(CFG['seed'])
    C, R, Y = d0_arrays(train); hist = []; best = float('inf'); best_ep = 0; start = time.perf_counter()
    for e in range(1, SL_LONG['max_epochs'] + 1):
        tl, _ = fit(model, opt, C, R, Y, 1, gen); vloss, vacc, vgap = validate(model, val)
        hist.append(dict(epoch=e, train_loss=tl, val_loss=vloss, val_acc=vacc, val_gap=vgap, seconds=time.perf_counter() - start))
        if e % 5 == 0: print('sl_long', hist[-1], flush=True)
        if vgap < best: best = vgap; best_state = copy.deepcopy(model.state_dict()); best_ep = e
        elif e - best_ep >= SL_LONG['patience']: print('sl_long early stop', e, flush=True); break
    model.load_state_dict(best_state); pd.DataFrame(hist).to_csv(OUT / 'history_sl_long.csv', index=False)
    torch.save(dict(state=best_state, best_epoch=best_ep, val_gap=best), OUT / 'sl_long_egat2.pt')
    return model, pd.DataFrame(hist), dict(best_epoch=best_ep, val_gap=best, epochs_run=len(hist),
        parameters=sum(p.numel() for p in model.parameters()))


def baselines(tests):
    rows = []
    for n, (x, _, expert) in tests.items():
        rng = np.random.default_rng(900 + n); nn_c = []; rnd = []
        for c in x:
            D = distance_matrix(c); nn_c.append(latency(nearest_neighbor(D), D))
            rnd.append(np.mean([latency([0] + rng.permutation(np.arange(1, n)).tolist(), D) for _ in range(20)]))
        for name, costs in [('Vecino cercano', nn_c), ('Aleatorio', rnd)]:
            g = 100 * (np.array(costs) - expert) / expert
            rows.append(dict(model=name, n=n, instances=len(g), gap_mean=g.mean(), gap_std=g.std(ddof=1)))
    return pd.DataFrame(rows)


def sanity(model):
    x = torch.rand(3, 9, 2, device=DEVICE); calls = []
    h = model.encoder.register_forward_hook(lambda *a: calls.append(1))
    _, routes = rollout(model, x.cpu().numpy()); h.remove(); assert len(calls) == 1
    assert np.all(np.sort(routes, 1) == np.arange(9))
    # partiendo sólo del depósito, el experto con prefijo debe dar lo mismo que el experto normal
    c = np.random.default_rng(5).random((10, 2)); D = distance_matrix(c)
    assert expert_complete(c, [0])[1] == local_search(nearest_neighbor(D), D)[1]
    print('OK sanity: encoder único, rutas válidas, experto consistente', flush=True)


CHECKPOINTS = {'SL 15 épocas': 'sl_egat2.pt', 'SL (EGAT 2)': 'sl_long_egat2.pt',
               'SL + pasos extra': 'sl_extra_egat2.pt', 'DAgger (EGAT 2)': 'dagger_egat2.pt'}


def load_models():
    """Carga los cuatro modelos guardados en resultados/."""
    models = {}
    for name, file in CHECKPOINTS.items():
        m = Policy('glimpse', 2).to(DEVICE)
        m.load_state_dict(torch.load(OUT / file, map_location=DEVICE, weights_only=False)['state']); m.eval()
        models[name] = m
    return models


def evaluate_sizes(models):
    """Experimentos 1 y 2 para N = 10 a 100. Guarda la tabla en tabla_final_completa.csv."""
    sizes = CFG['test_sizes'] + [EXTRA_TEST['n']]; counts = CFG['test_counts'] + [EXTRA_TEST['count']]
    tests = {n: dataset(n, c, CFG['test_seed'] + n, 'test') for n, c in zip(sizes, counts)}
    table = evaluate_all(models, tests, 'final')
    full = pd.concat([table[['model', 'n', 'instances', 'gap_mean', 'gap_std']], baselines(tests)], ignore_index=True)
    full.to_csv(OUT / 'tabla_final_completa.csv', index=False); print(full.to_string(index=False))
    return full


def main():
    t0 = time.perf_counter()
    train = dataset(CFG['n_train'], CFG['train_instances'], CFG['train_seed'], 'train')
    val = dataset(CFG['n_train'], CFG['val_instances'], CFG['val_seed'], 'val')
    sl15, _, sl15_meta = train_model('sl_egat2', 'glimpse', train, val, depth=2)
    sl, sl_hist, sl_meta = train_sl_long(train, val)
    print('SL meta', sl15_meta, sl_meta, flush=True); sanity(sl)
    with Pool(WORKERS) as pool:
        dag, dag_hist, best_it, steps = run_dagger(sl, train, val, pool)
    sanity(dag)
    extra, extra_hist, best_ep, extra_epochs = run_sl_extra(sl, train, val, steps)
    torch.save(dict(state=extra.state_dict(), best_epoch=best_ep), OUT / 'sl_extra_egat2.pt')
    models = {'SL 15 épocas': sl15, 'SL (EGAT 2)': sl, 'SL + pasos extra': extra, 'DAgger (EGAT 2)': dag}
    evaluate_sizes(models)
    meta = dict(cfg=CFG, dag=DAG, sl_long=SL_LONG, sl15=sl15_meta, sl=sl_meta, dagger_best_iteration=best_it, dagger_steps=steps,
                sl_extra_best_epoch=best_ep, sl_extra_epochs=extra_epochs, total_seconds=time.perf_counter() - t0)
    (OUT / 'meta_final.json').write_text(json.dumps(meta, indent=2, default=str)); print(meta)
    return models


# Experimento 2 con instancias más grandes: N = 150 y 200
BIG_TEST = [(150, 50), (200, 50)]


def solve_expert(c):
    D = distance_matrix(c); return local_search(nearest_neighbor(D), D)


def big_dataset(n, count, pool):
    seed = CFG['test_seed'] + n; path = OUT / f'data_test_n{n}_m{count}_s{seed}.npz'
    if path.exists():
        z = np.load(path); return z['coords'], z['tours'], z['costs']
    coords = np.random.default_rng(seed).random((count, n, 2)).astype('float32')
    res = pool.map(solve_expert, list(coords), chunksize=1)  # en paralelo porque el experto tarda (~1 min en N = 200)
    tours = np.array([r[0] for r in res], dtype='int64'); costs = np.array([r[1] for r in res])
    np.savez_compressed(path, coords=coords, tours=tours, costs=costs)
    return coords, tours, costs


def eval_big_sizes(models, batch=8):
    """Evalúa en N = 150 y 200. Usa lotes de 8 porque el EGAT guarda una matriz N×N×d por instancia."""
    with Pool(WORKERS) as pool:
        tests = {n: big_dataset(n, c, pool) for n, c in BIG_TEST}
    rows = []; detail = []
    for n, (x, _, ref) in tests.items():
        for k, m in models.items():
            c = np.concatenate([rollout(m, x[i:i + batch])[0] for i in range(0, len(x), batch)]); g = 100 * (c - ref) / ref
            rows.append(dict(model=k, n=n, instances=len(g), gap_mean=g.mean(), gap_std=g.std(ddof=1)))
            detail += [dict(model=k, n=n, instance=i, reference=float(r), cost=float(cc), gap=float(gg))
                       for i, (r, cc, gg) in enumerate(zip(ref, c, g))]
    rows = pd.concat([pd.DataFrame(rows), baselines(tests)], ignore_index=True)
    big = [n for n, _ in BIG_TEST]
    full = pd.read_csv(OUT / 'tabla_final_completa.csv'); full = full[~full.n.isin(big)]
    pd.concat([full, rows], ignore_index=True).to_csv(OUT / 'tabla_final_completa.csv', index=False)
    old = pd.read_csv(OUT / 'por_instancia_final.csv'); old = old[~old.n.isin(big)]
    pd.concat([old, pd.DataFrame(detail)], ignore_index=True).to_csv(OUT / 'por_instancia_final.csv', index=False)
    print(rows.to_string(index=False))
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='SL vs DAgger con EGAT 2 capas + Glimpse (MLP).')
    ap.add_argument('--solo-evaluar', action='store_true',
                    help='no entrena: usa los modelos guardados en resultados/')
    args = ap.parse_args()
    if args.solo_evaluar:
        models = load_models(); evaluate_sizes(models)
    else:
        models = main()
    eval_big_sizes(models)
