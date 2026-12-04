# EGAT + DAgger para el Minimum Latency Problem

Trabajo final de OII-462 (Aprendiendo a optimizar).

**Integrantes**:
Pedro Nordenflycht · Maximiliano Bustamante · Sebastián Cruz.

Entrenamos una política constructiva (encoder EGAT de 2 capas + decoder con glimpse) para el
MLP. Primero la entrenamos con aprendizaje supervisado (SL) sobre rutas de un experto
(vecino más cercano + 2-opt/or-opt) y después con DAgger. Comparamos los dos contra el vecino
más cercano y contra rutas aleatorias, en N = 10 (misma distribución que el entrenamiento) y en
N = 20 a 200 (generalización).

## Archivos

| Archivo | Qué hace |
|---|---|
| `base.py` | Código base: generación de datos, experto, modelo, entrenamiento SL y evaluación |
| `main.py` | El experimento: SL, DAgger, el SL de control y los Experimentos 1 y 2 |
| `graficos.py` | Genera los gráficos de convergencia y de los dos experimentos a partir de `resultados/` |
| `ejemplo/` | Scripts que usamos para elegir y revisar la instancia de ejemplo (N = 6) de la presentación. No son parte del experimento |
| `resultados/` | Datos, modelos entrenados y tablas de la corrida que se muestra en la presentación |
| `graficos/` | Los gráficos generados |

## Instalación

Python 3.10 o más nuevo (probado con Python 3.14 y PyTorch 2.15). Conviene usar un entorno
virtual:

```
python3 -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

No hace falta GPU. Para instalar PyTorch sólo para CPU (bastante más liviano), antes del último
paso:

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Uso

Desde esta carpeta:

```
python main.py                  # entrena todo y corre los dos experimentos
python main.py --solo-evaluar   # no entrena: usa los modelos guardados en resultados/
python graficos.py              # guarda los gráficos en graficos/
```

`--solo-evaluar` tarda menos de un minuto y reproduce las tablas de `resultados/`. La corrida
completa tarda unos 5 a 7 minutos en CPU y sobrescribe los modelos y tablas guardados. El experto se ejecuta en paralelo
(hasta 8 procesos) y funciona en Linux, macOS y Windows.

## Qué hace `main.py`

1. Genera (o carga, si ya existen) 2.000 instancias de entrenamiento y 300 de validación con
   N = 10, resueltas con el experto.
2. Entrena dos modelos SL: uno de 15 épocas fijas y otro que sigue hasta que el
   gap de validación deja de mejorar.
3. DAgger, partiendo del segundo SL. En cada iteración el modelo arma rutas para 2.000
   instancias nuevas, el experto etiqueta cada paso completando la ruta sin cambiar lo que el
   modelo ya eligió, esos estados se agregan al dataset y se entrena 3 épocas más.
4. SL de control: sigue entrenando el SL sólo con los datos originales, con el mismo máximo de
   pasos que usó DAgger, para ver si la mejora se debe sólo a entrenar más.
5. Evalúa los cuatro modelos con inferencia greedy en N = 10, 20, 30, 50, 100, 150 y 200.

## Gráficos (`graficos/`)

| Archivo | Contenido |
|---|---|
| `convergencia_sl.png` | Pérdida de entrenamiento y validación, y gap de validación del SL por época |
| `convergencia_dagger.png` | Gap y pérdida de validación de DAgger y del SL de control, por pasos de gradiente |
| `experimento1_n10.png` | Gap en test con N = 10, media ± desviación estándar |
| `experimento2_tamanos.png` | Gap medio en test para N = 20 a 200 |

## Resultados (`resultados/`)

| Archivo | Contenido |
|---|---|
| `tabla_final_completa.csv` | Gap medio y desviación estándar por método y tamaño |
| `por_instancia_final.csv` | Gap de cada instancia de test |
| `history_*.csv` | Curvas de entrenamiento de SL, DAgger y el control |
| `meta_final.json` | Hiperparámetros y resumen de la corrida |
| `*.pt` | Los cuatro modelos entrenados |
| `data_*.npz` | Instancias de entrenamiento, validación y test con la solución del experto |
| `dagger_iter*.npz` | Estados y etiquetas que generó cada iteración de DAgger |

El gap se calcula por instancia respecto al experto: `100 · (costo modelo − costo experto) / costo experto`.
Como el experto es una heurística, el gap puede ser negativo.
