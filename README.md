# Modelo sustituto asistido por la física para el diseño paramétrico de PMSM de rotor externo

## Descripción general

Este repositorio contiene el código, los datos y los resultados del modelo sustituto (*surrogate model*) de torque para motores sincrónicos de imanes permanentes superficiales (SM-PMSM) con núcleo ferromagnético y rotor externo. El modelo reemplaza las evaluaciones por elementos finitos (FEA) durante el diseño multiobjetivo del motor (torque específico, eficiencia y ripple de torque) y se entrena con pocas simulaciones FEA.

El trabajo tiene dos etapas:

- **Paper de journal** (*Engineering with Computers*, en preparación): dataset `dataset_v3` y pipeline de scripts `*_v3.py`. Es la versión actual y se describe primero.
- **Etapa ICECET 2026** [1]: notebooks originales y dataset v1. Se describe al final, en [Etapa ICECET](#etapa-icecet-notebooks-v1).

### Modelo paramétrico y compresión del espacio de diseño

El diseño se realiza sobre el plano paramétrico *(l, b)* propuesto en [1]:

- *b = B_g1 / B_hmax* relaciona la componente fundamental de la densidad de flujo en el entrehierro con la máxima admitida en el hierro, y fija las proporciones del espesor del imán, el ancho de diente, el yugo y el *backiron* con reglas de dimensionamiento por flujo.
- *l = (R_o − R_i) / R_o* es la proporción radial de la región activa respecto del radio exterior.

Junto con el radio exterior *R_o*, el paso del imán *α_p* y la apertura de ranura *k_so*, estas cinco variables generan una geometría completa y bien dimensionada. Muestrear este espacio comprimido, en lugar de las dimensiones geométricas sueltas, evita diseños inviables o saturados y reduce las simulaciones FEA necesarias (estudio de compresión, `compression_study_v3.py` y `raw_space_v3.py`). En el código, *l* se llama `x`.

### Modelo sustituto

- **Salidas:** armónicos de Fourier de la forma de onda de torque con carga: el valor medio *T₀* y los armónicos de orden 6 y 12. Para la combinación de 18 ranuras y 24 polos, el cogging tiene 6 períodos por ciclo eléctrico (*N_L* = MCM(18, 24) = 72), por eso aparece en *T₆* y *T₁₂*. *T₁₂* es necesario porque la optimización lleva *T₆* a cero y entonces domina *T₁₂*.
- **Asistencia física:** el modelo analítico aporta el torque *T_an* y una estimación del cogging (método de la energía con permeancia por mapeo conforme), que se usan como entradas adicionales y como referencia de las salidas (se predicen los factores *T_k / T_an*).
- **Regresores:** red neuronal (MLP) y proceso gaussiano (GP). El estudio factorial compara ambos con y sin asistencia física; el surrogate final es el GP con la física en las entradas y en las salidas (`GP-res-in-h12`).

## Estructura del repositorio

```
regen_fea_v3.py, regen_fea.py      generación del dataset v3 (diseños y FEA)
fft_harmonics_v3.py                armónicos de las formas de onda FEA
analytical_v3.py, femm_utils.py    modelo analítico: torque, estimación de cogging
surrogate.py                       código común de los surrogates (NN)
paper_experiments_v3.py            curvas de aprendizaje de las variantes NN
gp_baseline_v3.py                  variantes GP del estudio factorial
pareto5d.py                        candidatos Sobol y Pareto con el ensemble NN
pareto_gp_v3.py                    Pareto con el GP final y validación FEA
test_new_model.py                  FEA completo de un diseño
magnet_loss_fea.py                 pérdidas en los imanes por FEA
fig_selected_design.py             mapa de |B| y mapa de eficiencia del diseño elegido
compression_study_v3.py            estudio de compresión: muestreo sin FEA
raw_space_v3.py                    estudio de compresión: espacio geométrico sin comprimir
paper_figures_v3.py                figuras y números del paper (versión GP)
paper_figures_v3_nn.py             figuras de la versión solo NN
run_v3_supervised.sh               FEA del dataset con reinicio automático
dataset_v3/                        dataset del paper (622 diseños)
dataset_v2/new_model_test/         validaciones FEA de los diseños seleccionados
results/v3/                        resultados de los experimentos
model/                             surrogates entrenados
legacy/                            scripts de exploración de etapas anteriores
*.ipynb, run_sweep.py              etapa ICECET (notebooks v1)
```

Algunos scripts de la etapa v2 (`pareto_surrogate.py`, `paper_experiments.py`, `paper_figures.py`, `selected_design.py`) siguen en la raíz porque el pipeline v3 los importa.

## Requisitos

1. **Python 3.10** con las dependencias de `requirements.txt`:
   ```bash
   python -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```
   Incluye `dolomites` (módulo `koil`, esquema de bobinado por estrella de ranuras) desde el fork en GitHub.
2. **`arfemm`**: biblioteca en MATLAB y Python de Rodrigo Alcoberro para el análisis y diseño de PMSM. No es un paquete: los scripts agregan `/home/adari/arfemm/lib/python` y `lib/examples` al `sys.path`. Las clases que usa el pipeline son `PMSM`, `PMSMTangential` y `PMSMSegmented`, más `magnet_losses.py` y `femm_ans.py`. Si `arfemm` está en otra ubicación, hay que cambiar esa ruta en los scripts.
3. **FEMM 4.2** ([www.femm.info](http://www.femm.info)), solo para los pasos con FEA. En Linux corre con Wine; cada worker usa su propia copia de FEMM.

Los scripts se corren desde la raíz del repositorio.

## Pipeline del paper

Los datos y resultados de cada paso ya están en el repositorio, así que se puede empezar desde cualquier paso. Los que tienen FEA tardan horas.

### 1. Dataset (`dataset_v3`)

```bash
python regen_fea_v3.py designs --n 1160 --seed 2027   # LHS de las 5 variables y modelo analítico
bash run_v3_supervised.sh                             # FEA de cada diseño (regen_fea_v3.py fea, 12 workers)
python fft_harmonics_v3.py                            # armónicos hasta el orden 18
```

El primer bloque de `results/v3/run_pipeline.sh` recalcula la estimación analítica del cogging (`dataset_v3/analytical_cogging.csv`).

Archivos del dataset:

| Archivo | Contenido |
| :--- | :--- |
| `designs.csv` | variables de diseño y resultados del modelo analítico |
| `torque_results.csv` | resultados FEA: torque medio, armónicos con carga (`h`) y en vacío (`c`) hasta el orden 9, ripple, cogging y flujo concatenado por fase |
| `harmonics_fft.csv` | armónicos hasta el orden 18 |
| `analytical_cogging.csv` | estimación analítica del cogging |
| `waveforms/modelNNNN.csv` | formas de onda de torque (36 posiciones por período) |

Los modelos y soluciones de FEMM (`designs/*.fem`, `*.ans`, 1.3 GB) no están en git; se regeneran con `regen_fea_v3.py`.

### 2. Estudio factorial de surrogates

```bash
python paper_experiments_v3.py lc 12      # variantes NN: curvas de aprendizaje (validación cruzada)
python gp_baseline_v3.py 6                # variantes GP con el mismo protocolo
```

Resultados en `results/v3/`: `learning_curves.csv`, `gp_baseline.csv` y las predicciones fuera de muestra (`oof_predictions.csv`, `gp_oof_predictions.csv`).

### 3. Diseño multiobjetivo y validación FEA

```bash
python pareto5d.py 16                     # candidatos Sobol y Pareto con el ensemble NN
python pareto_gp_v3.py                    # GP final, Pareto y selección -> results/v3/gp/
bash results/v3/gp/run_fea.sh             # FEA de los diseños elegidos, pérdidas en imanes, figuras
```

`run_fea.sh` lo escribe `pareto_gp_v3.py` y corre, en orden:

- `test_new_model.py`: FEA de cada diseño elegido, en `dataset_v2/new_model_test/<tag>/`;
- `magnet_loss_fea.py`: pérdidas en los imanes;
- `fig_selected_design.py`: mapa de |B| y mapa de eficiencia, con `--load-curve` para agregar la curva de carga cuadrática;
- `pareto_gp_v3.py validate`: tabla de validación surrogate vs FEA.

### 4. Estudio de compresión del espacio de diseño

```bash
python compression_study_v3.py 20000      # fracción de diseños viables al muestrear sin comprimir
python raw_space_v3.py designs            # espacio geométrico sin comprimir: diseños,
python raw_space_v3.py fea --workers 12   #   FEA
python raw_space_v3.py study 14           #   y curvas de aprendizaje
```

El dataset del espacio sin comprimir (`dataset_raw/`) no está en el repositorio; la curva resultante sí (`results/v3/raw_space_curves.csv`).

### 5. Figuras del paper

```bash
python paper_figures_v3.py                # figuras -> congresos/Journal/figs, números -> results/v3/paper_numbers_v3.txt
```

`paper_figures_v3_nn.py` genera las figuras de la versión anterior del paper, solo con redes neuronales.

## Etapa ICECET (notebooks v1)

Primera versión del surrogate, presentada junto con [1]: tres variables de diseño *(b, l, R_o)*, salidas *T₀*, *T₂* y *T₆* (amplitud y fase) y una MLP en PyTorch con el enfoque PANN de Sakamoto et al. [2], que agrega el cogging analítico de Zhu y Howe [3] como entrada. El *T₂* de esa etapa resultó ser un artefacto del bobinado del modelo FEMM, corregido en el modelo `PMSMSegmented` (ver `TODO.md`).

- **`generate_pinn_dataset.ipynb`:** muestrea *(b, l, R_o)* por LHS, construye cada motor con la clase `PMSM` de `arfemm`, genera los modelos `.fem` y hace el barrido de torque por FEA. Escribe `dataset/designs.csv`, `dataset/torque_results.csv` y `dataset/torque_waveforms/`.
- **`run_sweep.py`:** barrido de torque por FEA del dataset v1 fuera del notebook. Busca el ángulo de conmutación con la fase de la fundamental del torque estático, que no se ve afectada por el cogging.
- **`pinn_torque_femm_pytorch.ipynb`:** entrena la MLP (entradas *b*, *x*, *R_o*, corriente de fase, torque analítico y, opcionalmente, `cogging_zhu`) y guarda el checkpoint en `model/surrogate_model_phase.pt`.
- **`torque_femm_pytorch.ipynb`:** versión puramente basada en datos del mismo surrogate (sin asistencia física).
- **`analyze_pinn_dataset.ipynb`:** análisis del dataset v1.
- **`test_cogging.py`:** tests de las funciones de cogging analítico de `femm_utils.py`.

El dataset v1 está comprimido en `dataset.zip`; la carpeta `dataset/` no está en git.

## Referencias

[1] R. Alcoberro, S. Gonzalez, and S. Verne, "Pareto-Optimal Parametric Design Method for PMSM Applied to eVTOL UAV," in *Proc. VI International Conference on Electrical, Computer and Energy Technologies (ICECET 2026)*, Rome, Italy, Jul. 2026.

[2] Y. Sakamoto, Y. Xu, B. Wang, T. Yamamoto and Y. Nishimura, "Multi-Objective Motor Design Optimization with Physics-Assisted Neural Network Model," in *2023 IEEE International Electric Machines & Drives Conference (IEMDC)*, San Francisco, CA, USA, 2023. DOI: [10.1109/IEMDC55163.2023.10238886](https://ieeexplore.ieee.org/document/10238886)

[3] Z. Q. Zhu and D. Howe, "Influence of design parameters on cogging torque in permanent magnet machines," *IEEE Transactions on Energy Conversion*, vol. 15, no. 4, pp. 407–412, Dec. 2000. DOI: [10.1109/60.900502](https://doi.org/10.1109/60.900502)
