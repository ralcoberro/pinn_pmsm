# TODO

> Estado al 2026-12-20: el modelo `PMSMSegmented` y el dataset `dataset_v3` (622 diseños, 5 variables:
> b, l, R_o, α_p, k_so) resolvieron los problemas del bobinado, de los imanes y del entrehierro (ver
> Historial). El paper para *Engineering with Computers* está en `congresos/Journal` (rama
> `eng_with_computers`) y usa el surrogate GP con T₀, T₆ y T₁₂.

## Pendientes
- Al publicarse el paper, cumplir las declaraciones de datos y código:
  - `pinn_pmsm` y `arfemm` son privados. Hacerlos públicos o copiar a este repo los `.py` de `arfemm`
    que usa el pipeline (`pmsm.py`, `pmsm_tangential.py`, `pmsm_segmented.py`, `magnet_losses.py`,
    `femm_ans.py`) y `lib/examples/generate_pinn_dataset.py`.
  - Los `.fem`/`.ans` de `dataset_v3/designs/` (1.3 GB) no están en git: subirlos a Zenodo si se quieren
    publicar, y citar el DOI en la declaración de datos.
- Opcional: estimador de cogging 2-D (subdominios) como referencia de T₆.

## Historial (resuelto)

### Bobinado del modelo FEMM (origen de T₂)
**Problema.** `PMSM.buildInFemm()` de `arfemm` dibujaba la doble capa en forma **radial** y ordenaba los
lados de cada ranura por fase: la fase A quedaba toda junto al entrehierro y la C junto al yugo. En
`dataset_v2` eso desbalanceaba las fases con carga (hasta 12 %, siempre la C) y producía T₂
(T₂/T₀ ≈ 0.29 × desbalance, Spearman 0.97).

**Solución (2026-10-04).** `arfemm/lib/python/pmsm_tangential.py`: `PMSMTangential(PMSM)` pone cada lado
de bobina junto a su diente. Con la muestra 210, T₂/T₀ pasó de 4.35 % a 0.06 % y T₀ subió 5.5 %.
`dataset_v3` se generó con este bobinado. Además, `pmsm.py` ahora arma la doble capa desde las bobinas
de `koil` (commit en `arfemm`, rama `segmented_pmsm`); no cambia los resultados con `PMSMTangential`.

### Imanes y entrehierro
**Problema.** Los imanes eran bloques planos apoyados en el backiron: el entrehierro real era de
0.44–0.59 mm en el centro del imán (0.8 mm solo en los bordes), el campo tenía forma de cúpula y el
cogging FEA era mucho mayor que el analítico.

**Solución.** `arfemm/lib/python/pmsm_segmented.py`: `PMSMSegmented(PMSMTangential)`, con imanes planos
segmentados (máximo 4° mecánicos por segmento, 0.1 mm entre segmentos, `glue_wedge=False`), entrehierro
mínimo t_g y B(θ) calculado rayo por rayo. Tiene también zapatas cónicas.

**Ancho del imán.** Los barridos FEA mostraron que el cogging alto de `dataset_v2` se debía al ancho del
imán y no a su forma plana, y que el criterio 1-D no predice el óptimo. Por eso α_p (y la apertura de
ranura k_so) pasaron a ser variables del LHS de `dataset_v3`.

### Ripple con T₀ y T₆ solamente
La selección de Pareto llevaba T₆ a cero y quedaba dominando T₁₂, que el surrogate no veía. Se agregó
T₁₂ como salida (`fft_harmonics_v3.py` resuelve hasta el orden 17 con 36 puntos por período).
