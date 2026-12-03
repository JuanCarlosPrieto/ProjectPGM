# scVAE — reimplementación pedagógica

Re-implementation of the article by Grønbech et al. (2020),
*scVAE: variational auto-encoders for single-cell gene expression data*.

## Requirements

- Python 3.12

## Environment preparation (Linux / macOS / WSL)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```


## Environment preparation (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

In VS Code: `Python: Select Interpreter` -> `.venv`.

## Installation verification

```bash
python -c "import sys, torch, numpy, scipy, pytest; print(sys.version); print('torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
python -m pip check
```

## Reproducibility
If versions are modified, please...

```bash
python -m pip freeze > requirements-lock.txt
```

## Dataset

Our initial experiments use the CD19+ B-cell dataset from 10x Genomics,
one of the nine populations included in the scVAE paper's PBMC dataset.

The count matrix contains 10,085 cells and 32,738 genes.

Source:
https://www.10xgenomics.com/datasets/cd-19-plus-b-cells-1-standard-1-1-0

Run the following commands from the repository root on Linux:

```bash
mkdir -p data/raw/10x/b_cells

curl -fL --retry 3 \
  https://cf.10xgenomics.com/samples/cell-exp/1.1.0/b_cells/b_cells_filtered_gene_bc_matrices.tar.gz \
  -o data/raw/10x/b_cells/b_cells_filtered_gene_bc_matrices.tar.gz

tar -xzf data/raw/10x/b_cells/b_cells_filtered_gene_bc_matrices.tar.gz \
  -C data/raw/10x/b_cells
```

The extracted files are located in
`data/raw/10x/b_cells/filtered_matrices_mex/hg19/`:

- `matrix.mtx` contains the sparse gene-by-cell count matrix.
- `genes.tsv` contains gene identifiers and names.
- `barcodes.tsv` contains cell identifiers.

The loader transposes the matrix to cells × genes.
Training uses raw counts as reconstruction targets and applies
`log1p` to the encoder input.

## Run the experiments

Activate the environment and run all commands from the repository root:

```bash
source .venv/bin/activate
python -m pytest -q

OMP_NUM_THREADS=2 PYTHONPATH=src python -m scvae.training
OMP_NUM_THREADS=2 PYTHONPATH=src python -m scvae.training_nb

PYTHONPATH=src python -m scvae.plot_training
```

Both models use the same cell split, with seed 7 and approximate
training/validation/test proportions of 81%/9%/10%.

The current configuration trains each model for 20 epochs.
The checkpoint with the lowest observed validation negative ELBO
is saved.

## Generated files

Training produces:

- `checkpoints/poisson_b_cells_best.pt`
- `checkpoints/poisson_b_cells_history.pt`
- `checkpoints/nb_b_cells_best.pt`
- `checkpoints/nb_b_cells_history.pt`

Plotting produces:

- `results/poisson_vs_nb_training.png`

The `data/`, `checkpoints/`, and `results/` directories are excluded from Git. Reproduce their contents using the commands above. Numerical results can vary across software versions and hardware.

## Réplica de los experimentos del artículo

El flujo anterior de CD19+ sigue disponible. El nuevo punto de entrada es
`python -m scvae.replicate`. Las ponderaciones de los modelos pedagógicos
anteriores siguen usando su evaluador original. Las nuevas corridas guardan
su propia arquitectura, índices, semilla y checkpoint.

### Preparar los datos

Desde la raíz, con el entorno activado, define `PYTHONPATH` para la sesión.

```bash
export PYTHONPATH=src
```

En PowerShell usa `$env:PYTHONPATH = "src"`. Si descargaste
`scVAE_datos_preparados.zip`, extráelo en la raíz. Contiene
`data/processed/{pbmc,tcga,gtex}` y puedes empezar a entrenar esos tres conjuntos.
Para reconstruirlos desde los archivos originales, ejecuta:

```bash
python scripts/fetch.py pbmc
python scripts/prepare_pbmc.py
python scripts/fetch.py tcga
python scripts/prepare_bulk.py tcga
python scripts/fetch.py gtex
python scripts/prepare_bulk.py gtex
```

Para los experimentos de cerebro de ratón, descarga solo la versión que vayas
a usar. El entrenador abre directamente el HDF5. La descarga completa ocupa
4,22 GB (decimales). En la matriz grande las lecturas aleatorias de HDF5 pueden
limitar el rendimiento.

```bash
python scripts/fetch.py mbc20k
python scripts/fetch.py mbc
```

| Identificador | Datos verificados | Preparación |
|---|---|---|
| pbmc | 92.043 células × 32.738 genes, 9 clases | Une matrices filtradas v1.1.0 por ID en el mismo orden y conserva el origen de cada código de barras. |
| tcga | 10.530 muestras × 58.581 genes tras mapear los IDs | Invierte log2(x+1) de Xena, redondea, suma por símbolo y conserva 5.000 genes. Usa el campo _primary_site del fenotipo Toil. Hay 29 tejidos y una muestra sin etiqueta. |
| gtex | 11.688 muestras × 54.271 genes tras el mapeo | Lee gene reads v7, agrupa por símbolo y conserva 5.000 genes. Las 53 etiquetas SMTSD se agrupan por el prefijo del tejido en 31 grupos. |
| mbc20k | 20.000 células × 27.998 genes | Subconjunto publicado por 10x. |
| mbc | 1.306.127 células × 27.998 genes | Matriz filtrada completa de 10x v1.3.0, sin etiquetas celulares. |

El artículo informa 10.830 muestras TCGA. La descarga actual tiene 300 menos.
Las URL históricas de anotación fallaron y se usó la tabla de fenotipo Toil
y el mapa GENCODE v23 del mismo hub. Los conteos de las muestras sin clase
participan en el ajuste; sus etiquetas se excluyen al calcular ARI y AMI.
Los 5.000 genes de los dos conjuntos bulk se eligen por varianza global para
seguir el orden de operaciones del software original. Esta elección utiliza
información marginal de validación y prueba y debe mantenerse identificada en
las comparaciones. Las URL y los hashes SHA-256 de los archivos recibidos
están en `scripts/datasets.json` y `scripts/sha256.json`.

### Ejecutar y comparar

```bash
python -m pytest -q
python -m scvae.replicate pbmc --model gmvae --likelihood nb --seed 1 --output results/best-pbmc
python -m scvae.latent_analysis results/best-pbmc
python -m scvae.lfa pbmc --seed 1 --output results/lfa/pbmc_1.json
```

El primer entrenamiento usa 92.043 células, todos los genes, dos capas de 100
unidades, 100 dimensiones latentes y 9 componentes. El modo predeterminado
usa una muestra de Monte Carlo por componente y célula, Adam (0,0001),
normalización por lotes, lote objetivo 100 y hasta 500 épocas. Selecciona por
ELBO de validación sin ponderar y evalúa en prueba. El protocolo PBMC incluye
200 épocas de calentamiento. El generador de la partición es
`numpy.random.RandomState(42)`, independiente de la semilla del ajuste.
Los índices reales dependen también del orden de las muestras.

`--resume` junto a los mismos argumentos recupera los pesos, optimizador,
mejor modelo y generadores aleatorios del último checkpoint, escrito cada
cinco épocas por defecto. Los directorios con resultados terminados contienen
`metrics.json`, `best.pt` y `evaluation.npz` con los índices, la representación
latente y las asignaciones. Los pesos de PyTorch deben provenir de una fuente de
confianza. Para reproducir las ejecuciones en CPU, fija `OMP_NUM_THREADS` y
`OPENBLAS_NUM_THREADS` a 1 o 2, según el número de trabajos simultáneos.

| Comparación | Comando |
|---|---|
| Principal PBMC, tres semillas | `python scripts/suite.py pbmc best --execute` |
| VAE y GMVAE, seis leyes de la figura 2, tres semillas (36 corridas) | `python scripts/suite.py pbmc figure2 --execute` |
| VAE, GMVAE y FA con las familias de conteo | `python scripts/suite.py tcga likelihoods --execute` |
| Barrido de capas, anchura y dimensión latente | `python scripts/suite.py pbmc architecture --execute` |
| GMVAE con 5 a 13 componentes | `python scripts/suite.py pbmc components --execute` |
| Evaluación sobre las mismas células de entrenamiento | `python scripts/suite.py pbmc full-data --execute` |
| Modelo de dos dimensiones | `python scripts/suite.py pbmc two-dimensional --execute` |
| Modelo principal MBC | `python scripts/suite.py mbc best --execute` |
| Tabla y figuras de una comparación | `python scripts/report.py results/paper/pbmc/figure2 results/figure2-report` |

Sin `--execute`, `suite.py` imprime los comandos. `--full-data` usa las mismas
células para ajuste, selección y evaluación y queda marcado en cada resultado.
Las salidas de distintas arquitecturas o protocolos se agrupan por separado.
Para editar un experimento individual utiliza `--hidden`, `--latent`,
`--clusters`, `--warmup` o `--epochs`. Para FA, la red de inferencia puede
ser profunda y el enlace del decodificador es lineal. LFA ajusta 25 factores
gaussianos a log1p(CPM), seguido de k-means. En PBMC usa productos dispersos
centrados para evitar una matriz densa de más de 20 GB en doble precisión.
En los datos bulk el CPM se calcula sobre los 5.000 genes retenidos.

Las seis leyes de la figura principal se identifican como `p`, `nb`, `cp`,
`zip`, `zinb` y `pcp`. El decodificador también admite cola NB (`pcnb`) y
cola Poisson restringida (`pccp`) con corte 4. El GMVAE suma
explícitamente sobre las categorías; devuelve tanto argmax de q(y|x) como
k-means ajustado en los embeddings de entrenamiento. La divergencia gaussiana
se evalúa analíticamente. El código TensorFlow original la estimaba por
muestreo. Ambas estiman el mismo objetivo en esperanza y pueden producir
trayectorias diferentes. Se conservó la parametrización NB de las clases
antiguas; el nuevo protocolo del artículo usa log(r) y logit(p).

### Resultados incluidos y alcance

`experiments/observed/` contiene las métricas y figuras medidas aquí. El piloto
de PBMC compara las seis verosimilitudes de la figura 2 usando 4.500 células,
512 genes seleccionados en entrenamiento, capas 64/64, 16 variables latentes,
20 épocas y calentamiento de 5. Se puede repetir con:

```bash
python scripts/pilot.py
python scripts/report.py results/protocol results/protocol-report
```

La ELBO suma sobre los genes por célula. La del piloto y la del experimento
con 32.738 genes tienen escalas distintas. Las mediciones LFA sí utilizan todos
los ejemplos de cada cohorte descrita arriba. Las verificaciones de MBC y
MBC-20k cubren la lectura y el entrenamiento en subconjuntos. Los entrenamientos
neuronales a escala completa, los barridos suplementarios completos y las
comparaciones externas con Seurat, scvis y scVI siguen pendientes. Los barridos
del artículo pueden ocupar decenas de días de CPU por configuración; utilizar
una GPU requiere una instalación de PyTorch con soporte CUDA.

Se consultaron el artículo (DOI 10.1093/bioinformatics/btaa293), su material
suplementario y el [código original](https://github.com/scvae/scvae/tree/8bf173865658dd4e44d2e369bfdffc8981db5332).
La [guía original](https://scvae.readthedocs.io/en/latest/guide.html) incluye
los comandos TensorFlow de referencia para PBMC y TCGA. Deben ejecutarse en
otro entorno porque ambos proyectos se importan como `scvae`.
