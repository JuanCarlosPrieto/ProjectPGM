# Resultados medidos

Las nueve corridas de LFA usaron la partición aleatoria de 81/9/10 de cada
matriz, 25 factores y tres semillas de ajuste. La tabla informa media y
desviación estándar muestral entre semillas. En PBMC usé el ajuste disperso de
LFA; en TCGA y GTEx, FactorAnalysis de scikit-learn.

| Conjunto | Muestras de prueba | Genes | ARI | AMI |
|---|---:|---:|---:|---:|
| PBMC | 9.205 | 32.738 | 0,431 ± 0,013 | 0,601 ± 0,009 |
| TCGA disponible | 1.053 | 5.000 | 0,621 ± 0,028 | 0,786 ± 0,010 |
| GTEx v7 | 1.169 | 5.000 | 0,649 ± 0,016 | 0,840 ± 0,004 |

En la figura 2 del artículo la línea de LFA en PBMC está cerca de ARI 0,36
(lectura gráfica aproximada). La media obtenida aquí es unos 0,07 puntos
mayor. Pueden influir el ajuste numérico del modelo factorial, las
inicializaciones y el agrupamiento. El experimento disponible no aísla
la contribución de cada uno.

## Comparación neuronal sobre un subconjunto PBMC

Se evaluaron 36 ajustes independientes: VAE y GMVAE, seis leyes de conteo
y tres semillas de inicialización. Comparten partición, genes y presupuesto
de entrenamiento. Se seleccionaron 512 genes con los 3.645 ejemplos de
entrenamiento. Se usaron 405 células para elegir el checkpoint y 450 para
prueba. Las métricas completas están en `pbmc_pilot/summary.csv`.

| Modelo | Asignación | ELBO por célula | ARI |
|---|---|---:|---:|
| VAE-NB | k-means | −702,77 ± 0,77 | 0,113 ± 0,005 |
| GMVAE-NB | k-means | −699,25 ± 1,44 | 0,114 ± 0,006 |
| GMVAE-NB | componente más probable | −699,25 ± 1,44 | 0,053 ± 0,014 |

El GMVAE-NB alcanzó la mayor ELBO media en este piloto. La mezcla produjo
peor acuerdo con los tipos celulares que k-means sobre el mismo espacio
latente. Este resultado difiere de la ventaja en agrupamiento que muestra
la figura 2 para GMVAE-NB en PBMC completo. Para comparar con el artículo
se necesitan el entrenamiento largo, todas las células y todos los genes.
Cambiar cualquiera de estas tres cosas altera la comparación. Las mediciones
LFA anteriores usan otra escala de datos y se muestran por separado.

`comparison_0.png` y `embedding_0.png` en la carpeta del piloto muestran,
respectivamente, la comparación de todas las leyes y el t-SNE de la corrida
GMVAE-NB mediana según ELBO. La etiqueta de célula se utiliza al colorear.
La semilla de t-SNE es 7.

## Alcance del paquete

- Los modelos, entradas, pérdidas y gráficos del piloto se ejecutaron en CPU.
- Se leyeron los HDF5 oficiales de MBC y MBC-20k y se verificó un ciclo corto
  de entrenamiento y evaluación en cada uno. Estos datos carecen de etiquetas.
- Continúan pendientes las 500 épocas a escala completa, los barridos
  suplementarios a esa escala y las ejecuciones de Seurat, scvis y scVI.
- En una sola actualización de entrenamiento GMVAE-NB con 100 células y
  32.738 genes, el CPU con tres hilos tardó 2,30 s. Extrapolar a 746 lotes
  durante 500 épocas da aproximadamente 10 días por semilla antes de
  validación y evaluación. Es una estimación a partir de un lote.
