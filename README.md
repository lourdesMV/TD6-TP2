# 🎧 Clasificación de géneros musicales con machine learning

**Una canción, sus características acústicas y seis géneros posibles.** Comparamos modelos lineales y ensambles para predecir el género musical, estudiando tanto la primera predicción como el ranking de las tres alternativas más probables.

Proyecto académico en equipo — Tecnología Digital VI, UTDT.  
**Integrantes:** Lourdes Moreira, Juana Arslanian y Matías Cerdeira.

> **El desarrollo está en `lulu-branch`.** La rama `main` contiene los datos iniciales.  
> [Abrir notebook completo](https://github.com/lourdesMV/TD6-TP2/blob/lulu-branch/spotify.ipynb) · [Ver archivos del desarrollo](https://github.com/lourdesMV/TD6-TP2/tree/lulu-branch)

## Lo más interesante

- **4.200 canciones**, seis géneros balanceados y 15 características acústicas.
- EDA de variables como `acousticness`, `energy`, `tempo` y `danceability`.
- Preprocesamiento dentro de pipelines para cada entrenamiento.
- Comparación de regresión logística, Random Forest, Gradient Boosting y XGBoost.
- Validación y búsqueda de hiperparámetros con **grupos de filas acústicamente idénticas** para evitar que crucen entre entrenamiento y validación.
- Comparación de **F1-Macro**, **MAP@3** y calibración de probabilidades.

## Resultados del notebook en lulu-branch

| Medición | Resultado |
|---|---:|
| XGBoost ajustado, F1-Macro medio en CV agrupada | **0,811** |
| Gradient Boosting, F1-Macro en holdout agrupado | 0,768 |
| XGBoost sin calibrar, F1-Macro en holdout | 0,765 |
| XGBoost calibrado, F1-Macro en holdout | **0,779** |
| XGBoost calibrado, MAP@3 en holdout | 0,860 |

CV y holdout son evaluaciones diferentes. Los valores son salidas guardadas del notebook; no representan un puntaje confirmado del leaderboard de Kaggle.

## Cómo ejecutarlo

```bash
git clone --branch lulu-branch https://github.com/lourdesMV/TD6-TP2.git
cd TD6-TP2
python -m pip install jupyter pandas numpy matplotlib seaborn scikit-learn "xgboost==3.4.1"
jupyter notebook
```

Abrir `spotify.ipynb` y ejecutar en orden, con `train.csv` y `test.csv` en la misma carpeta. Las búsquedas de hiperparámetros pueden tardar.

La versión de XGBoost es la indicada por el notebook. El resto del entorno aún necesita un archivo de versiones para reproducirlo de forma más controlada.

## Archivos de interés

- `spotify.ipynb`: exploración, selección de modelos, evaluación y entrenamiento final.
- `train.csv`: observaciones etiquetadas; `Expected` es el género y `Id` el identificador.
- `test.csv`: observaciones para generar predicciones.
- `submission_xgboost.csv`: envío generado con el modelo calibrado.
- `submission.csv`: envío anterior conservado para comparar.

Los archivos de desarrollo y envíos están en `lulu-branch`. También existe una rama de trabajo `juanita-branch`. El agrupamiento controla duplicados exactos de características; no elimina toda posible dependencia entre canciones similares.
