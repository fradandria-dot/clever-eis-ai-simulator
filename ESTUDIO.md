# Estudio del Simulador de Consumo Eléctrico con IA

## 1. ¿Qué hace este servicio?

Genera **perfiles de consumo eléctrico sintéticos** (artificiales) para hogares portugueses, clasificados en tres perfiles:

- **Low** (bajo consumo)
- **Medium** (consumo medio)
- **High** (alto consumo)

El modelo aprende la distribución estadística de los datos reales y genera ejemplos **nuevos** que se parecen a los reales pero no corresponden a ningún hogar en particular (privacidad garantizada).

## 2. Pipeline completo

```
Dataset UCI (370 hogares, 2011-2014)
        ↓
   download_data.py   — descarga 678 MB de datos (solo la primera vez)
        ↓
   preprocess.py       — limpia, reclasifica, normaliza
        ↓
   train.py            — entrena el modelo CVAE + LSTM
        ↓
   generate.py         — genera 500 perfiles sintéticos por clase
        ↓
   app.py (Streamlit)  — dashboard interactivo en http://localhost:8050
```

## 3. Dataset

### Fuente
[UCI Electricity Load Diagrams](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)

### Características
- **370 consumidores** portugueses (subestaciones eléctricas)
- **Periodo**: 2011-2014
- **Resolución**: 15 minutos → remuestreado a 1 hora
- **Tamaño**: 678 MB (descarga única)
- **Valores**: potencia en kW → convertido a Watios
- **Distribución tras limpieza**:
  - 108 consumidores low
  - 112 consumidores medium  
  - 108 consumidores high
  - 42 consumidores descartados (>50% datos faltantes)

### Perfiles de consumo real

| Perfil | Consumidores | Secuencias (24h) | Media (W) | Desv. típica (W) | Daily kWh |
|--------|-------------|------------------|-----------|-------------------|-----------|
| Low | 108 | 120.197 | 52.805 | 19.583 | 1.267 |
| Medium | 112 | 145.689 | 150.460 | 39.363 | 3.611 |
| High | 108 | 146.138 | 1.640.122 | 494.310 | 39.363 |

## 4. Arquitectura del modelo

**Conditional VAE + LSTM** (Variational Autoencoder condicional con LSTM)

```
     24h de consumo (normalizado)
               │
               ▼
    ┌──────────────────────┐
    │  Encoder LSTM (bi)   │  hidden=64, bidireccional
    │  + condición (clase) │  (low/medium/high)
    └──────────┬───────────┘
               │
          media, logvar
               │
               ▼
         ┌──────────┐
         │ Latente z │  dim=8
         └────┬─────┘
              │
              ▼
    ┌──────────────────────┐
    │  Decoder LSTM        │  hidden=64
    │  + condición (clase) │
    └──────────┬───────────┘
               │
               ▼
     24h de consumo sintético
```

### Hiperparámetros finales

| Parámetro | Valor | Nota |
|-----------|-------|------|
| Latent dim | 8 | Capacidad del espacio latente |
| Hidden dim | 64 | Tamaño de la capa LSTM |
| Condiciones | 3 | low, medium, high |
| Data fraction | 0.5 | 50% de los datos (~206K secuencias) |
| Épocas | 30 | Iteraciones de entrenamiento |
| Batch size | 256 | Secuencias por lote |
| Learning rate | 1e-3 | Tasa de aprendizaje inicial |
| KL weight (β) | 0.5 | Peso de la divergencia KL |
| Parámetros totales | ~282.000 | Tamaño del modelo |

## 5. La clave: normalización por consumidor

### Problema original (global)

Se aplicaba un único `StandardScaler` a **todos los valores** de todos los consumidores:

- Media global: 650.330 W
- Desviación global: 3.584.502 W

Efecto: los perfiles low y medium quedaban casi indistinguibles en el espacio normalizado:
- Low normalizado: -0.167
- Medium normalizado: -0.139

El modelo no podía diferenciarlos, generando errores del **+46% en low y -31% en high**.

### Solución (por consumidor)

Cada consumidor se normaliza con su **propia media y desviación**:

- Consumidor A (low, media 53kW): `(valor - 53.000) / 23.000`
- Consumidor B (medium, media 153kW): `(valor - 153.000) / 58.000`
- Consumidor C (high, media 1,7MW): `(valor - 1.700.000) / 784.000`

Al generar, se desnormaliza con la **media de cada clase**:

| Clase | Media de consumidores | Desviación media |
|-------|----------------------|-----------------|
| Low | 53.073 W | 23.085 W |
| Medium | 152.794 W | 58.037 W |
| High | 1.724.499 W | 784.005 W |

## 6. Resultados

### Error en la curva media (comparación real vs sintético)

#### LOW

| Hora | Real (W) | Sintético (W) | Error | % |
|------|----------|---------------|-------|---|
| 00 | 45.923 | 45.338 | 585 | 1.3% |
| 01 | 40.811 | 40.430 | 381 | 0.9% |
| 02 | 37.329 | 36.539 | 790 | 2.1% |
| 03 | 35.119 | 34.388 | 731 | 2.1% |
| 04 | 33.995 | 33.287 | 708 | 2.1% |
| 05 | 34.236 | 33.436 | 801 | 2.3% |
| 06 | 36.633 | 35.940 | 694 | 1.9% |
| 07 | 42.554 | 42.026 | 528 | 1.2% |
| 08 | 49.550 | 49.653 | 102 | 0.2% |
| 09 | 55.683 | 56.121 | 438 | 0.8% |
| 10 | 58.338 | 59.413 | 1.075 | 1.8% |
| 11 | 60.602 | 61.426 | 823 | 1.4% |
| 12 | 61.483 | 61.243 | 240 | 0.4% |
| 13 | 57.976 | 59.824 | 1.848 | 3.2% |
| 14 | 57.966 | 58.566 | 600 | 1.0% |
| 15 | 57.509 | 57.952 | 443 | 0.8% |
| 16 | 57.338 | 58.184 | 846 | 1.5% |
| 17 | 58.990 | 60.078 | 1.088 | 1.8% |
| 18 | 63.974 | 64.402 | 429 | 0.7% |
| 19 | 70.330 | 69.077 | 1.253 | 1.8% |
| 20 | 71.995 | 70.439 | 1.556 | 2.2% |
| 21 | 69.168 | 67.413 | 1.755 | 2.5% |
| 22 | 62.619 | 60.882 | 1.738 | 2.8% |
| 23 | 53.862 | 51.892 | **1.970** | **3.7%** |

#### MEDIUM

| Hora | Real (W) | Sintético (W) | Error | % |
|------|----------|---------------|-------|---|
| 00 | 101.438 | 102.820 | 1.381 | 1.4% |
| 01 | 93.214 | 93.029 | 185 | 0.2% |
| 02 | 88.177 | 87.388 | 789 | 0.9% |
| 03 | 85.506 | 84.927 | 579 | 0.7% |
| 04 | 84.825 | 83.567 | 1.257 | 1.5% |
| 05 | 90.056 | 89.091 | 965 | 1.1% |
| 06 | 112.081 | 111.607 | 474 | 0.4% |
| 07 | 139.002 | 138.500 | 502 | 0.4% |
| 08 | 148.529 | 150.591 | 2.063 | 1.4% |
| 09 | 170.305 | 172.235 | 1.930 | 1.1% |
| 10 | 181.655 | 183.654 | 1.999 | 1.1% |
| 11 | 188.014 | 189.627 | 1.613 | 0.9% |
| 12 | 190.192 | 190.011 | 181 | 0.1% |
| 13 | 185.681 | 187.152 | 1.470 | 0.8% |
| 14 | 184.216 | 184.102 | 114 | 0.1% |
| 15 | 185.416 | 183.473 | 1.943 | 1.0% |
| 16 | 187.738 | 186.229 | 1.509 | 0.8% |
| 17 | 192.036 | 191.036 | 1.000 | 0.5% |
| 18 | 196.935 | 196.812 | 122 | 0.1% |
| 19 | 199.524 | 199.940 | 416 | 0.2% |
| 20 | 195.032 | 196.776 | 1.744 | 0.9% |
| 21 | 185.005 | 186.118 | 1.113 | 0.6% |
| 22 | 159.449 | 163.785 | **4.336** | **2.7%** |
| 23 | 123.109 | 130.719 | **7.609** | **6.2%** |

#### HIGH

| Hora | Real (W) | Sintético (W) | Error | % |
|------|----------|---------------|-------|---|
| 00 | 1.038.424 | 1.040.101 | 1.676 | 0.2% |
| 01 | 883.541 | 878.463 | 5.078 | 0.6% |
| 02 | 810.929 | 795.891 | 15.038 | 1.9% |
| 03 | 765.245 | 757.932 | 7.313 | 1.0% |
| 04 | 759.328 | 757.337 | 1.992 | 0.3% |
| 05 | 854.879 | 859.776 | 4.897 | 0.6% |
| 06 | 1.133.418 | 1.171.612 | **38.194** | **3.4%** |
| 07 | 1.384.349 | 1.426.003 | **41.655** | **3.0%** |
| 08 | 1.492.781 | 1.548.794 | **56.013** | **3.8%** |
| 09 | 1.885.562 | 1.943.319 | **57.757** | **3.1%** |
| 10 | 2.090.976 | 2.128.241 | 37.265 | 1.8% |
| 11 | 2.192.657 | 2.213.554 | 20.897 | 1.0% |
| 12 | 2.245.433 | 2.252.798 | 7.365 | 0.3% |
| 13 | 2.254.386 | 2.253.724 | 662 | 0.0% |
| 14 | 2.246.494 | 2.240.927 | 5.567 | 0.2% |
| 15 | 2.267.168 | 2.245.066 | 22.102 | 1.0% |
| 16 | 2.300.666 | 2.281.961 | 18.706 | 0.8% |
| 17 | 2.338.032 | 2.335.983 | 2.049 | 0.1% |
| 18 | 2.375.484 | 2.367.634 | 7.850 | 0.3% |
| 19 | 2.355.411 | 2.350.706 | 4.705 | 0.2% |
| 20 | 2.269.083 | 2.279.235 | 10.152 | 0.4% |
| 21 | 2.154.858 | 2.147.899 | 6.959 | 0.3% |
| 22 | 1.883.122 | 1.870.494 | 12.629 | 0.7% |
| 23 | 1.415.456 | 1.419.333 | 3.877 | 0.3% |

### Resumen de errores

| Métrica | Low | Medium | High |
|---------|-----|--------|------|
| **Error medio (MAE)** | 893 W (1.7%) | 1.471 W (1.0%) | 16.266 W (0.9%) |
| **Error máx en una hora** | **1.970 W (3.7%)** h23 | **7.609 W (6.2%)** h23 | **57.757 W (3.8%)** h09 |
| **RMSE** | 984 W | 2.150 W | 24.484 W |
| **MAPE** | 1.8% | 1.3% | 1.1% |
| **Daily kWh (real vs sint)** | 1.267 vs 1.268 | 3.611 vs 3.683 | 39.363 vs 41.567 |

### Mejora vs modelo anterior

| Perfil | Error antes (global norm) | Error después (per-consumer norm) |
|--------|--------------------------|----------------------------------|
| Low | +46% | **+0.05%** |
| Medium | +9% | **+2.0%** |
| High | -31% | **+5.6%** |

## 7. Limitaciones del modelo actual

### Variabilidad reducida
El modelo genera secuencias **más suaves** que la realidad:

| Perfil | Desv. típica real | Desv. típica sintética | Diferencia |
|--------|-------------------|----------------------|------------|
| Low | 19.583 W | 16.857 W | **-14%** |
| Medium | 39.363 W | 33.475 W | **-15%** |
| High | 494.310 W | 413.360 W | **-16%** |

Los valores extremos (días de consumo muy alto o muy bajo) no se generan. Esto es esperable en VAEs: reconstruyen bien la media pero pierden los casos atípicos.

### Sin estacionalidad
El modelo **no diferencia** entre:
- Días laborables vs fin de semana
- Invierno vs verano
- Meses del año

Todas las secuencias de 24h se tratan igual, independientemente de cuándo ocurrieron.

### Sin día de la semana
El consumo en domingo puede diferir del lunes, pero el modelo actual no lo modela.

## 8. Posibles mejoras futuras

| Mejora | Impacto estimado | Esfuerzo |
|--------|-----------------|----------|
| Aumentar latent dim a 16 | Mayor variabilidad, mejores extremos | Bajo (solo cambiar parámetro) |
| Períodos de entrenamiento más largos | Mejor convergencia | Medio (más tiempo CPU) |
| Codificar día de semana + mes como condiciones | Estacionalidad realista | **Alto** (requiere rediseñar pipeline) |
| Entrenar con 100% de datos | Mayor precisión | Medio (más tiempo CPU) |
| Generación condicional por hora del día | Transiciones más suaves | Medio |

## 9. Cómo usar el dashboard

```
http://localhost:8050
```

### Pestañas disponibles

1. **Low Profile / Medium Profile / High Profile**
   - Curva media real vs sintética con bandas de desviación
   - Métricas de error: MAE, RMSE, MAPE, Daily kWh

2. **Distribution Comparison**
   - Histogramas superpuestos real vs sintético
   - Test KS (Kolmogorov-Smirnov): mide si las distribuciones son estadísticamente diferentes

3. **Individual Sample Explorer**
   - Examina un perfil sintético concreto vs la media de su clase

4. **Hourly Profile Heatmap**
   - Mapa de calor de 50 muestras sintéticas (cada fila = un día, cada columna = una hora)

### Controles
- **Samples per profile**: cuántos perfiles generar (50-1000)
- **Generate New Samples**: regenerar con nuevos perfiles aleatorios
