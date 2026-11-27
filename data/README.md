# Datos

Los datos **no se distribuyen** en este repositorio. Provienen de un registro hospitalario de cáncer que contiene información clínica y personal de pacientes, y su uso está sujeto a la autorización de la institución. Esta carpeta está excluida de git (ver `.gitignore`), salvo este archivo.

Para ejecutar los experimentos, coloca los archivos con esta estructura:

```
data/
├── processed/
│   ├── 11_dataset_modelado.csv        # obligatorio
│   ├── indices_etiqueta_dudosa.csv    # obligatorio para las etiquetas B y C
│   └── 02_estado_vital.csv            # opcional, junto con raw/: tablas descriptivas del cuaderno 18
└── raw/
    └── 1_canc.xlsx                    # opcional: registro original (tablas descriptivas del cuaderno 18)
```

Sin los archivos opcionales, el cuaderno 18 omite sus tres tablas descriptivas (perfil de los casos dudosos, tabla de la cohorte y casos por año) y ejecuta todo lo demás.

## `processed/11_dataset_modelado.csv`

Dataset ya preprocesado (imputación, codificación *one-hot*, ordinales y banderas de dato no registrado), sin valores faltantes.

- **Filas:** 1247 pacientes. La primera columna (sin nombre) es el índice de fila del registro original.
- **Objetivo:** `estado_vital_fallecido` (1 = Fallecido, clase positiva; 0 = Vivo).
- **Predictoras:** 77 columnas. `cargar_dataset()` descarta las constantes (`Edad_imputado`), por lo que los modelos usan **76**.
- **Escalas:** `Edad` y `Tiempo de Enfermedad` son continuas (años y días); los ordinales usan `-1` para "no registrado"; el resto son binarias 0/1.

Columnas por grupo de variables (los grupos se usan en la ablación; las columnas `descripcion_caso_cat_*`, `tipo_referencia_cat_*`, `tratamiento_inicial` y `tratamiento_referidos_cat_*` forman además el subconjunto de variables *provisionales*):

<details><summary><b>demograficas</b> (18 columnas)</summary>

- `Edad`
- `sexo_femenino`
- `grado_instruccion_ord`
- `provincia_cat_ANDAHUAYLAS`
- `provincia_cat_ANTABAMBA`
- `provincia_cat_AYMARAES`
- `provincia_cat_CALCA`
- `provincia_cat_CANCHIS`
- `provincia_cat_CHINCHEROS`
- `provincia_cat_COTABAMBAS`
- `provincia_cat_CUSCO`
- `provincia_cat_GRAU`
- `provincia_cat_LA MAR`
- `provincia_cat_LIMA`
- `provincia_cat_PARINACOCHAS`
- `provincia_cat_PROV. CONST. DEL CALLAO`
- `provincia_cat_PÀUCAR DEL SARA SARA`
- `provincia_cat_SAN ROMÁN`

</details>

<details><summary><b>descartada (constante)</b> (1 columnas)</summary>

- `Edad_imputado`

</details>

<details><summary><b>tiempo</b> (1 columnas)</summary>

- `Tiempo de Enfermedad`

</details>

<details><summary><b>banderas</b> (3 columnas)</summary>

- `Tiempo de Enfermedad_imputado`
- `estadio_registrado`
- `grado_diferenciacion_registrado`

</details>

<details><summary><b>atencion</b> (15 columnas)</summary>

- `tratamiento_inicial`
- `tratamiento_referidos_cat_No registrado`
- `tratamiento_referidos_cat_Si`
- `servicio_cat_[1] Medicina`
- `servicio_cat_[2] Cirugía`
- `servicio_cat_[3] Ginecología`
- `servicio_cat_[4] Pediatría`
- `servicio_cat_[5] Emergencia`
- `servicio_cat_[6] Oncología`
- `servicio_cat_[8] Otros`
- `tipo_referencia_cat_cod_2`
- `tipo_referencia_cat_cod_3`
- `descripcion_caso_cat_[1] Diagnosticado y tratado inicialmente (total o parcial) en el Hospital reportante`
- `descripcion_caso_cat_[2] Diagnosticado en otra institución y recibiendo todo o parte del tratamiento inicial en el hospital reportante`
- `descripcion_caso_cat_[3] Diagnosticado y recibiendo todo el tratamiento inicial en otra institución`

</details>

<details><summary><b>tumor</b> (39 columnas)</summary>

- `estadio_ord`
- `grado_diferenciacion_ord`
- `primer_diagnostico_cat_[2] Hallazgo incidental por exploración clínica`
- `primer_diagnostico_cat_[3] Hallazgo incidental por exploración endoscópica`
- `primer_diagnostico_cat_[4] Hallazgo incidental por imágenes`
- `primer_diagnostico_cat_[5] Hallazgo incidental por exploración quirúrgica`
- `primer_diagnostico_cat_[6] Presentación Clinica (con Síntoma)`
- `primer_diagnostico_cat_[7] Hallazgo incidental en la autopsia`
- `primer_diagnostico_cat_[8] Otros`
- `base_diagnostica_cat_[1] Solamente Clínico`
- `base_diagnostica_cat_[2] Por Imágenes`
- `base_diagnostica_cat_[3] Por Endoscopía, Colonoscopía,IVVA, etc`
- `base_diagnostica_cat_[4] Cirugía Exploradora`
- `base_diagnostica_cat_[5] Exámenes Bioquímicos y/o inmunológicos`
- `base_diagnostica_cat_[6] Citología o Hematologia Lámina`
- `base_diagnostica_cat_[7] Histología de Metástasis`
- `base_diagnostica_cat_[8] Histología de tumor primario`
- `base_diagnostica_cat_[9] Desconocido`
- `topografia_grupo_Digestivo`
- `topografia_grupo_Genital femenino`
- `topografia_grupo_Genital masculino`
- `topografia_grupo_Hematológico/linfático`
- `topografia_grupo_Mama`
- `topografia_grupo_Otro / no clasificado`
- `topografia_grupo_Piel`
- `topografia_grupo_Respiratorio`
- `topografia_grupo_SNC`
- `topografia_grupo_Tiroides/endocrino`
- `topografia_grupo_Urinario`
- `morfologia_grupo_ADENOCARCINOMA SAI`
- `morfologia_grupo_CARCINOMA CANALICULAR INFILTRANTE, SAI (C50.-)`
- `morfologia_grupo_CARCINOMA DE CELULAS ACINOSAS`
- `morfologia_grupo_CARCINOMA DE CELULAS ESCAMOSAS SAI`
- `morfologia_grupo_CARCINOMA HEPATOCELULAR SAI (C22.0)`
- `morfologia_grupo_CARCINOMA SAI`
- `morfologia_grupo_CARCINOMA,TIPO DIFUSO (C16.-)`
- `morfologia_grupo_NEOPLASIA GLANDULAR INTRAEPITELIAL, GRADO III`
- `morfologia_grupo_Otro`
- `morfologia_grupo_TUMOR MALIGNO`

</details>

## `processed/indices_etiqueta_dudosa.csv`

Una columna `indice` con los índices (del dataset anterior) de los 128 pacientes registrados como "Vivo" que tienen fecha de defunción válida y estado descrito "Fallecido". Con ellos se construyen las tres versiones de la etiqueta:

| Etiqueta | `cargar_dataset(...)` | Tratamiento de los 128 casos | Pacientes | Fallecidos |
|---|---|---|---|---|
| A, original | `"original"` | Se respeta el registro | 1247 | 745 (59.7 %) |
| B, corregida (principal) | `"corregida"` | Pasan a Fallecido | 1247 | 873 (70.0 %) |
| C, excluida | `"excluida"` | Se eliminan | 1119 | 745 (66.6 %) |
