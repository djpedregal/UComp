# UComp 7 para Python — notas de diseño

## Objetivo

Versión Python de UComp 7.0.0, publicada en PyPI como el proyecto `UComp` (versión 7.0.0, que
sustituye a la 1.1.7 de julio de 2024) y en GitHub (`djpedregal/UComp`, carpeta
`Python-package/`). Un usuario de UComp en R debe reconocerlo todo: los mismos nombres de
funciones y de argumentos, los mismos valores por defecto, los mismos campos en los resultados,
el mismo texto impreso y los mismos números.

El paquete R (la carpeta superior, `UComp7`) es la **referencia**: la versión Python es correcta
cuando reproduce lo que da R, y las pruebas lo comprueban contra los resultados escritos por R en
`UComp7/reference/` (los mismos que usa la versión MATLAB).

El núcleo C++ (`UComp7/src`) **no se toca**: la versión Python es una tercera interfaz al mismo
núcleo, con pybind11. Solo se escriben en Python las envolturas y lo que en R está escrito en R.
La versión MATLAB (`UComp7/MATLAB`, terminada) es el ejemplo a seguir: mismo reparto de
fases, mismas referencias, mismas decisiones donde el lenguaje no obliga a otra cosa.

## Estado

- 2026-12-17. Fase 0 hecha (visto bueno del autor: «sí, empieza la fase 0 de Python»):
  decisiones del autor, inventario, este documento y el entorno virtual `D:/dev/ucomp-venv`.
- 2026-12-17. Fase 1 en curso (visto bueno del autor: «sí, sigue con la fase 1 de Python»): el
  enlace compila aquí con MSVC y reproduce a R (ver «Fase 1: hecho»); el *wheel* de Windows,
  construido y reparado aquí como lo hará GitHub Actions, pasa las pruebas. Falta comprobar en
  GitHub Actions los *wheels* de Linux y macOS y el *sdist* (hay que subir con
  `publicarGitHub()`, con permiso del autor).

## Cómo seguir (actualizado el 2026-12-17)

Se trabaja por fases: al terminar cada una se informa al autor (en español) y no se empieza la
siguiente sin su visto bueno.

**Siguiente**: subir con `publicarGitHub("mensaje")` (con permiso del autor) y revisar el flujo
`Python` de GitHub Actions (*wheels* de Linux, Windows y macOS y el *sdist*); después, cerrar la
fase 1 e informar al autor.

**Comandos** (desde Git Bash, en la máquina con disco `D:`):

- Python: `py -3.14` (el `python` a secas es el aviso de la Microsoft Store). Entorno virtual
  `D:/dev/ucomp-venv` (fuera de OneDrive), creado el 2026-12-17 con permiso del autor: Python
  3.14.8, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2, pytest 9.2.0, build,
  scikit-build-core 1.2.0 y pybind11 3.1.0. Su intérprete:
  `/d/dev/ucomp-venv/Scripts/python.exe`. Nada se instala en el Python global.
- Compilador: MSVC 2022 (`vcvars64.bat`), el mismo con el que compila el MEX. CMake: el de Visual
  Studio (dentro de `vcvars64`); no hay otro instalado.
- OpenBLAS para Windows: versión oficial 0.3.34 (`OpenBLAS-0.3.34-x64.zip`, enteros de 32 bits)
  en `D:/dev/ucomp-venv/openblas`, descargada el 2026-12-17. Exporta los nombres con guion bajo
  (`ddot_`), los que usa Armadillo.
- Compilar e instalar en modo editable (desde `Python/`, en PowerShell, dentro de `vcvars64`):
  `ARMADILLO_INCLUDE` = cabeceras de RcppArmadillo (o `cpp/armadillo/include`),
  `OPENBLAS_DIR=D:/dev/ucomp-venv/openblas` y
  `D:/dev/ucomp-venv/Scripts/python.exe -m pip install --no-build-isolation -e .`. En modo
  editable la DLL de OpenBLAS no se encuentra sola: se copia a
  `D:/dev/ucomp-venv/Lib/site-packages/UComp/` (en el *wheel* la mete `delvewheel`).
- Pruebas: `D:/dev/ucomp-venv/Scripts/python.exe -m pytest` desde `Python/`.
- `python dev/sync.py` copia el núcleo, los datos y la licencia (solo lo que cambió, y lo dice).
- R: `"/d/Archivos de Programa/R-4.6.2/bin/Rscript.exe"`. Los `Rscript -e` largos fallan desde Git
  Bash: escribir el código en un fichero de la carpeta temporal y ejecutarlo.
- Referencias: desde `UComp7`, `Rscript reference/make_reference.R [temas]` (ver
  `MATLAB/DESIGN.md`, «Referencias y pruebas»).
- Ningún fichero temporal fuera de la carpeta temporal de la sesión.

## Decisiones del autor (fase 0, 2026-12-17)

1. **Nombre y ubicación**: el proyecto `UComp` de PyPI, versión 7.0.0 (sustituye a la 1.1.7:
   quien actualice cambia de API), con `import UComp` como antes. Se desarrolla en
   `UComp7/Python/` (fuera del paquete R: `^Python$` en `.Rbuildignore`); `publicarGitHub()` se
   ampliará (fase 6) para copiarla a `Python-package/` del repositorio.
2. **API**: la de UComp 7 en R, como en MATLAB: mismos nombres de funciones, argumentos y campos
   (`yFor`, `armaIdent`, `periods`…). `lambda` es palabra reservada en Python: pasa a `lambda_`.
   No se mantiene la API de la 1.1.7 (`s` en `UC`, `lambdaBoxCox`, ARIMA, PTS…).
3. **Alcance**: el de MATLAB. UC, ETS y TETS con sus métodos; Box-Cox; `Accuracy`, `slide` y
   `plotSlide`; diagnóstico con gráficos (`tests`, `tsDisplay`, `sumStats`, `gaussTest`, `ident`,
   `plotBar`, `plotAcfPacf`, `cusum`, `varTest`). No se traducen ARIMA y PTS (no están en R 7),
   `DAYforecast`, `WEEKforecast` ni las utilidades propias de R (`size`, `plus_one`, `extract`,
   `colMedians`, `rowMedians`, `removeNaNs`, `conv`).
4. **Versiones y dependencias**: Python 3.10 o posterior (paquetes compilados para 3.10 a 3.14 en
   Windows, Linux y macOS); numpy, scipy, pandas y matplotlib, todas obligatorias, con cotas
   inferiores. Las series de tiempo son `pandas.Series` con `PeriodIndex` (lo que es un `ts` en R).
5. **Entorno**: `D:/dev/ucomp-venv` (ver «Comandos»).

## Fases

Las mismas que en MATLAB, con la comprobación de los paquetes compilados (*wheels*) adelantada a
la fase 1: incluir LAPACK en ellos para las tres plataformas es lo que más puede fallar.

| Fase | Contenido | Estado |
|---|---|---|
| 0 | Decisiones, inventario, este documento y el entorno virtual | hecha |
| 1 | Cabecera de compatibilidad, enlace pybind11 y compilación del núcleo sin cambios (local); *wheels* con LAPACK en GitHub Actions para Windows, Linux y macOS; una llamada correcta en cada uno | |
| 2 | ETS completo, `load_data` y los datos, pruebas contra las referencias | |
| 3 | TETS | |
| 4 | UC | |
| 5 | Box-Cox, `Accuracy`, `slide`, `plotSlide` y diagnóstico | |
| 6 | README, `pyproject.toml` completo, *wheels* y *sdist* finales, prueba del paquete instalado en un entorno limpio, ampliación de `publicarGitHub()` | |
| 7 | Publicación: TestPyPI y después PyPI, solo con orden expresa del autor | |

## Reglas de trabajo

- Los ficheros de R (`R/`, `DESCRIPTION`, `NAMESPACE`…) y el núcleo C++ (`src/`) no se modifican
  desde aquí. Si al traducir aparece un error de R, se para, se avisa al autor y se anota en
  «Posibles errores de R»; solo se corrige en R con su permiso, y después se regeneran las
  referencias.
- No se mejora nada al traducir: los algoritmos se traducen tal como están.
- Nada de instalar paquetes fuera de `D:/dev/ucomp-venv`, ni en él sin necesidad de la fase; ni
  paquetes de R sin permiso.
- Ficheros temporales, en la carpeta temporal de la sesión.
- Publicar (TestPyPI, PyPI, GitHub) es público e irreversible en PyPI (una versión no se puede
  volver a subir): solo con orden expresa del autor.
- Ninguna mención al asistente de programación en código, comentarios, documentación, nombres de
  fichero, metadatos del paquete ni commits. Su fichero local de instrucciones (solo
  `@DESIGN.md`) no se publica: `publicarGitHub()` lo excluirá, como el de MATLAB.

## Organización (prevista)

```
UComp7/
  reference/                    # referencias de R, compartidas con MATLAB
  Python/
    DESIGN.md  README.md  LICENSE  pyproject.toml  CMakeLists.txt
    src/UComp/__init__.py       # API pública y __all__
    src/UComp/_ets.py _tets.py _uc.py _tools.py ...   # un módulo privado por fichero de R
    src/UComp/data/*.csv        # copia de reference/data (la hace dev/sync.py)
    cpp/ucomp_core.cpp          # enlace pybind11: lo que hace UCompC.cpp con Rcpp
    cpp/compat/RcppArmadillo.h  # cabecera de compatibilidad (Armadillo + Rprintf)
    cpp/core/                   # copia sin cambios de UComp7/src (generada; no se edita)
    dev/sync.py                 # copia el núcleo, los datos y la licencia
    tests/conftest.py  tests/test_*.py
```

## Núcleo C++ y enlace

- Como en MATLAB: el núcleo solo depende de R en `Rprintf` y en el `#include <RcppArmadillo.h>`
  de `src/qnpp.h`. Los dos se resuelven con `cpp/compat/RcppArmadillo.h`, encontrada antes en la
  ruta de *includes*: incluye Armadillo y define `Rprintf`, que escribe en `sys.stdout` de Python
  en el momento (como en R).
- `cpp/core/` es una copia exacta de la misma lista de ficheros que usa MATLAB
  (`ARMAmodel.h`, `BSMmodel.h`, `DJPTtools.h`, `ETSmodel.h`, `SSpace.h`, `TETSmodel.h`,
  `boxcox.h`, `qnpp.h`, `qnpp.cpp`, `stats.h`), hecha por `dev/sync.py`.
- `cpp/ucomp_core.cpp` (módulo `UComp._core`) tiene las tres órdenes de `UCompC.cpp`: `UCompC`,
  `ETSc` y `TETSc`, con los mismos argumentos en el mismo orden, y devuelve un `dict` con los
  campos de la lista de R. El cuerpo de cada una es una copia del de `UCompC.cpp`, como en
  `MATLAB/src/UComp_mex.cpp`; solo cambia la conversión de entradas y salidas.
- Las excepciones de C++ pasan a Python como `RuntimeError` con su mensaje.
- Generador aleatorio del *bootstrap*: como en MATLAB, `ETSc` y `TETSc` reciben una semilla, que
  la envoltura saca del generador global de numpy, así que `np.random.seed(n)` hace
  reproducible el *bootstrap*. Los valores simulados no coinciden con los de R.
- Ctrl-C no interrumpe el núcleo (como en MATLAB); se dirá en la ayuda.
- Armadillo 15.6.0 (la del paquete R, como en MATLAB), oficial.

## Fase 1: hecho

- `dev/sync.py`: copia `cpp/core/` (la lista de MATLAB), `src/UComp/data/*.csv` (de
  `reference/data`) y `LICENSE` (de `github/LICENSE`). Comprobado: copia exacta.
- `cpp/compat/RcppArmadillo.h`: la de MATLAB sin lo propio de la BLAS de MATLAB
  (`ARMA_BLAS_LONG_LONG`, los nombres sin guion bajo de Windows): OpenBLAS y Accelerate usan
  enteros de 32 bits y exportan `ddot_`.
- `cpp/ucomp_core.cpp` (módulo `UComp._core`): las funciones `UCompC`, `ETSc` y `TETSc`, que
  reciben los argumentos por posición en el orden de R (y, `ETSc` y `TETSc`, una semilla
  opcional al final) y devuelven un `dict` con los campos de la lista de R en su orden. Los
  cuerpos son **copia literal** de los del MEX (`MATLAB/src/UComp_mex.cpp`, líneas de `UCompC`
  a `TETSc`), que a su vez copian `UCompC.cpp`; solo cambian las conversiones (`toMat`,
  `toString`… y `wrap`, con los mismos nombres que en el MEX). `std::cout` y `Rprintf` van a
  `sys.stdout` durante cada llamada (`py::scoped_ostream_redirect`). Los escalares admiten un
  número o un *array* (se toma el primer elemento, como `as<>()` de Rcpp); `None` es una matriz
  vacía; un vector es una columna.
- `CMakeLists.txt` y `pyproject.toml` (scikit-build-core, pybind11 ≥ 3.0, versión 7.0.0): con
  `/bigobj` y `_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR` en MSVC (lo aprendido con MATLAB R2022b).
  Armadillo de `cpp/armadillo/include` o de `ARMADILLO_INCLUDE`; BLAS y LAPACK: OpenBLAS de
  `OPENBLAS_DIR` (Windows), Accelerate (macOS) u OpenBLAS del sistema (Linux, `BLA_VENDOR`).
- `dev/get_deps.py`: descarga Armadillo 15.6.0 oficial (con `LICENSE.txt` y `NOTICE.txt`, que
  van al *sdist*) a `cpp/armadillo` y, con `--openblas`, OpenBLAS 0.3.34 a `cpp/openblas`. Lo
  usan cibuildwheel y el trabajo del *sdist*. Probado aquí (en la carpeta temporal).
- Referencia nueva: tema `core` de `make_reference.R` (`reference/core_calls.json`). Envuelve
  `ETSc`, `TETSc` y `UCompC` en el espacio de nombres del paquete mientras corre una función de
  R y guarda los argumentos exactos y la salida de la última llamada: ETS MAM de `airpas`
  (validación y componentes), identificación ETS de log(`gdp`), modelo inválido (error), TETS MNM
  de `airpas` censurada abajo en su cuantil 15 y UC rw/equal/arma(0,0) de log(`ipi`). Solo
  casos bien condicionados (ver `MATLAB/DESIGN.md`). El de UC era al principio log(`airpas`),
  pero allí la varianza del irregular acaba en 4e-8, junto a su límite, y en macOS (Accelerate)
  en 0, con una línea más en la tabla; con `ipi` todas quedan dentro (0.20, 1.6e-3 y 1).
- `tests/test_core.py` (8 pruebas; `conftest.py` de la guía, con `REF_DIR` =
  `../../reference`): las seis llamadas de R con sus mismos argumentos, los mismos campos en el
  mismo orden, las mismas formas (`vec` n × 1, `rowvec` 1 × n), los mismos textos (sin el
  criterio de parada del optimizador), la salida a `sys.stdout` y la semilla. Tolerancias, las
  de MATLAB. Diferencias medidas con R (MSVC + OpenBLAS frente a GCC + la BLAS de R):

  | Caso | Log-verosimilitud (Python / R) | Mayor diferencia relativa media |
  |---|---|---|
  | ETS MAM | −6158.396384 / −6158.396383 | `p` 2.3e-4 (*scores*); el resto ≤ 6e-6 |
  | ETS identificación (MAdA) | 150.443178 / 150.443178 | `p` 1.2e-2 (*scores* en su límite); `yForV` 5e-5 |
  | TETS MNM | −4379.795882 / −4379.795882 | `yForV` 2.7e-6 |
  | UC rw/equal de log(`ipi`) | 919.511515 / 919.511514 | `yForV` 6.2e-5; `covp` 2.9e-4 (se compara con 2e-2, como en MATLAB) |

- *Wheel* de Windows hecho aquí como lo hará cibuildwheel (Python 3.14, Armadillo y OpenBLAS de
  `get_deps.py`, `delvewheel repair --add-path`): lleva `libopenblas` y un `msvcp140` propios
  con nombre único en `ucomp.libs/`, así que no choca con el `MSVCP140.dll` de otro programa
  (el problema de MATLAB R2022b). Instalado en `D:/dev/ucomp-venv` y probado desde fuera del
  código fuente: pasan las 8 pruebas.
- *sdist* (25 ficheros): `CMakeLists.txt`, `pyproject.toml`, `LICENSE`, `README.md`, `cpp/` y
  `src/UComp/` (más `cpp/armadillo/` cuando existe); sin `dev/`, `tests/`, `DESIGN.md` ni el
  fichero local de instrucciones (`sdist.exclude`).
- `publicarGitHub()` copia `Python/` a `Python-package/` (sin el fichero local de instrucciones,
  `*.pyd`, `cpp/armadillo`, `cpp/openblas` ni lo que genera la compilación);
  `github/.gitignore` ignora lo mismo.
- GitHub Actions (`github/.github/workflows/python.yml`, flujo `Python`): cibuildwheel 4.4.0
  para CPython 3.10 a 3.14 en `ubuntu-24.04` (manylinux x86_64, OpenBLAS de `dnf`),
  `windows-2022` (x64, OpenBLAS oficial) y `macos-15` (arm64 y x86_64, Accelerate), cada
  *wheel* probado con `pytest`; y el *sdist*, construido con Armadillo, instalado en Linux con
  la OpenBLAS del sistema y probado. Se ejecuta al cambiar `Python-package/`, `R-package/src/`,
  `reference/` o el flujo, y a mano.

## Fase 1: plan (2026-12-17, antes de empezarla)

1. `dev/sync.py`, la cabecera de compatibilidad y `cpp/ucomp_core.cpp` (traducción del
   *gateway* MEX a pybind11).
2. `pyproject.toml` (scikit-build-core) y `CMakeLists.txt`; compilación local con MSVC y
   `pip install -e .` en `D:/dev/ucomp-venv`. LAPACK en Windows: una versión oficial de OpenBLAS
   (DLL y biblioteca de importación), incluida en el *wheel* con `delvewheel`.
3. Una llamada de cada orden contra R (ETS MAM de `airpas`, TETS censurado, UC llt/equal), como
   la comprobación de la fase 1 de MATLAB.
4. GitHub Actions (`github/.github/workflows/python.yml`): cibuildwheel para CPython 3.10 a 3.14
   en Windows (OpenBLAS + `delvewheel`), Linux (manylinux, `openblas-devel` + `auditwheel`) y
   macOS arm64 (Accelerate), cada *wheel* probado con las mismas llamadas. Solo se ejecuta al
   subir el repositorio (`publicarGitHub()`, con permiso del autor).

## Correspondencia R → Python

`import UComp` da acceso a todo. Clases `UComp`, `ETS` y `TETS(ETS)` (los nombres de clase de R),
con atributos que se llaman como los campos de la lista de R. Los verbos son funciones del
módulo que devuelven una **copia** del modelo (en R, `m2 <- UCestim(m)` no cambia `m`; en
Python los objetos se pasan por referencia, así que cada verbo trabaja sobre `copy.deepcopy`).
Los métodos S3 pasan a ser métodos de la clase.

| R | Python | Tipo |
|---|---|---|
| `UC`, `UCsetup`, `UCforecast` | mismos nombres (devuelven un `UComp`) | constructor |
| `UCestim`, `UCvalidate(sys, printScreen = TRUE)`, `UCcomponents`, `UCfilter`, `UCsmooth`, `UCdisturb`, `UCcommand` | mismos nombres y argumentos | verbo |
| `UChp(y, lambda = 1600)` | `UChp(y, lambda_=1600)` | utilidad |
| `getp0` | `getp0` | utilidad |
| `print.*`, `summary.*` | `__repr__` (escribir `m` en la consola) y `m.summary()` | resultado |
| `plot.*`, `fitted.*`, `residuals.*` | `m.plot()`, `m.fitted()`, `m.residuals()` | resultado |
| `coef.UComp` | función del módulo `UComp.coef(m)`: `UComp` tiene el atributo `coef` (el campo de R), que no es lo mismo, como en MATLAB | resultado |
| `logLik`, `AIC`, `BIC` de `UComp` | `m.logLik()`, `m.AIC()`, `m.BIC()` | resultado |
| `predict.UComp(object, newdata, n.ahead, level = 0.95)` | `m.predict(newdata=, n_ahead=, level=0.95)` | resultado |
| `tsdiag.UComp(object, gof.lag)` | `m.tsdiag(gof_lag=)` | resultado |
| `ETS`, `ETSsetup`, `ETSforecast`, `ETSestim`, `ETSvalidate`, `ETScomponents` | mismos nombres | constructor/verbo |
| `TETS`, `TETSsetup`, `TETSforecast`, `TETSestim`, `TETSvalidate`, `TETScomponents` | mismos nombres; sin censura devuelven un `ETS`, como en R (en Python una función puede devolver otra clase, a diferencia del constructor de MATLAB) | constructor/verbo |
| `box.cox`, `inv.box.cox` | `box_cox`, `inv_box_cox` | utilidad |
| `invBoxCox`, `auxInvBoxCox`, `Accuracy`, `slide`, `plotSlide`, `slideAux` | mismos nombres y argumentos | utilidad |
| `tests`, `tsDisplay`, `sumStats`, `gaussTest`, `ident`, `plotBar`, `plotAcfPacf`, `cusum`, `varTest` | mismos nombres y argumentos | utilidad |
| datos `airpas`, `ch4`, `gdp`, `ipi`, `OECDgdp`, `sales`, `USgdp` | `load_data("airpas")`… | datos |
| `UCompC`, `ETSc`, `TETSc` (Rcpp) | `UComp._core` | interna |
| `DAYforecast`, `WEEKforecast`, `size`, `plus_one`, `extract`, `colMedians`, `rowMedians`, `removeNaNs`, `conv` | no se traducen (decisión 3) | — |

Argumentos con punto en R: `n.ahead` → `n_ahead`, `gof.lag` → `gof_lag`. Argumento `lambda` →
`lambda_` (`UC`, `UCsetup`, `UCforecast`, `ETS`…, `UChp`, `box_cox`…). Los métodos de las
clases se deciden en su fase con el mismo criterio; cualquier otro cambio de nombre, a esta tabla.

## Tipos (propuesta; se fija en las fases 2 a 5)

| R | Python |
|---|---|
| `ts` | `pandas.Series` con `PeriodIndex` (frecuencia 12 `M`, 4 `Q`, 1 `Y`), o con `DatetimeIndex` regular de esas frecuencias (se pasa a `PeriodIndex`); un `ndarray` o una lista son una serie sin fechas de periodo 1, con `s`/`periods` como en R |
| resultados con fechas (`yFor`, `yForV`, `comp`, `a`, `P`, `v`…) | `Series`/`DataFrame` con el `PeriodIndex` que sigue a `y`; sin fechas, `ndarray` (o `DataFrame` con índice 1, 2, … donde R tiene nombres de columna) |
| matrices con nombres de columna (`comp`, `compV`, `a`, `P`) | `DataFrame` con esos nombres de columna |
| vectores con nombres (`p` y `coef` de UC, `getp0`) | `Series` con los nombres como índice |
| `covp` de UC | `DataFrame` con los nombres en filas y columnas |
| `table` (líneas de la validación) | `list[str]`; se escribe como `cat(table)` |
| `NULL`, `NA`, `TRUE`/`FALSE` | `None`, `np.nan`, `True`/`False` |
| `stop(msg)` | excepción `UCompError` (subclase de `ValueError`) con el texto de R |
| `warning(msg)` | `warnings.warn(msg, UCompWarning)` |
| `logLik` (con atributos `df` y `nobs`) | a decidir en la fase 4 (un `float` con `df` y `nobs` accesibles) |

Posiciones que ve el usuario (observaciones de un *outlier*, `orig` de `slide`): con la
numeración de R (desde 1), porque son números de observación de la tabla impresa de R, no
índices de Python.

## Divergencias respecto a R

Las de MATLAB que no dependen del lenguaje, previstas también aquí:

- Valores simulados del *bootstrap* (otro generador) y últimas cifras de los parámetros y
  estadísticos (otro compilador, otra BLAS).
- UC con un solo estado: R devuelve `a` y `P` sin `ts`; Python, con fechas como con dos o más
  estados (la misma decisión que tomó el autor para MATLAB el 2026-12-17; confirmar si se quiere
  otra cosa en Python).
- `box.cox` → `box_cox`, `inv.box.cox` → `inv_box_cox`, `n.ahead` → `n_ahead`, `gof.lag` →
  `gof_lag`, `lambda` → `lambda_`.
- `coef` como función del módulo (ver «Correspondencia»).

## Posibles errores de R

Los encontrados al traducir a MATLAB (`MATLAB/DESIGN.md`, «Posibles errores de R») se reproducen
igual, salvo lo que decida el autor; los nuevos se anotan aquí.

## Referencias y pruebas

- Las de MATLAB: `UComp7/reference/*.json` (escritas por R con `save_ref()`), leídas por
  `tests/conftest.py` (`ref()`, `expect_ref()`, la comparación `all.equal()` de R) con la misma
  ubicación relativa (`../reference` desde `Python/`, `reference/` en el repositorio).
- Lo aprendido en MATLAB: tolerancias con el motivo escrito en cada prueba (las de
  `MATLAB/tests` son el punto de partida), el criterio de parada del optimizador no se compara,
  y los casos mal condicionados ya están sustituidos en las referencias.
- Además de los casos de R: una prueba de que los verbos no cambian el modelo de entrada.
- `pytest` desde `Python/` en `D:/dev/ucomp-venv`; en GitHub Actions, con cada *wheel*.

## Versión anterior (1.1.7)

Publicada en PyPI el 2024-07-30 solo como *sdist* (15 MB), con los módulos compilados metidos
dentro (`*.pyd` y `*.cpython-311-darwin.so`, es decir, Windows y macOS con Python 3.11) y
`libopenblas.dll`; dependía de `requests` y `seaborn`. Incluía ARIMA y PTS y tenía una API
parecida a la de R pero no igual (`ETS(y, s, u, model, …)`, `lambdaBoxCox`). Su código fuente no
está en el disco ni en el historial de git del repositorio; solo en ese *sdist*.
