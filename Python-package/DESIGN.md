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
- 2026-12-17. Fase 1 hecha (visto bueno del autor: «sí, sigue con la fase 1 de Python»; subida
  con su permiso: «sí, súbelo con publicarGitHub»): el enlace compila con MSVC, GCC y Clang y
  reproduce a R; los 20 *wheels* (CPython 3.10 a 3.14 en Linux x86_64, Windows x64 y macOS arm64
  y x86_64) y el *sdist* se construyen en GitHub Actions y pasan las pruebas (ver «Fase 1:
  hecho»).
- 2026-12-18. Fase 2 hecha (visto bueno del autor: «sí, empieza la fase 2 de Python»): clase
  `ETS`, `ETSsetup`, `ETSforecast`, `ETSestim`, `ETSvalidate`, `ETScomponents`, `load_data` y
  los siete conjuntos de datos, con su ayuda; 38 pruebas nuevas contra las referencias de R
  (las de MATLAB, sin regenerar). Pasan las 46 (ver «Fase 2: hecho»).
- 2026-12-18. Fase 3 hecha (visto bueno del autor: «sí, sigue con la fase 3 de Python»): clase
  `TETS` (subclase de `ETS`), `TETSsetup`, `TETSforecast`, `TETSestim`, `TETSvalidate`,
  `TETScomponents`, con su ayuda; 13 pruebas nuevas contra las referencias de R y 6 ejemplos
  más. Pasan las 66 (ver «Fase 3: hecho»).
- 2026-12-18. Fase 4 hecha (visto bueno del autor: «sí, sigue con la fase 4 de Python»): clase
  `UComp` con sus métodos, `UC`, `UCsetup`, `UCforecast`, `UCcommand`, `UCestim`, `UCvalidate`,
  `UCcomponents`, `UCfilter`, `UCsmooth`, `UCdisturb`, `UChp`, `getp0` y `coef`, con su ayuda;
  17 pruebas nuevas contra las referencias de R y 14 ejemplos más. Pasan las 97 (ver «Fase 4:
  hecho»).
- 2026-12-18. Fase 5 hecha (visto bueno del autor: «sí, sigue con la fase 5 de Python»):
  `box_cox`, `inv_box_cox`, `auxInvBoxCox`, `invBoxCox`, `Accuracy`, `slide`, `slideAux`,
  `plotSlide`, `tests`, `tsDisplay`, `sumStats`, `gaussTest`, `ident`, `plotBar`,
  `plotAcfPacf`, `cusum` y `varTest`, con su ayuda; 13 pruebas nuevas contra las referencias de
  R y 17 ejemplos más. Pasan las 127 (ver «Fase 5: hecho»). Un posible error de R nuevo
  (`ident` con `nCoef = 1`), corregido en R después (ver «Posibles errores de R»).
- 2026-12-18. Corregido en R `ident` con `nCoef = 1` (decisión 25 de `UComp7/DESIGN.md`;
  visto bueno del autor: «sí, corrige ident en R y sigue con la fase 6»).
- 2026-12-18. Fase 6 hecha (el mismo visto bueno): README de Python y del repositorio,
  `pyproject.toml` completo, licencias de lo que llevan las *wheels*, macOS 11 como versión
  mínima, prueba con las versiones mínimas de las dependencias en GitHub Actions, *sdist* y
  *wheel* de Windows construidos aquí, comprobados con `twine` y probados instalados en un
  entorno limpio (pasan las 128). En GitHub Actions pasa entero tras cinco subidas con
  correcciones de las pruebas (ver «Fase 6: hecho»).
- 2026-12-18. Fase 7 hecha (visto bueno del autor: «sí, empieza la fase 7», y sus órdenes para
  TestPyPI y PyPI): UComp 7.0.0 publicado en TestPyPI y en PyPI
  (https://pypi.org/project/UComp/7.0.0/) desde GitHub Actions por publicación de confianza, con
  las 20 *wheels* y el *sdist*; instalado desde los dos en un entorno limpio, pasan las 128
  pruebas (ver «Fase 7: hecho»).

## Cómo seguir (actualizado el 2026-12-18)

Se trabaja por fases: al terminar cada una se informa al autor (en español) y no se empieza la
siguiente sin su visto bueno.

**Hecho**: las fases 0 a 7. UComp 7.0.0 está en PyPI (`pip install UComp`). No hay fase
siguiente; lo que sigue, solo si el autor lo pide.

**Pendiente, a decisión del autor** (2026-12-18):

- Etiqueta o *release* de Python en GitHub (la `v7.0.0` es la de MATLAB; por ejemplo
  `python-v7.0.0`).
- README del paquete R: no cita las versiones Python ni MATLAB (el README de la raíz del
  repositorio, sí).
- *Wheels* para Linux aarch64 o musllinux (hoy pip compila allí desde el *sdist*, con compilador
  de C++ y BLAS/LAPACK).
- MATLAB: enlazar File Exchange con la *release* v7.0.0 (ver `MATLAB/DESIGN.md`).

**Nueva versión de Python** (la configuración de PyPI, TestPyPI y GitHub ya está hecha):

1. Subir `version` en `pyproject.toml` (PyPI no admite repetir un número) y, si cambió el
   núcleo o R, `python dev/sync.py`, regenerar las referencias y pasar las pruebas.
2. `publicarGitHub("mensaje")` (con permiso): el *push* compila y prueba, sin publicar.
3. Con orden del autor: `gh workflow run python.yml --ref master -f target=testpypi` (o
   *Actions → Python → Run workflow*); unos 20 minutos; el autor aprueba en la página de la
   ejecución (*Review deployments*). Instalar desde TestPyPI en un entorno limpio temporal
   (UComp con `--no-deps -i https://test.pypi.org/simple/`, las dependencias desde PyPI) y pasar
   las pruebas.
4. Con orden del autor: lo mismo con `target=pypi`, y comprobar `pip install UComp==<versión>`
   en un entorno limpio.

**Estado de esta máquina** (2026-12-18):

- Lo último subido a GitHub es el cierre de la fase 7 (este documento). El flujo `Python` pasa
  entero desde el commit 684140c; `MATLAB`, desde e672061.
- `D:/dev/ucomp-venv` tiene UComp instalado en modo editable (2026-12-18), con la DLL de
  OpenBLAS copiada junto al módulo: los cambios en `src/UComp/*.py` se ven sin reinstalar; un
  cambio en `cpp/` exige reinstalar.

**En otro ordenador** (el entorno virtual, OpenBLAS y Armadillo no están en OneDrive):

1. Comprobar las rutas de abajo (Python 3.14 con `py`, MSVC 2022, R y RcppArmadillo); si
   cambian, usar las de esa máquina.
2. Crear el entorno virtual fuera de OneDrive, con permiso del autor, con los paquetes de la
   lista de abajo y `delvewheel`.
3. Desde `Python/`: `python dev/get_deps.py --openblas` descarga Armadillo 15.6.0 a
   `cpp/armadillo` y OpenBLAS 0.3.34 a `cpp/openblas` (ignorados por git y por
   `publicarGitHub()`). `cpp/armadillo` hace falta siempre: sus `LICENSE.txt` y `NOTICE.txt`
   están en `license-files` y sin ellos no se construye (tampoco en modo editable); CMake usa
   entonces sus cabeceras. Usar `OPENBLAS_DIR=<ruta absoluta>/cpp/openblas`.
4. Compilar en modo editable, copiar la DLL de OpenBLAS junto al módulo y pasar las pruebas
   (128 deben pasar).
5. `publicarGitHub()` usa la copia de git `D:\git\UComp`; en otra máquina hay que clonar
   `djpedregal/UComp` en esa ruta (o en otra, y pasarla en el argumento `repo` de
   `publicarGitHub()`) y tener `gh` con sesión iniciada.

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
  `cpp/armadillo` (de `dev/get_deps.py`; en esta máquina, desde el 2026-12-18) o
  `ARMADILLO_INCLUDE` = cabeceras de RcppArmadillo,
  `OPENBLAS_DIR=D:/dev/ucomp-venv/openblas` y
  `D:/dev/ucomp-venv/Scripts/python.exe -m pip install --no-build-isolation -e .`. En modo
  editable la DLL de OpenBLAS no se encuentra sola: se copia a
  `D:/dev/ucomp-venv/Lib/site-packages/UComp/` (en el *wheel* la mete `delvewheel`). Desde Git
  Bash funciona un `.bat` en la carpeta temporal que llama a `vcvars64.bat` (`C:\Program
  Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\`), fija las dos variables
  (`ARMADILLO_INCLUDE=D:/Archivos de Programa/R/win-library/4.6/RcppArmadillo/include`,
  RcppArmadillo 15.6.0.1) y ejecuta el `pip install`, ejecutado con `cmd //c`.
- Pruebas: `D:/dev/ucomp-venv/Scripts/python.exe -m pytest` desde `Python/`.
- *sdist* y *wheel* (fase 6): en el `.bat` de `vcvars64`, con `OPENBLAS_DIR`,
  `python -m build --no-isolation --outdir <carpeta temporal>` desde `Python/`; después
  `delvewheel repair --add-path D:/dev/ucomp-venv/openblas/bin -w <carpeta> <wheel>` y
  `python -m twine check --strict` (`twine` instalado en `D:/dev/ucomp-venv` el 2026-12-18).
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
| 1 | Cabecera de compatibilidad, enlace pybind11 y compilación del núcleo sin cambios (local); *wheels* con LAPACK en GitHub Actions para Windows, Linux y macOS; una llamada correcta en cada uno | hecha |
| 2 | ETS completo, `load_data` y los datos, pruebas contra las referencias | hecha |
| 3 | TETS | hecha |
| 4 | UC | hecha |
| 5 | Box-Cox, `Accuracy`, `slide`, `plotSlide` y diagnóstico | hecha |
| 6 | README, `pyproject.toml` completo, *wheels* y *sdist* finales, prueba del paquete instalado en un entorno limpio, ampliación de `publicarGitHub()` | hecha |
| 7 | Publicación: TestPyPI y después PyPI, solo con orden expresa del autor | hecha |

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

## Organización

```
UComp7/
  reference/                    # referencias de R, compartidas con MATLAB
  Python/
    DESIGN.md  README.md  LICENSE  LICENSES_bundled.txt  pyproject.toml  CMakeLists.txt
    src/UComp/__init__.py       # API pública y __all__
    src/UComp/_errors.py        # UCompError, UCompWarning
    src/UComp/_ts.py            # series: ts_data (as.ts), ts_index y ts_out (ts(x, start=))
    src/UComp/_ets.py           # ETS (ETSmodel.R, ETSestim.R, ETSvalidate.R, ETScomponents.R y
                                # los métodos de ETSS3functions.R)
    src/UComp/_tets.py          # TETS (TETSmodel.R, TETSestim.R, TETSvalidate.R,
                                # TETScomponents.R y TETSS3functions.R)
    src/UComp/_uc.py            # UC (UCmodel.R, UCestim.R, UCS3functions.R; UChp y getp0
                                # de tools.R)
    src/UComp/_data.py          # load_data
    src/UComp/_tools.py         # herramientas (tools.R; box.cox, inv.box.cox, invBoxCox y
                                # auxInvBoxCox, de tools.R y ETSS3functions.R)
    src/UComp/_stats.py         # lo de stats y base de R que usan: round, quantile, acf,
                                # Box.test, shapiro.test, density, var.test, print
    src/UComp/data/*.csv        # copia de reference/data (la hace dev/sync.py)
    cpp/ucomp_core.cpp          # enlace pybind11: lo que hace UCompC.cpp con Rcpp
    cpp/compat/RcppArmadillo.h  # cabecera de compatibilidad (Armadillo + Rprintf)
    cpp/core/                   # copia sin cambios de UComp7/src (generada; no se edita)
    dev/sync.py                 # copia el núcleo, los datos y la licencia
    tests/conftest.py           # ref(), expect_ref() (all.equal de R)
    tests/helpers.py            # expect_ets, expect_uc, expect_text, stop_text (los de MATLAB)
    tests/test_core.py test_ets.py test_tets.py test_uc.py test_tools.py test_data.py
    tests/test_examples.py test_readme.py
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
- Ejecuciones de GitHub Actions (2026-12-17):
  - Primera (50053475997, commit 41fffed): pasan Linux, Windows y el *sdist*; en macOS falla la
    prueba de UC con log(`airpas`), con una línea más en la tabla (la varianza del irregular
    acaba en 0, ver arriba). Se cambió el caso a log(`ipi`).
  - Segunda (50055633937, commit c074906): pasa todo. 8 pruebas en cada uno de los 20 *wheels*
    y en el *sdist*.
- Los *wheels* (Python 3.14; los demás, casi iguales):

  | Plataforma | Tamaño | Bibliotecas incluidas |
  |---|---|---|
  | Windows x64 | 13.8 MB | `libopenblas` 0.3.34 (51 MB sin comprimir) y `msvcp140`, con nombre único |
  | Linux manylinux_2_28 x86_64 | 12.7 MB | `libopenblas` 0.3.15 de AlmaLinux 8, `libgfortran` y `libquadmath` |
  | macOS 13 arm64 y x86_64 | 0.6–0.7 MB | ninguna (Accelerate es del sistema) |

  macOS: se compila con `-mmacosx-version-min=13.3` y la etiqueta queda en `macosx_13_0` (pip
  solo usa la versión mayor desde macOS 11), así que pip lo instala también en 13.0–13.2. Se
  usa la interfaz clásica de LAPACK de Accelerate, no la nueva de 13.3, pero no se ha probado
  en esas versiones. Revisado en la fase 6: ahora la versión mínima es macOS 11.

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

## Fase 2: hecho

- `ETS` es una clase cuyo constructor hace lo que la función `ETS` de R (`ETSsetup` y
  `ETSvalidate`, y `v`); `ETSsetup` crea el objeto sin estimarlo (`ETS.__new__`). Los atributos
  son los campos de la lista de R, en su orden. `ETSestim`, `ETSvalidate` y `ETScomponents`
  trabajan sobre `copy.deepcopy(m)`. `ETSforecast` y `ETSsetup` toman `h = None` como el valor
  por defecto de R (`max(2 * s, 6)` y `2 * s`), y `betaL`, `gammaL` = `None` como `alphaL`.
- Llamada al núcleo (`_ets_call`): los mismos argumentos que en R; `u` como en R (`None`, un
  vector es una fila, una matriz va tal cual y el núcleo la traspone si tiene más filas que
  columnas); `h` se recalcula con `size(u)[1]` de R (longitud de un vector, filas de una
  matriz). Con `bootstrap`, la semilla sale de `np.random.randint`. Un error del núcleo da
  `UCompError(errorText)`.
- `load_data(name)`: `Series` con `PeriodIndex` (`M` o `Q`) leída de `UComp/data/<name>.csv`.
- Ayuda: *docstrings* numpydoc traducidas de los `.Rd`, con los argumentos completos en `ETS`,
  `ETSsetup` y `ETSforecast` (en R, `@inheritParams`); `h` por defecto según la función.
- Pruebas (46; las 8 de la fase 1 y 38 nuevas, unos 12 s): `test_ets.py` (los 19 casos de
  `MATLAB/tests/test_ets.m` con sus tolerancias y motivos, más `DatetimeIndex`, que los verbos no
  cambian la entrada y el orden de los atributos), `test_data.py` (valores exactos, inicio y
  frecuencia de los siete conjuntos) y `test_examples.py` (cada función exportada tiene
  *docstring* con «See Also» y sus ejemplos se ejecutan). Las referencias son las de MATLAB, sin
  regenerar.
- Diferencias con R medidas (MSVC + OpenBLAS): las log-verosimilitudes coinciden en 9 o más
  cifras (MAM −6158.396384 / −6158.396383; MAdA de log(`gdp`) 150.443178 en los dos); `truep`
  hasta 2.6e-5 de diferencia relativa media (MAdA), predicciones hasta 2e-6 y `yForV` hasta
  4.8e-5 (MAdA, con β y γ en su límite). La identificación ANA de log(`airpas`) y Box-Cox
  coinciden hasta el redondeo (1e-16).

## Fase 3: hecho

- `TETS(ETS)`: el constructor está en `__new__`, que devuelve el objeto de `TETSvalidate` (un
  `TETS`) o, si no hay censura, el de `ETSvalidate` (un `ETS`, y entonces Python no llama a
  `__init__`); `__init__` no hace nada y tiene la misma firma, para la ayuda. Sin argumentos,
  `__new__` da un objeto vacío: lo usan `copy.deepcopy` y `TETSsetup`. Los métodos son los de
  `ETS`, con `TETSvalidate` y `TETScomponents` (`_validated` y `_components`).
- `TETSsetup` llama a `ETSsetup` (`lambda_ = 1`, `armaIdent` e `identAll` falsos, α en [0, 1]
  por defecto) y añade `Ymin` e `Ymax` al final (después de `v`, como en la lista de R); con
  censura cambia la clase a `TETS`. La prueba de censura es la de R: reciclado de vectores con su
  aviso, `na.rm` y mínimo de nada igual a `Inf` con su aviso; `&&` evalúa la segunda parte solo
  si hace falta. Un `ETS` de `ETSsetup` no tiene `Ymin` ni `Ymax` (`NULL` en R).
- `TETSestim` usa siempre `TETSc`; `TETSvalidate` y `TETScomponents`, `ETSc` con un `ETS`
  (`inherits(m, "ETS")` en R). Los límites se pasan al núcleo como vectores (da igual la
  orientación, como en R); con *bootstrap*, la semilla va detrás de ellos.
- Ayuda: la de R (la lista de modelos «Error: ? / A», «Trend: ? / N / A / Ad», «Seasonal: ? / N
  / A», aunque se aceptan componentes M: ver los posibles errores de R de MATLAB; `p0` con σ²).
  El ejemplo de `TETS` añade, como en MATLAB, uno con censura (ANA de log(`airpas`) recortada
  abajo en 6).
- Pruebas (13 nuevas en `test_tets.py`, más los 6 ejemplos): los casos de
  `MATLAB/tests/test_tets.m` con sus tolerancias y motivos (`tets_tol`: criterios a 1e-6,
  `truep`, `p` y componentes a 1e-3, predicciones a 1e-4), más `test_classes` (clase, copias y
  que los verbos no cambian la entrada). Los cuantiles de tipo 7 de R son el método por defecto
  de `numpy.quantile`. Pasan las 66 en unos 27 s.
- Diferencias con R medidas (MSVC + OpenBLAS): log-verosimilitudes iguales en 9 o 10 cifras
  (MNM de `airpas` censurada abajo −4379.795882 en los dos; ANM −4497.295204; MNM abajo y arriba
  −3858.897785), salvo la identificación MAdM de log(`ipi`) censurada abajo y arriba
  (708.769368 frente a 708.769380); predicciones hasta 1e-6, `yForV` hasta 7e-5 y componentes
  hasta 2e-5 (MAdM).

## Fase 4: hecho

- `_uc.py` traduce `UCmodel.R`, `UCestim.R` y `UCS3functions.R` (más `UChp` y `getp0` de
  `tools.R`) con la estructura de R y de MATLAB: `_uc_setup` (`UCsetup`), `_uc_command`
  (`UCcommand`, que llama a `_core.UCompC` y reparte su salida en los campos) y los verbos, que
  trabajan sobre `copy.deepcopy`. Los atributos de un `UComp` son los campos de la lista de R
  en su orden (también sin `u` cuando R lo quita y con `hidden` al final tras estimar).
- Se reproducen, como en MATLAB, los avisos de R al reciclar en `matrix()` (`_r_matrix`, como
  `UCompWarning`) y los posibles errores de R de `MATLAB/DESIGN.md`: `UChp` no usa `lambda_`,
  `getp0` siempre para con el error de `names`, y `UCdisturb` de un vector numérico da a `eta`
  tantas columnas como estados, con las perturbaciones recicladas y el aviso de R.
- `predict` usa `scipy.stats.t.ppf` con los grados de libertad de R (observaciones de `y` menos
  parámetros); `tsdiag`, la ACF con `na.pass` y `Box.test` de Ljung-Box traducidos.
- Pruebas (17 nuevas en `test_uc.py`, más 14 ejemplos de la ayuda): los casos de
  `MATLAB/tests/test_uc.m` con sus tolerancias y motivos (`uc_tol`: criterios a 1e-5; `p`,
  `coef`, `covp`, predicciones y componentes a 1e-3; texto 2e-3 relativo; los valores de `p`
  por debajo de −5, varianzas casi nulas en una verosimilitud plana, solo se comparan por estar
  por debajo de −5), más `test_print_plot`, `test_verbose` y `test_unchanged`. `expect_uc`
  comprueba también los nombres de los atributos y su orden, los nombres de filas y columnas y
  la primera fecha. Pasan las 97 en unos 59 s.
- Diferencias con R medidas (MSVC + OpenBLAS; diferencia relativa media, como `all.equal`):
  log-verosimilitudes iguales en 7 cifras o más (identificación de log(`airpas`) 55.725138
  frente a 55.725139; `stepwise` de log(`gdp`) 227.410821 en los dos), salvo rw/equal de
  log(`airpas`) (47.671192 frente a 47.671108) y rw/different (64.235044 frente a 64.234912),
  donde Python acaba algo más arriba; `p` (sin las varianzas casi nulas) hasta 2.7e-4;
  predicciones hasta 5.8e-5, sus varianzas hasta 4.1e-5 y componentes hasta 1.7e-5. `covp`
  coincide hasta 1e-10 o mejor salvo la ARMA identificada de log(`ipi`) (8.2e-5) y el ciclo de
  log(`USgdp`) (0.48, inversa de una hessiana numérica mal condicionada; MATLAB tenía lo mismo y
  la prueba no la compara). `UChp`: 6.5e-8.

## Fase 5: hecho

- `_tools.py` traduce las herramientas de `R/tools.R` (y `invBoxCox` y `auxInvBoxCox` de
  `R/ETSS3functions.R`) con la estructura de las de MATLAB: el cálculo de cada herramienta de
  diagnóstico en una función privada (`_sum_stats_table`, `_ident_table`, `_cusum_data`,
  `_var_test_table`) que comparten la función pública y `tests`, y el dibujo en otra
  (`_draw_bar`, `_draw_gauss`, `_draw_cusum`).
- `_stats.py` tiene lo que R toma de `base` y `stats`, sin depender de cómo lo hace scipy:
  `round` de R ≥ 4.0 (el `round()` de Python, no el de numpy, que redondea al par),
  `quantile` de tipo 7, `acf` con `na.pass`, `Box.test` de Ljung-Box (1 − `pchisq`, como R;
  `tsdiag` de UC lo usa ahora también), `shapiro.test` (`swilk.c`, traducido de MATLAB),
  `density` (`bw.nrd0`, agrupación lineal y FFT), `var.test` y el formato de `print` de
  matrices y `data.frame` (`formatReal`, para el texto de `tests`). scipy se usa solo para las
  distribuciones (normal, t, F, χ²).
- La entrada de las herramientas de diagnóstico puede ser una serie con fechas, un vector o un
  modelo (`ETS`, `TETS` o `UComp`: sus residuos). Como en R, «Data points» y «Missing» de
  `sumStats` de un modelo son el número de campos del objeto y de los que son un solo `NaN`;
  como los atributos de los objetos de Python son los campos de R, aquí coinciden con R (en
  MATLAB no).
- `slide`, `slideAux` y `plotSlide` reproducen el comportamiento de R anotado en MATLAB (el
  primer origen con la serie entera, los datos hasta `orig + j` sea cual sea `step`, la ventana
  que crece) y sus errores ("wrong sign in 'by' argument", "number of items to replace is not a
  multiple of replacement length"). `forecFun` recibe la serie como se dio (`Series` o
  `ndarray`) y puede devolver un `DataFrame` (sus columnas son los nombres de los métodos) o un
  *array*.
- Pruebas (13 nuevas en `test_tools.py`, más 17 ejemplos): los casos de
  `MATLAB/tests/test_tools.m` con sus tolerancias (1e-10 o 1e-12; el texto de `tests`,
  idéntico; el de `tests` de un ETS, con `expect_text` a 1e-3), más `slide` en paralelo,
  `slideAux`, argumentos por nombre para `forecFun` y los errores de `slide` y `plotSlide`.
  `test_examples.py` importa ahora `matplotlib.pyplot` (antes funcionaba solo porque algún
  ejemplo anterior lo importaba). Pasan las 127 en unos 65 s.
- Diferencias con R medidas: del orden del redondeo. Shapiro-Wilk hasta 1.8e-15 (relativa);
  densidad, curva normal, recta del QQ, CUSUM y `Accuracy` hasta 3e-16; histograma, puntos del
  QQ y `sumStats`, idénticos. El texto de `tests` (tres casos) es idéntico al de R.

## Fase 6: hecho

- `README.md` (la página de PyPI): instalación, cambio desde la 1.1.7 (`pip install "UComp<7"`
  para el código antiguo), ejemplo, funciones, tipos, diferencias con R, pruebas y licencias.
  Enlaces y logo con direcciones absolutas de GitHub (PyPI no resuelve las relativas).
  `tests/test_readme.py` ejecuta su código. El README del repositorio (`github/README.md`)
  tiene ahora la carpeta `Python-package/`, la instalación con pip y un ejemplo en Python.
- `pyproject.toml`: palabras clave, clasificadores (Python 3.10 a 3.14, sistemas), enlaces
  (repositorio, documentación, incidencias, paquete R) y licencias. Las *wheels* llevan, además
  de UComp (GPL-3.0-only), Armadillo compilado (Apache-2.0, que pide distribuir su `NOTICE`),
  OpenBLAS y LAPACK (BSD-3-Clause, que piden reproducir su aviso en las distribuciones binarias)
  y, en Linux, `libgfortran` y `libquadmath` (GPL-3.0 con la excepción de GCC). Van en
  `license-files` (`LICENSE`, `LICENSES_bundled.txt` con los textos de OpenBLAS y LAPACK,
  descargados de su repositorio en la versión 0.3.34, y `cpp/armadillo/LICENSE.txt` y
  `NOTICE.txt`) y en la expresión `license` (PEP 639).
- macOS: versión mínima 11.0 en lugar de 13.3 (que venía de una guía genérica para la interfaz
  nueva de LAPACK de Accelerate). Armadillo declara y llama a los símbolos clásicos
  (`dgetrf_`…), que existen en todas las versiones, y con 11.0 el compilador comprueba la
  biblioteca de C++ contra esa versión. Las *wheels* quedan con la etiqueta `macosx_11_0` y se
  instalan desde macOS 11 (antes, desde 13.0 aunque se compilaban para 13.3). Sin probar aún
  en GitHub Actions.
- GitHub Actions: trabajo nuevo `oldest` que instala la *wheel* de Linux para Python 3.10 con
  las versiones mínimas de `pyproject.toml` (numpy 1.24, scipy 1.10, pandas 2.0, matplotlib
  3.7) y pasa las pruebas. Esas cotas no se habían probado nunca.
- `publicarGitHub()` ya copiaba `Python/` desde la fase 1; no necesita más cambios
  (`cpp/armadillo` y `cpp/openblas` siguen fuera).
- Construido aquí (Python 3.14, MSVC, OpenBLAS oficial): el *sdist* (688 ficheros, 0.8 MB, con
  Armadillo) y, a partir de él, la *wheel* de Windows (0.6 MB; 14 MB tras `delvewheel`, con
  `libopenblas` y `msvcp140` con nombre único). La *wheel* lleva los siete CSV de datos (no
  estaba comprobado) y las cuatro licencias en `dist-info/licenses`. `twine check --strict`
  pasa con los dos. Instalada en un entorno virtual nuevo (temporal, en la carpeta de la
  sesión, borrado después), con lo que pip trae de PyPI (numpy 2.5.5, scipy 1.18.1, pandas
  3.1.2, matplotlib 3.11.2) y pytest: pasan las 128 pruebas desde fuera del código fuente.
- Subido a GitHub el 2026-12-18 (commit 123f423, con permiso del autor). El flujo `Python`
  falló; `MATLAB` pasó. Dos causas, corregidas aquí y aún sin subir:
  - `cibuildwheel` prueba primero la *wheel* de Python 3.10, que instala pandas 2.3. Su lector
    de CSV por defecto lee algunos decimales con un error en el último bit (9 de 645 datos de
    `airpas`, 1.8e-12), así que fallaban `test_data` (igualdad exacta) en los tres sistemas y,
    por los datos, `test_short` de ETS (`yForV` 4e-5), `test_numeric` de TETS en Windows (otro
    modelo) y `test_missing` de TETS en macOS (sin convergencia). Ahora `load_data` y
    `ref_input` de las pruebas leen con `float_precision="round_trip"` si pandas es anterior a
    la 3 (en la 3 lee exacto por defecto y ese argumento está obsoleto). Al fallar la primera
    *wheel*, las demás versiones de Python no se probaron.
  - *sdist* (OpenBLAS de Ubuntu, Python 3.14): Q(1) de la tabla de UC con λ estimado
    (`boxcox` de `test_options`) dio 1.7145 frente a 1.7100 de R, 2.6e-3 relativo, por encima
    de la tolerancia (2e-3); ahora 5e-3 en ese caso.
  - Los trabajos `oldest` y la versión mínima de macOS 11 no llegaron a probarse (`oldest`
    depende de las *wheels*).
- Segunda subida (commit 1377503): pasan las *wheels* de Linux y Windows (todas las versiones
  de Python) y el *sdist*. En macOS, la primera *wheel* (Python 3.10, x86_64, Accelerate)
  falló en `test_steps` y `test_options` de TETS, el mismo modelo automático de log(gdp)
  censurada: `p` difería 1.36e-3 en media (tolerancia 1e-3), con los criterios a 1e-6 y
  `truep` a 1e-3 (en MATLAB, 1.05e-3 con el modelo AAdA de esa serie). Tolerancia de `p` a
  3e-3 en esos dos casos, como en los otros de log(gdp) censurada.
- Tercera subida (commit 9926b52): pasan Linux, Windows, el *sdist* y la *wheel* de macOS
  x86_64 (Python 3.10). Falla la de macOS arm64 (Python 3.10) en `test_forecast`,
  `test_steps` y `test_print_plot` de UC, los tres con `rw/equal/arma(0,0)` de log(airpas): el
  irregular sale con varianza cero y se quita el componente (tabla con una línea menos, `covp`
  NaN, sin columna `Irregular`). En ese modelo el irregular no está identificado (varianza
  4e-8, |T| 0.0000) y su *score* sin concentrar queda cerca del umbral de varianza nula de
  `quasiNewtonBSM` (menor que −10 con |gradiente| < 1e-4): unos −8.5 en R y −9.7 en Windows;
  en arm64 lo cruza. Es fragilidad del caso de prueba, no un error. Siguen sin probarse las
  demás *wheels* de arm64 y `oldest`.
- Con el visto bueno del autor («sí, haz los cambios con log(ipi) y pasa las pruebas»), ese caso
  pasa a rw/equal/arma(0,0) de log(ipi) en R (`reference/make_reference.R`), Python y MATLAB:
  nivel 1.92e-4 (|T| 5.65), estacional 1.57e-6 (*score* −6.68), irregular concentrado; con la
  serie perturbada (1e-8 y 1e-6, cinco semillas) `p` se mueve como mucho 1.5e-4 (con
  log(airpas), hasta 1.0). Ya se usaba en `tests_model` de las herramientas, que pasa en arm64.
  Al regenerar `uc` cambian solo `uc_forecast`, `uc_steps`, `uc_methods` y `uc_tsdiag`. Los
  p-valores de Ljung-Box de `test_tsdiag` amplifican la diferencia de la ACF (4e-5) y difieren
  5.7e-4 en media: tolerancia 2e-3 (antes 1e-4). Pasan las 128 de Python y las 15 de UC de
  MATLAB (R2026b); en MATLAB falla `test_examples` por la toolbox instalada en esta máquina
  (ver `MATLAB/DESIGN.md`, «Cómo seguir»).
- Cuarta subida (commit e672061): pasan las 20 *wheels* (también macOS arm64), el *sdist* y el
  flujo `MATLAB` entero. Falla `oldest` (Python 3.10, numpy 1.24, scipy 1.10, pandas 2.0,
  matplotlib 3.7), 4 de 128:
  - `test_annual` de ETS y de UC y `test_short` de ETS: pandas anterior a 2.2 llama "A-DEC" a la
    frecuencia anual ("Y-DEC" después) y `r_start` de `tests/helpers.py` solo conocía "Y". El
    paquete no depende del nombre (usa los objetos `YearEnd` y demás). Corregido aquí: acepta
    "A". Sin subir.
  - `test_lower` de TETS: la identificación de airpas censurada abajo (cuantil 15) da MAdM en
    lugar de MNM. Los datos llegan exactos (`test_data` pasa) y el umbral es el cuantil lineal
    de numpy, así que la diferencia está en el camino del optimizador en el núcleo
    (probablemente las rutinas de OpenBLAS que elige cada procesador). En R, MNM −4379.796
    (AIC 13.630) y MAdM −4380.420 (AIC 13.642), peor aunque MAdM contiene a MNM: R para MAdM en
    un óptimo local pobre. Basta con que MAdM llegue a unos −4376.8 (3 puntos más, por los 3
    parámetros de más) para que gane. Con la serie perturbada en 1e-8 R sigue eligiendo MNM.
    El autor: «mantén el caso y quita la identificación de esa prueba». `test_lower` estima
    ahora MNM fijado y lo compara con la referencia de la identificación (`auto`), con la que
    coincide en todos los campos, tabla incluida. Solo en Python: la prueba de MATLAB (que pasa)
    y las referencias no cambian.
- Quinta subida (commit 684140c, ejecución 50280574038): el flujo `Python` pasa entero, con las
  20 *wheels* probadas (Linux, Windows, macOS x86_64 y arm64; Python 3.10 a 3.14), el *sdist*
  compilado y probado en Linux y `oldest` (Python 3.10 con numpy 1.24, scipy 1.10, pandas 2.0 y
  matplotlib 3.7). Artefactos: *wheels* de Linux 63 MB, de Windows 67 MB y de macOS 7 MB;
  *sdist* 0.8 MB. La fase 6 queda comprobada en GitHub Actions.

## Fase 7: hecho

- Flujo `github/.github/workflows/python.yml`, trabajo `publish`: solo lanzado a mano en
  `master` con `target` `testpypi` o `pypi` (por defecto `none`); necesita `wheels`, `oldest` y
  `sdist`; reúne las 20 *wheels* y el *sdist* de la misma ejecución, comprueba que son 20 + 1 de
  una sola versión y los sube con `pypa/gh-action-pypi-publish@release/v1` (publicación de
  confianza, `id-token: write`, con atestaciones). Subido en el commit f5453c6; su ejecución
  50289553211 pasa y salta `publish`.
- Configuración del autor: publicador de GitHub en PyPI (proyecto `UComp`) y pendiente en
  TestPyPI (`djpedregal/UComp`, `python.yml`, entornos `pypi` y `testpypi`); en GitHub, los dos
  entornos con rama `master` y su aprobación (comprobado con `gh api`).
- TestPyPI: ejecución 50292868743, aprobada por el autor. 21 ficheros
  (https://test.pypi.org/project/UComp/7.0.0/), `twine check` correcto en la acción y licencia
  `GPL-3.0-only AND Apache-2.0 AND BSD-3-Clause AND GPL-3.0-or-later WITH GCC-exception-3.1`.
  Instalado en un entorno limpio temporal (Python 3.14, Windows; UComp con `--no-deps` desde
  TestPyPI y las dependencias desde PyPI): la *wheel* lleva `_core`, `libopenblas`, `msvcp140` y
  los 7 CSV; pasan las 128 pruebas desde fuera del código fuente.
- PyPI: ejecución 50297972205, aprobada por el autor. 21 ficheros en el índice
  (https://pypi.org/project/UComp/7.0.0/; la API JSON tardó unos minutos más en mostrarlos todos).
  `pip install UComp==7.0.0` en un entorno limpio temporal (Python 3.14, Windows) trae numpy
  2.5.5, scipy 1.18.1, pandas 3.1.2 y matplotlib 3.11.2 sin conflictos (`pip check`), y pasan
  las 128 pruebas. Desde ahora `pip install UComp` instala la 7.0.0 en lugar de la 1.1.7.
- Los dos entornos temporales se crearon en la carpeta de la sesión y se borraron.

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
| `invBoxCox(y, yVar, lambda, const = 2)`, `auxInvBoxCox` | mismos nombres y argumentos (`lambda_`); `invBoxCox` de un vector da un `DataFrame` con columnas `y`, `conf-` y `conf+` y de lo demás un `dict` con esas claves (la lista de R) | utilidad |
| `Accuracy(py, y, stdpy = NULL, pval = 95, s = frequency(y), collectFun = mean)` | `Accuracy(py, y, stdpy=None, pval=95, s=None, collectFun=np.mean)` (`s=None` es la frecuencia de `y`); devuelve un `DataFrame` con los métodos (columnas de `py`) como índice | utilidad |
| `slide(y, orig, forecFun, ..., h = 12, step = 1, output = TRUE, window = NA, parallel = FALSE)` | `slide(y, orig, forecFun, *args, h=12, step=1, output=True, window=np.nan, parallel=False, **kwargs)`; devuelve un `SlideArray` (ver «Fase 5: hecho») | utilidad |
| `plotSlide(py1, y, orig, step = 1, errorFun, collectFun = mean)`, `slideAux` | mismos nombres y argumentos (`errorFun=None` da el error de R si falta) | utilidad |
| `tests`, `tsDisplay`, `sumStats`, `gaussTest`, `ident`, `plotBar`, `plotAcfPacf`, `cusum`, `varTest` | mismos nombres y argumentos; las tablas son `DataFrame` y los gráficos, figuras de matplotlib | utilidad |
| datos `airpas`, `ch4`, `gdp`, `ipi`, `OECDgdp`, `sales`, `USgdp` | `load_data("airpas")`… | datos |
| `UCompC`, `ETSc`, `TETSc` (Rcpp) | `UComp._core` | interna |
| `DAYforecast`, `WEEKforecast`, `size`, `plus_one`, `extract`, `colMedians`, `rowMedians`, `removeNaNs`, `conv` | no se traducen (decisión 3) | — |

Argumentos con punto en R: `n.ahead` → `n_ahead`, `gof.lag` → `gof_lag`. Argumento `lambda` →
`lambda_` (`UC`, `UCsetup`, `UCforecast`, `ETS`…, `UChp`, `box_cox`…). Los métodos de las
clases se deciden en su fase con el mismo criterio; cualquier otro cambio de nombre, a esta tabla.

## Tipos (fijados para ETS en la fase 2 y para UC en la fase 4)

| R | Python |
|---|---|
| `ts` | `pandas.Series` con `PeriodIndex` (frecuencia de `frequency()`: 12 / meses por paso si divide a 12, es decir, `M` 12, `Q` 4, `Y` 1), o con `DatetimeIndex` regular (se pasa a `PeriodIndex`); un `DataFrame` de una columna es esa columna. Se guarda en `m.y` así convertida, como `as.ts(y)` en R. Con otra frecuencia (días, semanas…) hay que dar `s`, y los resultados siguen ese paso |
| vector numérico (R lo hace `ts` de frecuencia 1 con `as.ts`) | `ndarray`, lista o `Series` con otro índice: se guarda como `ndarray`, y los resultados llevan los tiempos de R como índice entero (`y` 1, 2, …, n; predicciones n + 1, …), igual que el `ts` de R |
| resultados con fechas (`yFor`, `yForV`, `comp`, `v`…) | `Series` (`yFor`, `yForV`; `v` es la columna `Error` de `comp`) y `DataFrame` (`comp`, con los nombres de los componentes; `ySimul`, h × `nSimul`, columnas 0, 1, …) con el `PeriodIndex` que sigue a `y`, o el índice entero de arriba. `comp` cubre también el horizonte de predicción, como en R |
| `p`, `truep`, `criteria` de ETS (matrices n × 1 sin nombres) | `ndarray` de una dimensión |
| `lambda` (campo y argumento) | `lambda_` (palabra reservada en Python) |
| `table` de ETS (`""` sin validar) | `list[str]` con las líneas del núcleo (cada una con su `\n`); `[]` sin validar. `print(m)` escribe `" ".join(table)`, que es lo que escribe `cat(table)` |
| matrices con nombres de columna (`comp`, `compV`, `a`, `P`) | `DataFrame` con esos nombres de columna |
| vectores con nombres (`p` y `coef` de UC, `getp0`) | `Series` con los nombres como índice |
| `covp` de UC | `DataFrame` con los nombres en filas y columnas |
| `table` (líneas de la validación) | `list[str]`; se escribe como `cat(table)`. En UC, `np.nan` sin validar (`NA` en R) |
| UC con `y` vector numérico (R no lo convierte en `ts`: sus resultados no tienen tiempos) | vectores (`yFor`, `yFit`, `v`…) como `ndarray` de una dimensión; matrices con nombres (`comp`, `a`, `P`…) como `DataFrame` con índice 0, 1, …; sin nombres (`eta`, `eps`), `ndarray` |
| ts de UC con una columna y sin nombres (`yFor`, `eta`, `eps`…; R los llama `Series 1`) | `Series` con el nombre del campo; con varias columnas, `DataFrame` con columnas `Series 1`, `Series 2`… |
| campos de UC que R no crea o quita (`u` sin entradas, `hidden`, `compV`; `NULL` en R) | no están en `vars(m)`, pero `m.u`, `m.hidden` y `m.compV` dan `None`, como `m$u` en R; otro atributo inexistente da `AttributeError` |
| `NULL`, `NA`, `TRUE`/`FALSE` | `None`, `np.nan`, `True`/`False` |
| `stop(msg)` | excepción `UCompError` (subclase de `ValueError`) con el texto de R |
| `warning(msg)` | `warnings.warn(msg, UCompWarning)` |
| `logLik` (con atributos `df` y `nobs`) | `LogLik`, subclase de `float` con atributos `df` y `nobs`; se muestra como en R (`'log Lik.' 47.67119 (df=2)`) |
| `predict.UComp` (matriz `ts` con columnas `frcst`, `lower`, `upper`) | `DataFrame` con esas columnas y las fechas que siguen a `newdata` (o a `y`) |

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
- Fase 2 (ETS):
  - `m.lambda_` en lugar de `m$lambda`, y `m.table == []` en lugar de `""` sin validar (ver
    «Tipos»).
  - `print(m)`, `m` en la consola y `m.summary()`: el `__repr__` de `ETS` hace lo que
    `print.ETS` (valida el modelo si no lo está, sobre una copia, y escribe la tabla). Por eso
    mostrar un objeto sin validar en la consola o en un depurador lo estima.
  - `m.plot()`: un panel de matplotlib por componente (como `plot.ts` de R), con el título
    "Time Series Decomposition"; devuelve la figura.
  - Errores que solo existen en Python (tipo de `y`, fechas irregulares, frecuencia que no se
    deduce de las fechas: "The frequency of y cannot be deduced from its dates: supply s!!"),
    como en MATLAB. `load_data` con un nombre desconocido da `UCompError`.
- Fase 3 (TETS):
  - `TETS` es subclase de `ETS`, así que `isinstance(m, ETS)` es cierto para un `TETS` (en R,
    `inherits(m, "ETS")` es falso). Las funciones eligen el núcleo con `isinstance(m, TETS)`,
    que es lo que hace R con la clase. A diferencia de MATLAB, no hay más divergencia: `TETS(...)`,
    `TETSsetup` y `TETSforecast` devuelven un `ETS` cuando no hay censura, como en R.
  - Avisos de R en la prueba de censura («longer object length is not a multiple of shorter
    object length», «no non-missing arguments to min; returning Inf»): `UCompWarning`.

- Fase 4 (UC):
  - `print(m)`, `m` en la consola y `m.summary()` validan, como `print.UComp` (sobre una copia y
    sin escribir nada más que la tabla), igual que en ETS.
  - `m.tsdiag()`: las tres gráficas de `tsdiag` de R en una figura de matplotlib (residuos
    estandarizados, ACF de los residuos con retardos en años como R, p-valores de Ljung-Box);
    devuelve la figura. `m.plot()`, como en ETS.
  - Un `y` con fechas de frecuencia desconocida (días, semanas…) sin `periods` da el error
    "The frequency of y cannot be deduced from its dates: supply periods!!" (solo en Python).

- Fase 5 (herramientas):
  - Gráficos de matplotlib, no de ggplot2: cada función dibuja en una figura nueva y la devuelve
    (`gaussTest`, `cusum`, `plotAcfPacf`, `tsDisplay`); `plotBar` dibuja en los ejes actuales
    y los devuelve; `ident`, `tests` y `plotSlide` devuelven lo mismo que en R y dejan la figura
    como figura actual. Los objetos llevan un `gid` con el que las pruebas leen sus datos.
  - `runFromTest(s)=True`: `gaussTest` devuelve un `dict` con `W` y `p_value` (R, la lista con
    los dos gráficos y `shapiro.test`), `cusum` un `dict` con sus líneas (`cusum`, `cusumBand`,
    `cusumsq`, `cusumsqBand`, `t`; R, los dos gráficos) y `plotAcfPacf` `None`. Como en MATLAB.
  - `slide` devuelve un `SlideArray`: un `numpy.ndarray` con el atributo `methods` (los
    `dimnames(py)[[3]]` de R, que numpy no tiene); `plotSlide` lo usa para la leyenda.
  - `slide(..., parallel=True)` usa procesos (`ProcessPoolExecutor`, núcleos − 1 como R):
    `forecFun` debe poderse serializar (definida en un módulo, no una `lambda`).
  - `collectFun` de `Accuracy` y `plotSlide` recibe los valores sin los ausentes (en R se le
    pasa `na.rm = TRUE`).
  - `tests` devuelve una lista de líneas (el vector de caracteres de R); `print("".join(out))`
    es `cat(out)`.

## Posibles errores de R

Los encontrados al traducir a MATLAB (`MATLAB/DESIGN.md`, «Posibles errores de R») se reproducen
igual, salvo lo que decida el autor; los nuevos se anotan aquí.

Fase 5 (2026-12-18). Corregido en R con permiso del autor («sí, corrige ident en R»; decisión 25
de `UComp7/DESIGN.md`); MATLAB y Python ya daban el resultado correcto:

- `ident` con `nCoef = 1` (también `tests` de series de menos de 8 datos anuales, donde
  `min(25, n / 4)` da 1): el bucle de la PACF es `for (i in 1:(nCoef - 1))`, que con
  `nCoef = 1` recorre `1:0`, es decir, i = 1 y 0. La PACF queda de longitud 2 y R devuelve una
  tabla de dos filas, la segunda repetida, con SPACF `NA` en las dos: con los 40 primeros datos
  de log(`airpas`), `ident(x, nCoef = 1, runFromTests = TRUE)` da dos filas con SACF 0.773 y
  SPACF `NA`. Debería dar una fila con SPACF igual a SACF (0.773), que es lo que dan MATLAB y
  Python (el bucle `1:0` está vacío en MATLAB y `range(1, 1)` en Python). En R es ahora
  `for (i in seq_len(nCoef - 1))`; las referencias `ident_one` y `tests_short` de `tools_diag` lo
  comprueban.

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
