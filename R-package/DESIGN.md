# UComp 7 — notas de diseño

## Objetivo

Renovación completa del paquete R `UComp` y paso a la versión 7 (`Version: 7.0.0` en
[DESCRIPTION](DESCRIPTION), con su entrada en [ChangeLog](ChangeLog)).

Las decisiones de la renovación se irán añadiendo aquí paso a paso. Lo que no esté decidido en
este documento no se cambia por iniciativa propia: se pregunta antes.

## Punto de partida

- Versión actual: 6.0.0 (paquete R sobre un núcleo C++ vía Rcpp/RcppArmadillo).
- Familias de modelos en la 6.0.0: UC, ETS, ARIMA y TETS (Tobit ETS).
- Código R en `R/`, núcleo C++ en `src/`, documentación roxygen en `man/` y `NAMESPACE`
  (generados, no se editan a mano), datos en `data/`.

## Reglas de trabajo

- Solo se modifican ficheros dentro de esta carpeta (`UComp7`); nada de carpetas superiores.
- Se trabaja siempre aquí (`UComp7`, en OneDrive). El repositorio de GitHub
  (`djpedregal/UComp`) tiene una copia de git en `D:\git\UComp` que no se edita a mano: la
  actualiza `publicarGitHub()` de `publicar_github.R` (local, no se sube). Copia el paquete a
  `R-package/` y `github/` (README, `.gitignore` y licencia de la raíz del repositorio) y el logo
  a la raíz; sin argumentos solo muestra los cambios y con un mensaje hace commit y push. Es la
  única excepción a la regla anterior. `dev/` y `.clang-format` no se suben.
- `MATLAB/` es la versión MATLAB (fuera del paquete R: `^MATLAB$` en `.Rbuildignore`). Sus
  decisiones, su estado y cómo seguir están en `MATLAB/DESIGN.md`; usa el núcleo C++ de `src/`
  sin cambios.
- `Python/` es la versión Python (fuera del paquete R: `^Python$` en `.Rbuildignore`), igual que
  la de MATLAB: decisiones, estado y cómo seguir en `Python/DESIGN.md`; usa el núcleo C++ de
  `src/` sin cambios y las referencias de `reference/`.
- `reference/` (fuera del paquete R: `^reference$`) guarda los resultados de referencia que escribe
  el paquete R para las pruebas de las versiones MATLAB y Python
  (`Rscript reference/make_reference.R`) y los datos en CSV. Se regenera tras cualquier cambio en
  `R/` o `src/`.
- `NAMESPACE`, `man/`, `R/RcppExports.R` y `src/RcppExports.cpp` se regeneran
  (`devtools::document()`, `Rcpp::compileAttributes()`), nunca se editan a mano.

## Decisiones de la versión 7

### 1. Se eliminan por completo los modelos ARIMA (hecho)

A partir de la versión 7 el paquete solo ofrece las familias UC, ETS y TETS. ARIMA no se mantiene
ni como función oculta ni como opción interna. Hay que quitar:

- R: `R/ARIMAmodel.R`, `R/ARIMAestim.R`, `R/ARIMAvalidate.R`, `R/ARIMAS3functions.R` (funciones
  `ARIMA`, `ARIMAsetup`, `ARIMAestim`, `ARIMAforecast`, `ARIMAvalidate` y los métodos S3 de la
  clase `ARIMA`).
- C++: `src/ARIMAmodel.h`, `src/ARIMASSmodel.h`, el punto de entrada `ARIMAc` de
  `src/UCompC.cpp` y su `#include`, y los `#include "ARIMASSmodel.h"` de `src/BSMmodel.h`, que
  no usa nada de ese fichero.
- Textos que citan ARIMA: `R/UComp-package.R`, `R/onAttach.R`, `README.md` y la referencia a
  Gómez y Maravall (2000) en el campo `Description` de `DESCRIPTION`.
- Después se regeneran `NAMESPACE`, `man/` y los `RcppExports`.

`src/ARMAmodel.h` **se mantiene**: lo usan los modelos UC para el término irregular ARMA.

### 2. ETS y TETS se estiman con `qnpp` (hecho)

`quasiNewtonETS` (en `src/ETSmodel.h`) es ahora una envoltura de `qnpp::quasiNewton` con búsqueda
lineal de retroceso (`Backtracking`) y los primeros `nparConst` parámetros acotados en [-100, 100].
`src/qnpp.h` y `src/qnpp.cpp` son una copia de `c++_optim/qnpp` con tres cambios: Armadillo de
RcppArmadillo, `Rprintf` en lugar de `printf`, y en `stopCriteria` la subida del objetivo
(código 6) se comprueba antes que la tolerancia en parámetros (código 3), para que un paso fallido
muy corto no se tome por convergencia.

`quasiNewtonBSM` usa piezas de `qnpp` (decisión 6).

### 3. Restricción continua de β y γ en ETS y TETS (hecho)

Con las restricciones estándar, los límites superiores de β y γ dependen siempre de α:
β ∈ [βmín, mín(βmáx, α)] y γ ∈ [γmín, mín(γmáx, 1 − α)]. Antes `etsMatrices` solo los ajustaba
cuando β ≥ α o γ ≥ 1 − α, y además lo guardaba en `m->limits` de forma permanente, así que el
objetivo no dependía solo de `p` y saltaba en esas fronteras.

- `m->limits` guarda los límites fijos y ya no cambia tras `initPar`.
- `etsLimits` da los límites para un α dado; `transETS`, `untransETS` y `dtransETS` (en
  `src/ETSmodel.h`) pasan de *scores* a parámetros reales, al revés y la jacobiana. Se usan en
  `etsMatrices`, en `initPar`, al guardar resultados en `ETSclass::estim` y `TETSclass::estim`, y
  en el gradiente exacto, que incluye ahora ∂β/∂p(α) y ∂γ/∂p(α).
- Los valores de los *scores* no coinciden con los de la 6.0.0; los de los parámetros reales, solo
  donde se llega al mismo óptimo.
- En `initPar`, los candidatos iniciales con γ > 1 − α (pesos 1.33 de `pesos`) son inadmisibles:
  dan verosimilitud NaN y se descartan.

### 4. Candidatos iniciales de ETS (hecho)

En `initPar`, el bucle que evalúa los candidatos iniciales de (α, β, φ, γ) recorría
`p0all.n_rows` (número de parámetros) en lugar de `p0all.n_cols` (candidatos), así que solo se
probaban los primeros; venía de la 6.0.0. Ahora se recorren todos, y en los modelos con tendencia
se añaden los mismos candidatos con β = 0.01·α. Sin ellos MAM en `airpas` caía en un óptimo local
con β ≈ α (−6322.6, peor que MNM, que está anidado en él) y la identificación elegía MNM; con ellos
llega a −6158.4 y se identifica MAM, como en la 6.0.0.

### 5. Verosimilitud de TETS en logaritmos (hecho)

`llikTETS` descartaba las observaciones con verosimilitud 0 (`find(llik > 0)`), así que predecir
fuera de rango no penalizaba y había ajustes degenerados (log-verosimilitud 0, parámetros que no se
movían). Ahora cada observación aporta su log-verosimilitud con `logLikTobit` (censuradas con
`logNormCdf`, exacta en la cola) y las que faltan aportan 0.

### 6. BSM con piezas de `qnpp` (hecho)

`BSMclass::quasiNewtonBSM` mantiene su bucle (varianza concentrada, varianzas nulas, amortiguamiento
de la tendencia DT) pero usa `qnpp::lineSearch`, `qnpp::bfgs` y `qnpp::stopCriteria` en lugar de
las de `optim.h`. La única diferencia efectiva es que `qnpp::bfgs` no actualiza la hessiana cuando
falla la condición de curvatura; con eso, en 126 modelos UC de prueba (7 series en logaritmos ×
tendencia rw/llt/dt × estacional none/equal/different × irregular none/arma(0,0)) mejoran 36 ajustes
frente a la 6.0.0 (varios en cientos de puntos de log-verosimilitud), empeoran 2 (menos de 0.5) y
el tiempo pasa de 9.1 a 12.9 s.

Se probó también `qnpp::lineSearchFletcher` (con gradiente en cada punto de prueba calculado con la
`innVariance` de ese punto, y vuelta a la búsqueda por retroceso si no baja el objetivo) y se
descartó: frente a la búsqueda por retroceso empeoraba 57 ajustes, mejoraba 15 y tardaba casi 3
veces más; la optimización se paraba cerca del punto inicial.

Se eliminó de `quasiNewtonBSM` el bloque "Trying new point": exigía `flag > 105`, que
`stopCriteria` no devuelve nunca, así que no se ejecutaba (venía así de la 6.0.0).

### 7. Se elimina `optim.h` (hecho)

Sus otros dos usuarios pasan a `qnpp::quasiNewton` con `LineSearchMethod::Backtracking`:
`SSmodel::estim` en `src/SSpace.h` (estimación general en espacio de los estados; hoy no se llama,
BSM usa `BSMclass::estim`) y `BoxCoxEstim` en `src/boxcox.h` (λ de Box-Cox cuando `lambda = NULL`).
Los λ elegidos para 10 series coinciden con los anteriores hasta el quinto decimal.

### 8. Limpieza y errores de ETS y TETS (hecho)

- Restos de compilación: se borraron `src/*.o` y `src/UComp.dll` y se añadieron a `.gitignore` y
  `.Rbuildignore`. Como casi todo el C++ está en cabeceras incluidas en `UCompC.cpp`, con un `.o`
  antiguo se podía cargar código viejo sin aviso.
- Se quitó de `etsMatrices` la rama de restricciones admisibles (`parConstraints == 'a'`): estaba sin
  terminar, imprimía un polinomio fijo y no se podía alcanzar (`UCompC.cpp` fija `"standard"`). Con
  ella se fueron `polyETS` e `invPolyETS`, que solo usaba esa rama.
- `p0` del usuario (α, β, φ, γ): `initPar` lo tomaba como *scores* sin transformarlo. Ahora se lleva
  justo dentro de sus límites (α primero; β y γ con los que implica α; φ dentro de `phiL`) y se pasa a
  *scores* con `untransETS`. MAM en `airpas` con `p0` en el óptimo llega a −6158.4 (antes −7902.2).
- `checkLimits` sustituía los límites superiores de β y γ del usuario por α y 1 − α; ahora toma el
  mínimo. Con los límites por defecto no cambia nada. Ahora sí se aplica la comprobación (anterior)
  de que cada intervalo mida al menos 0.02.
- `ETSsetup` (y `TETSsetup`, que lo llama) decía "Wrong alpha limits!!" para β, γ y φ.
- TETS pasaba `&data.m` al optimizador y a `llikTETS`, que lo convierten a `TETSmodel*`; ahora pasa
  `&data`. Funcionaba solo porque `m` es el primer miembro.

Los 126 ajustes ETS y los 126 UC de prueba y la salida de TETS no cambian.

### 9. La búsqueda lineal de `qnpp` no acepta objetivos NaN (hecho)

`qnpp::lineSearch` (retroceso de Armijo) seguía mientras `obj > obj0 + α·dir`; con `obj` NaN la
comparación es falsa y el punto NaN se aceptaba. Pasaba en ETS cerca de α → 1 y β → 0: el objetivo
es casi plano en los *scores*, BFGS proponía pasos enormes, el *score* de α llegaba a 768 y `trans`
daba `exp(768)/(1 + exp(768)) = inf/inf`. Ahora un objetivo NaN cuenta como paso fallido y se sigue
reduciendo el paso. El cambio está también en el original `c++_optim/qnpp.cpp`.

Frente a la decisión 8: mejoran 10 de los 126 ajustes ETS (AAN de `airpas` −6730.806 → −6730.235,
AAA de `sales` +89.9, MAA de `airpas` +19.4, MAA de `ch4` +14.7) y no empeora ninguno; la
identificación no cambia. Los 4 modelos UC que daban NaN (llt/dt con estacionalidad `different`)
ahora convergen y el resto no cambia. Los λ de Box-Cox no cambian. En TETS, MAM de `airpas/1000`
censurada abajo pasa de −3050.2 a −2265.5.

Se probó también hacer `trans` y `dtrans` estables (`lo + (hi − lo)/(1 + exp(−p))`) y se descartó:
sin el NaN, los pasos enormes llegan a la zona saturada, el optimizador se queda allí y empeoraban 3
ajustes (MAM de `ch4` −47.3, que cambiaba su identificación a MAdM).

### 10. Gradiente numérico de ETS y TETS con paso relativo (hecho)

`gradETS` (modelos con alguna componente M, ANN y modelos con ARMA) y `gradTETS` (siempre) usaban
diferencias hacia delante con paso fijo 1e-8, que para estados iniciales del orden de cientos (nivel
de `airpas` ≈ 570) es ruido de redondeo. Ahora usan `differential(p)` de `src/SSpace.h`, paso
1e-8·máx(|p|, 1) con el signo de p, y dividen por el paso realmente dado tras el redondeo
(`p0(i) − p(i)`).

Frente a la decisión 9: mejoran 7 de los 126 ajustes ETS (MNA de `airpas` +39.0, MAdA de `airpas`
+13.5, AAdM de `airpas` +5.7, AAdM de `USgdp` +3.2, AAdM de `OECDgdp` +1.1, y dos por debajo de 0.1)
y empeora 1 (MAdN de `ipi` −0.33); la identificación no cambia. En TETS mejoran MAM de log(sales)
(445.15 → 447.97) y MAM de `airpas/1000` censurada abajo (−2265.5 → −2062.5); el resto queda igual.

### 11. Limpieza de código de depuración (hecho)

En `src/BSMmodel.h`, `src/ETSmodel.h`, `src/SSpace.h` y `src/TETSmodel.h` se quitaron:

- Las líneas comentadas que volcaban variables (`.print(...)`, `cout << ...`), incluidos los bloques
  que solo hacían eso, como el que mostraba la tabla de resultados.
- Dos `save(...)` comentados con rutas personales y un bloque `/* ... */` de impresiones al final de
  `ETS`.
- Las funciones comentadas `BSMclass::showInputs` y `SSmodel::print`, junto con sus declaraciones;
  la de `SSmodel::print` seguía activa sin definición.
- La función `BSM` de `src/BSMmodel.h` y su declaración: un programa principal suelto que el paquete
  no llamaba (con `Rprintf("empiezo ...")` de depuración); `UCompC.cpp` tiene su propio camino.
- La variable sin usar `initialConcentratedPar` de `quasiNewtonBSM`.

Se dejó el código antiguo comentado que no imprime (nombres con `snprintf`, mensajes de error,
alternativas). Los resultados de ETS, UC, TETS y Box-Cox no cambian.

### 12. Un solo paso de la recursión para todos los modelos ETS y TETS (hecho)

La recursión de cada modelo estaba escrita aparte en `llikETS`, `ETSclass::components`, las
funciones de simulación (`simulForecast45` y `AMM`, `AMA`, `AMN`, `AAM`, `ANM`, `MMM`, `MMN`, `MMA`),
`ETSclass::forecast`, `llikTETS` y `TETSclass::components`, y las copias no coincidían. Ahora hay
dos funciones en `src/ETSmodel.h`:

- `etsPredict(m, x, mu, r, Fx, k)`: un paso de cualquier modelo en forma de innovaciones (Hyndman et
  al., 2008, tablas 2.2 y 2.3): y = μ + u + r·ε, x(t) = F·x + k·r·ε, con r = 1 (error aditivo) o μ
  (multiplicativo) y las ganancias k para el error en unidades de y, iguales para los dos tipos de
  error. Los modelos lineales usan F, g y w.
- `etsSimul`: simulación (o predicción con errores nulos) a partir de `etsPredict`.

`llikETS`, `ETSclass::components`, la predicción de las clases 4 y 5 y la de *bootstrap*,
`llikTETS` y `TETSclass::components` son un solo bucle sobre `etsPredict`. Las fórmulas analíticas
de predicción de las clases 1, 2 y 3 se mantienen. `ETSmodel.h` pasa de 2438 a 1899 líneas y
`TETSmodel.h` de 1400 a 703.

Errores de las copias antiguas que desaparecen:

| Dónde | Modelos | Error |
|---|---|---|
| ETS | AAM, AAdM | pendiente actualizada con β·e/ℓ en lugar de β·e/s |
| TETS | ANM | ganancia estacional dividida por ℓ + s en lugar de ℓ |
| TETS | AMM, AMdM | ganancia estacional dividida por s·b en lugar de ℓ·b |
| TETS | MNA | ganancias divididas por μ en lugar de multiplicadas |
| TETS | MNM | ganancias sin escalar |
| TETS | MNN, MNA, MAA, MNM, MAM | sin las variables exógenas en la predicción |
| ETS, componentes | AMN, ANM, AAM, AMM (y amortiguados) | ajuste o nivel mal calculados con variables exógenas |
| ETS, predicción | MNM (analítica) | sin las variables exógenas en la predicción puntual |

Otros cambios de comportamiento:

- Componentes de TETS en los modelos no lineales: cubren también el horizonte de predicción (antes
  NaN), como ya hacían los lineales.
- Error multiplicativo en TETS: la escala es μ sin las variables exógenas, como en ETS (antes
  |μ + u|). Solo cambia con variables exógenas o con μ < 0.

Comprobación con los parámetros fijos (los estimados con el código anterior; 30 modelos × con y sin
variable exógena × ETS, *bootstrap* y TETS en `airpas` y `airpas/100` censurada en su cuantil 15):
todo coincide (diferencia relativa < 1e-6) salvo los modelos de la tabla. En TETS, los modelos con
error M dan además valores distintos cuando μ < 0, que es lo que pasaba en muchos de los ajustes
anteriores.

Reestimando:

- ETS (126 ajustes): cambian AAM y AAdM, que son ahora otro modelo: mejoran 9 (AAdM de `USgdp`
  +94.9, de `OECDgdp` +76.6, AAM de `OECDgdp` +34.6, de `USgdp` +20.1, AAdM de `ch4` +17.8) y empeoran
  2 (AAdM de `airpas` −5.7, de `sales` −0.06). Los modelos sin cambios en la función objetivo se
  mueven solo por el camino del optimizador (redondeos): MNA de `airpas` −27.5 y otros cuatro por
  debajo de 0.4. La identificación no cambia. El tiempo pasa de 2.3 a 2.9 s.
- TETS de la decisión 10: MNM de `airpas/1000` censurada pasa de −654.9 a −583.5 y MAM de −2062.5 a
  −626.3. MNM de log(sales) baja de 444.55 a 442.22 (antes era otro modelo) y MAM de 447.97 a 445.15
  (misma función objetivo; el optimizador acaba en el otro óptimo local, el de antes de la decisión
  10).
- TETS en `airpas/100` censurada: los modelos de error aditivo con componente M, que antes divergían
  (log-verosimilitud entre −1.7e4 y −4.2e25), dan ahora valores entre −2240 y −1956.

Pendiente: en esa serie los 24 modelos TETS con error M dan NaN, cuando antes daban un valor finito.
La σ inicial de TETS (`evar` en `preProcess`) es la varianza absoluta de las diferencias de la serie
también con error M, donde σ es relativa: aquí σ ≈ 9.5 (un 950 %). Con ella la recursión diverge
en las dos versiones; la antigua llegaba a un nivel de −1.3e269 con verosimilitud finita y el
optimizador salía de ahí; la nueva se desborda a NaN en la primera evaluación. Resuelto en parte en
la decisión 14.

### 13. Una sola estimación para ETS y TETS (hecho)

`ETSclass::estim` y `TETSclass::estim` eran casi copias. Las dos llaman ahora a `estimETS` (en
`src/ETSmodel.h`), que optimiza desde `m.p0`, calcula los criterios de información, escribe el
mensaje de convergencia y guarda los resultados en el modelo. Cada una le pasa su objetivo, su
gradiente y cómo se obtiene la log-verosimilitud en el óptimo:

- ETS: σ² = exp(`loge2`)/n y −0.5·(n·log(σ²·n) + 2·`logr`), como Hyndman et al. (2008).
- TETS: σ² = exp(2·p(último)) y −n·objetivo.

Se quitó el bloque de reintentos desactivado con `if (false)`. Como no se ejecutaba, también
sobraban la copia del modelo `best` (una copia completa en cada estimación), `maxGrad`, `nAttempts`
y la copia y restauración de `p0user`. Se mantiene el bloque, también desactivado, que compara el
gradiente exacto con el numérico ("do not remove!!").

Los resultados no cambian: las 180 salidas de la prueba completa son idénticas bit a bit y la
identificación de ETS y de TETS no cambia.

### 14. σ inicial de TETS con error multiplicativo (hecho)

La σ inicial de TETS (último elemento de `p0`, en logaritmo) es la desviación típica absoluta de las
diferencias estacionales de la serie (`evar` en `preProcess`), y la identificación la reutiliza para
todos los modelos. Con error M, σ es relativa al nivel, así que el punto inicial quedaba muy lejos:
muchos ajustes no llegaban a optimizarse (salían en centésimas de segundo con log-verosimilitudes
absurdas o NaN) y otros necesitaban cientos de iteraciones (MAA de `ipi` censurada abajo: 727
iteraciones y 6.8 s, empezando con objetivo 165.8 para acabar en 2.57).

Ahora, con error M, `TETSclass::estim` evalúa `llikETS` en los parámetros iniciales (sin σ) y toma
como σ inicial la desviación típica de esas innovaciones relativas, √(exp(`loge2`)/n), con n las
observaciones no ausentes. Con error A no cambia nada. Si el usuario da σ en `p0`, se respeta: la
marca `userSigma` de `TETSmodel` se fija en `preProcess` y se copia en `ident`.

Prueba (30 modelos × `sales`, `ipi`, `airpas`, `gdp` × censura abajo en el cuantil 15, o abajo y
arriba en el 90; 240 ajustes y 8 identificaciones):

- Error M (120 ajustes): los NaN pasan de 31 a 0; mejoran 66 ajustes, muchos en miles de puntos de
  log-verosimilitud, y empeoran 13. De estos, 7 no llegaban a optimizarse antes ni ahora (censura
  abajo y arriba: MAA y MAM de `ipi` y `airpas`, MMM de `ipi` y MAdN de `gdp`; censura abajo: MAM de
  `ipi`). Los otros 6 son empeoramientos reales: con censura abajo, MAA de `ipi` (−1469.8, ahora no
  se optimiza), MNA de `sales` (−107.7), MAdA de `ipi` (−1.3) y MAdA de `sales` (−0.03); con censura
  abajo y arriba, MNA de `airpas` (−13.1) y MAdA de `airpas` (−0.26).
- Error A: ningún ajuste cambia. Sigue el NaN de AMN de `ipi` censurada abajo y arriba.
- Identificación: cambia el modelo elegido en 6 de las 8, siempre a uno con error M y mayor
  log-verosimilitud (por ejemplo, `airpas` censurada abajo: ANA −4647.7 → MNM −4379.8).
- Tiempo: de 174 a 218 s en total, porque los modelos M ahora sí se estiman.
- Caso pendiente de la decisión 12 (`airpas/100` censurada en su cuantil 15): ninguno de los 15
  modelos con error M da NaN; 10 dan valores entre −2191 y −1850, y MAA, MAM, MMA, MMM y MMdA siguen
  sin optimizarse (entre −1.5e5 y −4.2e9).

Se probó también arrancar TETS desde el óptimo ETS del mismo modelo (si mejoraba el objetivo TETS
en el punto inicial) y se descartó: frente a la versión adoptada, mejoraba 65 ajustes, empeoraba 48
y el tiempo subía a 297 s.

Pendiente: estos ajustes fallidos, y la velocidad. El coste viene del número de iteraciones, del
gradiente numérico (n.º de parámetros + 1 evaluaciones por gradiente) y de que cada evaluación
cuesta unas 2.3 veces lo de ETS. Opciones sin probar: calcular una sola vez en `llikTETS` y
`oneStep` las funciones normales que comparten, un gradiente analítico y estimar en paralelo los
modelos de la identificación.

### 15. ETS y TETS con series cortas, como `forecast::ets` (hecho)

Con datos estacionales y entre s + 2 (el mínimo que exige R) y 2s − 1 observaciones (14 a 23 en
mensuales), ETS fallaba con "Col::rows(): indices out of bounds": la rama de series cortas de
`initPar` calcula los estados iniciales con dos ciclos completos (`y.rows(s, 2s − 1)`). Fallaba
la llamada entera, también la identificación, aunque los modelos sin estacionalidad se podían
estimar. Pasaba igual cuando los ausentes iniciales dejaban menos de 2s observaciones.

Se adopta lo que hace el paquete `forecast` (versión 9.0.2):

- Estados iniciales (`initStatesShort`, en `src/ETSmodel.h`), como `forecast::initstate` con
  menos de tres ciclos: regresión de y sobre una tendencia lineal y el primer armónico (sin el
  seno si s = 2); los estados estacionales son las desviaciones del primer ciclo respecto a la
  recta (cocientes, con mínimo 0.01, si es multiplicativa), y el nivel y la pendiente salen de la
  recta. Los ausentes no entran en la regresión y dan estados estacionales neutros. Solo se usa
  con s > 1 y menos de 2s observaciones, que es donde fallaba; con 2s o más no cambia nada. No se
  copia la normalización de `forecast` de los factores multiplicativos (los divide por su suma, de
  modo que suman 1 y no s).
- Número de parámetros (`etsNpars`), como `forecast::ets`: 2 (α y nivel), +2 con tendencia (β y
  pendiente), +1 si es amortiguada (φ), +s con estacionalidad (γ y s − 1 estados); se suman las
  variables exógenas y, con el modelo dado por el usuario, los términos ARMA.
- Identificación (`enoughDataModels`, en `ETSclass::ident` y `TETSclass::ident`): se descartan los
  modelos con n ≤ n.º de parámetros + 4, con n las observaciones no ausentes (`etsNobs`). Si no queda
  ninguno, se prueban los mismos sin estacionalidad y después sin tendencia, como `forecast`,
  que en ese caso cae a `HoltWinters`. Por ejemplo, con `model = "??A"` y 15 datos mensuales se
  elige ANN.
- Modelo dado por el usuario con n ≤ n.º de parámetros + 4: error "Not enough data to estimate
  model ...", porque UComp no tiene la alternativa de `HoltWinters`. Como en los demás errores de
  `preProcess`, el texto se escribe con `Rprintf` y el `stop()` de R lleva un mensaje vacío.

No cambia el mínimo que exige R (`length(y) ≥ máx(8, s + 2)`, contando los ausentes), así que,
a diferencia de `forecast`, sigue sin haber modelos con menos datos.

Con 14 a 23 datos mensuales de `airpas`, la identificación elige ahora modelos sin estacionalidad
y coincide con `forecast::ets`: con 14 datos, MNN (−84.474; `forecast`, M,N,N −84.475); con 18,
ANN (−111.033 en los dos); con 23, MNN (−147.817; `forecast` −147.818). Con 21 y 23 datos se
estiman los modelos estacionales que pasan la regla (ANA, MNM, MAM, AAA y MAdM con 23); MAdM con
21 da el error de datos insuficientes. TETS con 20 datos censurados identifica y estima.

Series de longitud normal: los 44 ajustes de `dev/optim/bench_ets.R` y los 248 de la prueba TETS
de la decisión 14 son idénticos.

### 16. Dos errores de la interpolación de ETS (hecho; `interpolate` se eliminó en la decisión 17)

Con ausentes iniciales que dejan menos de 2s observaciones (13 ausentes en 36 datos mensuales),
ETS ya no fallaba tras la decisión 15, pero la identificación automática daba NaN. Había dos
errores, anteriores a la versión 7:

- `interpolate` hacía la estimación hacia atrás con `error + inputModel.model[0] + seasonal`, que
  toma como tendencia la letra del error del modelo identificado (MMM en lugar de MNM, por
  ejemplo). Ahora usa `inputModel.trend`.
- En la rama de series cortas de `initPar`, los estados no finitos (por ausentes) se ponían a 0
  con estacionalidad multiplicativa y a 1 con aditiva, al revés de lo neutro; un factor
  estacional 0 daba NaN. Ahora son 1 y 0.

Ese caso identifica ahora ANN (−153.9). Con el modelo ANN fijado, la interpolación del principio
pasa de valores que crecen como una exponencial (36 … 945) a un valor plano (749).

Prueba con `airpas[1:120]` y ausentes al principio (1, 6, 12, 13 y 24), en medio (1, 6 y 13),
al final (6) y mezclados, en automático, MAM y ANA (30 ajustes): el modelo identificado no cambia
en ningún caso. Las log-verosimilitudes no sirven para comparar, porque ETS estima con los valores
interpolados como si fueran datos y estos cambian. Como medida se usa el error cuadrático medio del
ajuste en los huecos frente a los valores reales (algunos ajustes automáticos coinciden con el de
ANA o MAM y cuentan dos veces): mejora en 23 casos, sobre
todo con ausentes al principio (24 ausentes: MAM 89.8 → 54.5, ANA 125.6 → 110.2; 6 ausentes: MAM
71.9 → 48.0), y empeora en 4 (12 ausentes: MAM 45.8 → 71.3, ANA 116.2 → 125.3; 13 ausentes: MAM
54.1 → 54.5). Los ausentes al final no cambian.

Series sin ausentes: los 44 ajustes de `dev/optim/bench_ets.R` y los 248 de la prueba TETS son
idénticos.

### 17. ETS y TETS estiman con los ausentes, como `forecast::ets` (hecho)

Antes, `preProcess` rellenaba los ausentes con `interpolate` (ajustes ETS hacia delante y hacia
atrás) y se estimaba con los valores interpolados como si fueran datos, aunque los criterios de
información usaban n sin ellos. Además, con más del 40 % de ausentes daba error.

Ahora se hace como `forecast::ets`:

- Los ausentes se quedan como NaN. En la recursión aportan cero a la verosimilitud y el estado se
  propaga sin corrección (`llikETS`, el gradiente exacto, `components` y `llikTETS`). En
  `llikETS`, log|r| (error multiplicativo) se suma solo en las observaciones y se divide por su
  número, no por la longitud de la serie; la hessiana de `covPar` también se escala por el número de
  observaciones.
- Gradiente exacto (modelos lineales): en los ausentes se propagan las derivadas de los estados
  (`dx`, con ∂F/∂φ en los amortiguados). La derivada del error respecto a los estados iniciales
  se acumulaba multiplicando `de_x` por la derecha por F − g·w, que solo es correcto si todas las
  matrices de transición son iguales; con ausentes (F en los huecos) se lleva ahora el producto D
  de las matrices hasta t y se usa −w·D. Sin ausentes se mantiene el cálculo anterior. Comprobado
  frente al gradiente numérico con 6 ausentes al principio (ANA) y en medio (AAdA): coinciden en
  5–6 cifras, como sin ausentes.
- Estados iniciales: se calculan con los ausentes rellenos por `naInterp` (solo para eso; `y` se
  restaura antes de evaluar la verosimilitud), que imita `forecast::na.interp`: interpolación lineal
  (constante antes de la primera observación y después de la última) en series no estacionales o
  con 2s observaciones o menos; si no, regresión con armónicos de Fourier (mín(s/2, 5)) y un
  polinomio de grado n/10 (entre 1 y 6), y vuelta a la lineal si los valores se salen del rango
  de los datos en más de la mitad del rango. Es la primera etapa de `na.interp`; se omite su paso
  final con MSTL robusto. La regresión de las variables exógenas iniciales usa también la serie
  rellena.
- Sin límite de porcentaje de ausentes. Basta con las observaciones que exige la decisión 15: más
  de n.º de parámetros + 4 para el modelo dado o, al identificar, para el modelo sin tendencia ni
  estacionalidad (si no, "Not enough data to estimate any model").
- Se eliminan `ETSclass::interpolate` (y con ella los cambios de la decisión 16 en esa función; el
  de los estados no finitos de `initPar` se mantiene) y, en `preProcess` de TETS, la corrección de
  la censura de los valores interpolados, que además no tenía efecto: modificaba `input.m` después
  de copiarlo en el modelo.

A diferencia de `forecast`, la verosimilitud cuenta solo las observaciones. La log-verosimilitud que
da `forecast` con ausentes no es la de sus residuos: con `airpas[1:120]` y 6 ausentes en medio,
MAM da −773.2 y recalculada con sus residuos y ajustes (n observaciones y log|r| solo en ellas)
−734.3; ANA, −831.9 y −790.3. Sin ausentes coinciden. Es decir, `forecast` cuenta los ausentes en
n o en log|r|, el error que se corrigió aquí en `llikETS`.

Prueba con los 30 casos de la decisión 16 (ahora las log-verosimilitudes de UComp y de `forecast`,
recalculada, son comparables: mismos datos, mismas observaciones):

- Frente a `forecast` con el modelo fijado (20 ajustes): UComp es mejor en 19 (de 1.4 a 22.0 puntos;
  con MAM `forecast` elige a menudo MAdM) y peor en 1 (ANA con 24 ausentes al principio, −2.6).
- Con 24 ausentes al principio, MAM da lo mismo que ajustar solo las observaciones 25–120
  (−614.394, con las mismas predicciones): los estados iniciales se propagan sin error por el hueco
  y el óptimo es el mismo. ANA da −655.5 frente a −650.7; `forecast`, recalculada, −652.9.
- La identificación automática cambia en 5 de 10 casos (12, 13 y 24 ausentes al principio, 13 en
  medio y mezclados), de ANA o AAA a MAM.
- El ajuste en los huecos (columna `Fit` de los componentes) es ahora la predicción del modelo
  sin datos, no una interpolación. Al principio de la serie sale de los estados iniciales hacia
  delante y puede ser malo: con ANA y 24 ausentes iniciales, el error cuadrático medio frente a los
  valores reales pasa de 110.2 a 281.2; con MAM, de 54.5 a 43.6.
- Ya se estima con un 50 % (MAM), un 88 % (ANN) o un 92 % (MNN) de ausentes iniciales en 120 datos;
  antes, error por pasar del 40 %. Con 13 ausentes en 36 datos mensuales se identifica MNN.
- Funcionan con ausentes el *bootstrap*, la identificación ARMA, las variables exógenas, la tabla
  de validación y TETS.

Series sin ausentes: los 44 ajustes de `dev/optim/bench_ets.R` y los 248 de la prueba TETS son
idénticos.

### 18. Errores de ETS y TETS como mensaje de `stop()` (hecho)

Los errores que detecta `preProcess` en C++ se escribían en la consola con `Rprintf("ERROR: ...")`
y R paraba con `stop()` sin mensaje, así que `tryCatch` y `conditionMessage()` no veían el motivo y
el texto salía aunque se capturase el error. Ahora:

- `addError` (en `src/ETSmodel.h`) acumula los mensajes, uno por línea, en el campo `errorText`
  de `ETSmodel`, y marca `errorExit`. Lo usan `preProcess` de ETS y de TETS, `checkLimits` y
  `modelDivide`. No se imprime nada.
- `ETSc` y `TETSc` devuelven `errorExit` y `errorText`, y `ETSestim`, `ETSvalidate`,
  `ETScomponents`, `TETSestim`, `TETSvalidate` y `TETScomponents` paran con
  `stop(errorText, call. = FALSE)`. Las funciones de componentes no comprobaban el error.
- Con error ya no se sigue preparando el modelo: `setModel` no llama a `initEtsMatrices` ni a
  `initPar`, `preProcess` de TETS no calcula la σ inicial y la comparación `Ymax <= Ymin` solo se
  hace si tienen el mismo tamaño. Antes, con variables exógenas más cortas que la serie o con un
  `Ymin` de otro tamaño, tras el mensaje salía una excepción de Armadillo.

UC no cambia: sus errores se siguen imprimiendo con `Rprintf`.

Probado con todos los mensajes de `preProcess` de ETS y TETS (serie no positiva con error M, `p0`
y límites erróneos, nombre de modelo inválido, datos insuficientes, exógenas cortas, `Ymin` y
`Ymax` erróneos, varios errores a la vez), a través de la estimación, los componentes y la
validación: cada uno llega a `conditionMessage()` y la consola queda vacía. Los 44 ajustes de
`dev/optim/bench_ets.R` y los 248 de la prueba TETS son idénticos.

### 19. Pendiente inicial de ETS en modelos sin estacionalidad (hecho)

En `initPar`, con al menos 10 datos, los estados iniciales salen de una regresión sobre las 10
primeras observaciones, pero sin estacionalidad (`m.s < 2`, que en `setModel` incluye todos los
modelos con estacionalidad N, sea cual sea la frecuencia de la serie) el nivel y la pendiente se
toman de las dos primeras observaciones. Ahí la pendiente estaba mal escrita, desde antes de la
versión 7:

- Tendencia M: `1 + y1/y0`, casi 2 (un crecimiento del 100 %). Ahora `y1/y0`, como en las otras
  ramas de `initPar` (`1 + (y1 − y0)/y0`).
- Tendencia A: `y1 − y0/(i1 − i0)` por la precedencia de operadores. Ahora `(y1 − y0)/(i1 − i0)`.
  Como desde la decisión 17 la serie se rellena antes de calcular los estados, las dos primeras
  observaciones son consecutivas y el resultado no cambia. Con tendencia M se usa
  `(y1/y0)^(1/(i1 − i0))`, que también da `y1/y0`.

Cambian solo los modelos con tendencia M y sin estacionalidad (AMN, AMdN, MMN, MMdN):

- Series anuales (7 del paquete agregadas a años y `Nile`, `lynx`, `airmiles`, `LakeHuron`,
  `WWWusage` y `uspop`; 10 modelos y la identificación, 143 ajustes): cambian 9 en más de 0.01.
  Mejoran 3 (AMN de `airmiles` +5.3, de `uspop` +1.6, de `ipi` +1.0) y empeoran 6 (MMN de
  `airmiles` −1.9, de `USgdp` −0.3, MMdN de `uspop` −0.3 y tres por debajo de 0.03). La
  identificación no cambia.
- Series del paquete en su frecuencia y en logaritmos (10 modelos, 140 ajustes): mejoran 4
  (MMdN de log(sales) +1.9, AMdN de `ipi` +0.6, AMN de log(sales) +0.6) y empeoran 12. Los
  grandes son los cuatro modelos de `ch4` y de log(`ch4`), entre −180 y −287: con la pendiente
  antigua llegaban a la esquina α → 1, β → α (−1386 en `ch4`); con la nueva se quedan en el
  óptimo local de β pequeño, el mismo que da AAN (−1567). `forecast::ets` llega con AAN a esa
  esquina (−1387) y UComp no, así que el óptimo local ya existía; la pendiente antigua lo evitaba
  por casualidad. El resto empeora menos de 1.3.
- TETS (prueba de la decisión 14): cambian 18 de los 248 ajustes. Mejoran 13: 7 que antes no se
  optimizaban o daban −∞ (con censura abajo y arriba, AMN de `airpas`, `gdp`, `ipi` y `sales` y
  AMdN de `gdp`, `ipi` y `sales`; antes entre −9.7e8 y −∞, ahora entre −4508.6 y −243.1) y otros
  6 entre +0.02 y +59.8 (AMN de `sales` censurada abajo +59.8, AMdN +49.9, AMN de `airpas` +42.3). Empeoran 5: AMdN de `airpas` censurada abajo (−153.0), MMdN de `gdp` censurada abajo y
  arriba (−75.2), AMdN de `airpas` censurada abajo y arriba (−24.3), MMdN de `airpas` censurada
  abajo y arriba (−2.4) y AMdN de `gdp` censurada abajo (−1.3). La identificación no cambia.
- Los 44 ajustes de `dev/optim/bench_ets.R` son idénticos (no incluyen estos modelos fijados).

Pendiente: el óptimo local de `ch4` (AAN, AMN, MMN y amortiguados), que `forecast` evita.

### 20. UC con pocos datos seguidos: mensaje de error claro (hecho)

UC empieza a estimar en el primer tramo de 2·(n.º de periodos) + 3 observaciones seguidas sin
ausentes (`findFirst`, en `src/BSMmodel.h`): 15 en series mensuales, 5 en anuales. Si no había
ninguno (por ejemplo, 106 ausentes iniciales en 120 datos mensuales, o ausentes alternos), fallaba
con "min(): object has no elements". Ahora `UCsetup` lo comprueba en R y para con "Not enough
consecutive data to estimate model: at least 15 observations in a row without missing values are
needed!!". Rechaza los mismos casos que fallaban antes; el C++ de UC no cambia.

Se probó también que el mínimo de R (`length(y) ≥ máx(8, s + 2)`, en `ETSsetup` y `UCsetup`)
contase solo los datos no ausentes y se descartó: rechazaba casos que funcionan, como ETS y TETS
con un 88–94 % de ausentes iniciales en 120 datos mensuales (decisión 17) y UC anual con 5 a 7
datos. En ETS y TETS el C++ ya cuenta las observaciones, como `forecast` (decisión 15).

### 21. Nuevas medidas de `Accuracy` (hecho)

`Accuracy` (en `R/tools.R`) pasa a ser `Accuracy(py, y, stdpy = NULL, pval = 95, s = frequency(y),
collectFun = mean)`. Con errores e = predicción − real:

- Siempre: Bias (media de e), MAE, Bias+MAE (|Bias| + MAE), RMSE y, si `y` es más larga que el
  horizonte, MASE (igual que antes: MAE entre el MAE dentro de la muestra del ingenuo estacional)
  y RMSSE (RMSE entre el RMSE dentro de la muestra del ingenuo estacional).
- Solo si se da `stdpy` (desviaciones típicas de las predicciones, mismas dimensiones que `py`):
  intervalos gaussianos `py` ± z·`stdpy` al `pval` % (α = 1 − `pval`/100) y con ellos Coverage
  (% de valores reales dentro), Range (anchura media), MIS (*mean interval score* de Gneiting y
  Raftery, sin escalar) y Pinball_lower y Pinball_upper (pérdida *pinball* de los límites como
  cuantiles α/2 y 1 − α/2).

Se quitan MPE, PRMSE, MAPE, sMAPE, RelMAE y Theil's U. Como antes, cada medida se calcula por serie
y se agrega con `collectFun`. `stdpy` se recorta por fechas igual que `py` y se comprueba que tenga
sus dimensiones; `pval` debe estar entre 0 y 100. Al pasar `s` del tercer al quinto lugar, las
llamadas con `s` por posición (`Accuracy(py, y, 12)`) dejan de funcionar; el ejemplo de la
documentación usa ahora `s = 12`.

Comprobado frente al cálculo a mano con ETS en `airpas` (diferencia máxima 7e-14), con `pval` 95 y
80, con varias series (array h × métodos × series) y con un método sin `stdpy` (columnas NA).

### 22. Se eliminan `arma2tsi`, `armaFilter`, `roots`, `zplane`, `dif` y `acft` (hecho)

Eran herramientas exportadas de `R/tools.R` que ninguna función del paquete usaba: solo se
llamaban entre ellas (`dif` y `arma2tsi` usaban `armaFilter`; `zplane` y `acft`, `roots`; `acft`,
`arma2tsi`). Se borran sus definiciones, sus `.Rd` y su `export` (regenerados) y las referencias
en los `@seealso` de las demás herramientas. Los `roots` del C++ (`src/ARMAmodel.h`,
`src/BSMmodel.h`) son `arma::roots` de Armadillo y no cambian.

Con `zplane` se va el único uso de `ggforce` (`geom_circle` para el círculo unidad), así que se
quita de `Imports` en `DESCRIPTION` y del `@import` de `R/UComp-package.R` (y, al regenerar, del
`NAMESPACE`).

### 23. Sin mensaje de bienvenida (hecho)

Se borra `R/onAttach.R`: su `.onAttach` solo escribía, en sesiones interactivas, la versión, la
descripción del paquete y los datos del autor al hacer `library(UComp)`. Nada más la usaba y
`DESCRIPTION` no tiene campo `Collate`, así que no hay que cambiar nada más. La versión se consulta
con `packageVersion("UComp")`.

### 24. Series muy cortas: sin mínimo en R y Holt-Winters en ETS, como `forecast::ets` (hecho)

`ETSsetup` y `UCsetup` exigían `length(y) ≥ máx(8, s + 2)`. En el experimento de `tcomp` fallaban
por eso las 15 series anuales con 7 datos de entrenamiento (Y50–Y57, Y79–Y85), con ETS y con UC,
aunque los dos modelos se podían estimar. Se quitan las dos comprobaciones (TETS usa la de
`ETSsetup`) y quedan las del C++ y la de datos seguidos de UC (decisión 20):

- ETS y TETS (`preProcess`): si s > 1 y la serie tiene s datos o menos (contando los ausentes), se
  quita la estacionalidad (s = 0 y la última letra del modelo pasa a N), como `forecast::ets`.
- UC: con menos de 2·(n.º de periodos) + 3 datos seguidos sigue el error de la decisión 20 (5 en
  anuales, 15 en mensuales).

Cuando no hay datos suficientes para ETS (n ≤ n.º de parámetros + 4, decisión 15: el modelo dado
por el usuario o, al identificar, ANN), ETS estima un Holt-Winters en lugar de dar el error, como
hace `forecast::ets` con `HoltWintersZZ`. Está en el C++ (`ETSclass::estimHW`, `hwFit` y
`hwStates`, en `src/ETSmodel.h`): `preProcess` marca `holtWinters` y guarda el motivo en
`shortText`; `ETSc` y `ETS` llaman a `estimHW` en lugar de a la identificación y la estimación.

- Modelo, como `forecast`: con estacionalidad pedida (A o M), Holt-Winters estacional con tendencia
  (A, o M si se pidió M) y, si no hay 2s datos, se sigue con lo siguiente; con tendencia pedida (A,
  Ad, M o Md), Holt sin amortiguar; con tendencia N, alisado exponencial simple; con tendencia `?`,
  Holt o alisado simple, el de menor suma de cuadrados (`forecast` compara la media de los
  residuos al cuadrado, que con el mismo número de residuos es lo mismo). La validación indica si
  no se pudo estimar la estacionalidad o la tendencia, o si se quitó el amortiguamiento.
- Diferencia con `forecast`: con estacionalidad pedida y tendencia N, UComp no añade tendencia
  (`forecast` la añade siempre).
- Es un modelo ETS de error aditivo con los estados iniciales fijos, así que se guarda como tal
  (AAN, ANN, AMN, AAA, ANM, AAM…; el error pedido se ignora) y la predicción, los intervalos, los
  componentes, el *bootstrap* y los gráficos son los de ETS. Estados iniciales como
  `HoltWintersZZ`, con los ausentes rellenos por `naInterp`: nivel y1 y pendiente y2 − y1 (y2/y1
  si es multiplicativa); con estacionalidad, nivel la media del primer ciclo, pendiente el cambio
  hasta la media del segundo por periodo (su raíz s-ésima del cociente si es multiplicativa) y
  estados estacionales el primer ciclo menos (o entre) el nivel.
- Parámetros: α, β y γ por mínimos cuadrados (la verosimilitud de ETS con error aditivo) con
  `quasiNewtonETS`, gradiente numérico y el mejor de una rejilla de 30 puntos iniciales. Se usan
  los límites de UComp (decisión 3), no los de `forecast` (α, β* y γ en [0, 1], con β = α·β*); en
  particular γ ≤ 1 − α. La varianza de las predicciones usa el β de ETS (`forecast` usa β*, que no
  es coherente con su propio modelo).
- No hay errores típicos ni criterios de información (NaN en la tabla de validación), y el
  mensaje de estimación dice "Holt-Winters (too few data for ETS)".
- Con variables exógenas o términos ARMA se mantiene el error "Not enough data …", y también en
  TETS, que no tiene una alternativa con censura.
- Serie sin ningún dato: error "Not enough data to estimate any model!!!" (antes, excepción de
  Armadillo en la varianza de la serie).

Comprobaciones:

- Frente a `forecast::ets` (7 series del paquete en años y en su frecuencia, de 1 a 6 datos y
  varios modelos, 105 casos): el mismo modelo en 102 y predicciones iguales salvo redondeo
  (diferencia relativa mediana 9e-10 con alisado simple y 5e-8 con Holt). Las diferencias están en
  n = 2 (suma de cuadrados plana o empates) y en Holt con 4 o 5 datos de `gdp`, `sales` y `ch4`,
  donde `forecast` se queda en α = 0 y UComp llega a una suma de cuadrados menor (111.4 frente a
  174.4, 4160 frente a 7594 y 2742 frente a 6554).
- Las 15 series de `tcomp`: con 7 datos ya no se usa Holt-Winters; ETS estima por máxima
  verosimilitud (ANN o MNN, el mismo modelo que `forecast` en 11) y UC estima llt. En Y51, Y52 e
  Y85 UC extrapola la pendiente y da predicciones negativas.
- Los 44 ajustes de `dev/optim/bench_ets.R` y los 82 de la prueba de regresión son idénticos,
  salvo los 7 casos con 7 datos anuales de esta última, que antes daban error en R.

### 25. PACF de `ident` con un solo coeficiente (hecho)

En `ident` (`R/tools.R`), el bucle de la PACF era `for (i in 1:(nCoef - 1))`, que con
`nCoef = 1` recorre `1:0` (i = 1 y 0): la PACF quedaba de longitud 2 y la tabla salía con dos
filas, la segunda repetida, y SPACF `NA` en las dos. Ahora es `for (i in seq_len(nCoef - 1))`.
Pasaba con `ident(y, nCoef = 1)` en series anuales y en `tests` de series de menos de 8 datos
(`min(25, n / 4)` da 1). Lo encontró la traducción a Python; MATLAB y Python ya daban una fila
con SPACF igual a SACF.

Con los 40 primeros datos de log(`airpas`), `ident(x, nCoef = 1, runFromTests = TRUE)` da una
fila con SACF y SPACF 0.773 (antes, SPACF `NA`). Se añadieron dos casos a `tools_diag` de
`reference/make_reference.R` (`ident_one` y `tests_short`, `tests` de 7 datos anuales); el resto
de las referencias de `tools` no cambia.
