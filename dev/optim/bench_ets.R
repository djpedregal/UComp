# ETS/TETS benchmark: fits a fixed set of models and saves the results.
# Usage (from the package root): Rscript dev/optim/bench_ets.R . out.rds
# Compare runs with compare_ets.R.
args <- commandArgs(TRUE)
suppressMessages(devtools::load_all(args[1], quiet = TRUE))
dsets <- c("airpas", "USgdp", "OECDgdp", "gdp", "ipi", "sales", "ch4")
series <- lapply(setNames(dsets, dsets), function(d) get(d))
series$logairpas <- log(series$airpas)
grab <- function(f) {
  t0 <- proc.time()[3]
  m <- tryCatch(f(), error = function(e) conditionMessage(e))
  el <- proc.time()[3] - t0
  if (is.character(m)) return(list(error = m, time = el))
  list(model = m$model, p = m$p, criteria = m$criteria, yFor = as.numeric(m$yFor),
       time = el)
}
res <- list()
for (nm in names(series)) {
  y <- series[[nm]]
  res[[paste0("ETS_auto_", nm)]] <- grab(function() ETS(y))
  for (mod in c("AAdA", "MAM", "ANN"))
    res[[paste0("ETS_", mod, "_", nm)]] <- grab(function() ETS(y, model = mod))
}
for (nm in c("sales", "ipi", "airpas", "gdp")) {
  y <- series[[nm]]
  lo <- as.numeric(quantile(y, 0.15)); hi <- as.numeric(quantile(y, 0.9))
  res[[paste0("TETS_auto_lo_", nm)]] <- grab(function() TETS(y, Ymin = lo))
  res[[paste0("TETS_auto_lohi_", nm)]] <- grab(function() TETS(y, Ymin = lo, Ymax = hi))
  res[[paste0("TETS_AAA_lo_", nm)]] <- grab(function() TETS(y, model = "AAA", Ymin = lo))
}
saveRDS(res, args[2])
cat("done", length(res), "fits\n")
