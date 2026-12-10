# Compares ETS/TETS benchmark results (saved by bench_ets.R) against a reference.
# Usage (from the package root):
#   Rscript dev/optim/compare_ets.R dev/optim/ets_v6.rds new1.rds [new2.rds ...]
# Prints the log-likelihood of every fit where some run differs from the
# reference by more than 0.01, and per run: fits better / worse than the
# reference, total log-likelihood difference, fits choosing another model,
# and total time.
files <- commandArgs(TRUE)
runs <- lapply(files, readRDS)
labels <- tools::file_path_sans_ext(basename(files))
fits <- names(runs[[1]])
llik <- function(r, k) if (is.null(r[[k]]$criteria)) NA else r[[k]]$criteria[1]
tab <- data.frame(fit = fits)
for (i in seq_along(runs))
  tab[[labels[i]]] <- round(sapply(fits, function(k) llik(runs[[i]], k)), 2)
rownames(tab) <- NULL
ref <- tab[[2]]
dif <- as.matrix(tab[, -(1:2), drop = FALSE]) - ref
show <- apply(abs(dif), 1, max, na.rm = TRUE) > 0.01
print(tab[show, ], right = FALSE)
cat("\nFits equal to", labels[1], "in every run:", sum(!show), "/", length(fits), "\n\n")
for (i in seq_along(runs)[-1]) {
  d <- tab[[labels[i]]] - ref
  other <- sum(sapply(fits, function(k) !identical(runs[[i]][[k]]$model, runs[[1]][[k]]$model)))
  time <- sum(sapply(runs[[i]], function(r) r$time))
  cat(sprintf("%-28s better %2d  worse %2d  total diff %9.1f  other model %2d  time %6.1f s\n",
              labels[i], sum(d > 0.01, na.rm = TRUE), sum(d < -0.01, na.rm = TRUE),
              sum(d, na.rm = TRUE), other, time))
}
