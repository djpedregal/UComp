# ref_json.R -- reference results of an R package for its ports to other
# languages (MATLAB, Python). Source it from the script that makes the
# references (it needs only jsonlite):
#
#   source("path/to/ref_json.R")
#   fit <- estim(ssoe(nile_ssoe, nile_rw))
#   save_ref(list(p = fit$p, innovations = fit$innovations,
#                 text = capture.output(print(fit))),
#            file.path(ref_dir, "estim_nile.json"))
#
# Every value keeps full precision, its dimensions, names, missing and
# infinite values. Encoding (decoded by read_ref.m and by conftest.py):
#
#   numeric, integer, logical:
#     {"type": "numeric", "class": "double" | "integer" | "logical",
#      "dim": [..], "data": [..],          # column-major, as as.vector()
#      "na": [..], "posinf": [..], "neginf": [..],   # 1-based positions
#      "names": [..], "dimnames": [[..], ..]}        # only when present
#     (missing and infinite entries are written as 0 in "data")
#   character, factor (its labels): {"type": "character", "dim", "data",
#     "na", "names"}  (missing entries written as "")
#   Date:    {"type": "date", "dim", "data": ["YYYY-MM-DD", ..], "na"}
#   POSIXct: {"type": "datetime", "dim",
#             "data": ["YYYY-MM-DDTHH:MM:SS.ffffffZ", ..], "na"}  (UTC)
#   data.frame: {"type": "table", "names": [..], "columns": [encoded, ..]}
#   list (S3 objects too): {"type": "list", "names": [..] or [],
#                           "items": [encoded, ..]}
#   NULL: {"type": "null"}
#
# Other attributes (class, tsp, levels, ...) are dropped: store explicitly
# what the port must reproduce (e.g. time(x) of a ts, class(x)).

ref_encode <- function(x) {
  ub <- jsonlite::unbox
  if (is.null(x)) {
    return(list(type = ub("null")))
  }
  if (is.data.frame(x)) {
    return(list(type = ub("table"), names = as.character(names(x)),
                columns = unname(lapply(as.list(x), ref_encode))))
  }
  if (inherits(x, "Date")) {
    return(.ref_text(x, "date", format(x, "%Y-%m-%d")))
  }
  if (inherits(x, "POSIXt")) {
    return(.ref_text(x, "datetime",
                     format(as.POSIXct(x), "%Y-%m-%dT%H:%M:%OS6Z",
                            tz = "UTC")))
  }
  if (is.factor(x)) {
    return(.ref_text(x, "character", as.character(x)))
  }
  if (is.character(x)) {
    return(.ref_text(x, "character", as.character(x)))
  }
  if (is.numeric(x) || is.logical(x)) {
    v <- as.numeric(x)
    cls <- if (is.logical(x)) "logical" else if (is.integer(x)) "integer"
           else "double"
    out <- list(type = ub("numeric"), class = ub(cls), dim = .ref_dim(x))
    na <- which(is.na(v))
    posinf <- which(v == Inf)
    neginf <- which(v == -Inf)
    v[!is.finite(v)] <- 0
    out$data <- unname(v)
    if (length(na)) out$na <- na
    if (length(posinf)) out$posinf <- posinf
    if (length(neginf)) out$neginf <- neginf
    return(.ref_names(out, x))
  }
  if (is.complex(x)) {
    stop("ref_encode(): complex values are not supported; store Re() and ",
         "Im() separately.", call. = FALSE)
  }
  if (is.list(x)) {
    nm <- names(x)
    return(list(type = ub("list"),
                names = if (is.null(nm)) character(0) else as.character(nm),
                items = unname(lapply(unclass(x), ref_encode))))
  }
  stop("ref_encode(): cannot store an object of class '", class(x)[1],
       "' (functions and environments are not data).", call. = FALSE)
}

.ref_dim <- function(x) {
  d <- dim(x)
  as.integer(if (is.null(d)) length(x) else d)
}

.ref_text <- function(x, type, s) {
  na <- which(is.na(x))
  s <- as.character(s)
  s[na] <- ""
  out <- list(type = jsonlite::unbox(type), dim = .ref_dim(x), data = s)
  if (length(na)) out$na <- na
  .ref_names(out, x)
}

.ref_names <- function(out, x) {
  if (!is.null(names(x))) out$names <- as.character(names(x))
  dn <- dimnames(x)
  if (!is.null(dn)) {
    out$dimnames <- unname(lapply(dn, function(d)
      if (is.null(d)) character(0) else as.character(d)))
  }
  out
}

# Write `x` (usually a named list of results) to the JSON file `file`.
# digits = I(17): 17 significant digits, so every double reads back exactly
# (digits = NA writes only 15).
save_ref <- function(x, file) {
  dir.create(dirname(file), recursive = TRUE, showWarnings = FALSE)
  jsonlite::write_json(ref_encode(x), file, digits = I(17), auto_unbox = FALSE,
                       null = "null", na = "null")
  invisible(file)
}
