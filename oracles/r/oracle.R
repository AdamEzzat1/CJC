# R teacher oracle (dplyr / stringr areas). Usage: Rscript oracles/r/oracle.R CASE.json
# Prints one cjc-oracle-result/1 JSON object on stdout. See oracles/README.md.
# R is a teacher for NA handling, grouping and strings only. Its silent vector recycling
# and loose NA/NaN coercion are weaknesses CJC must not copy: where R recycles, CJC errors.
suppressPackageStartupMessages({
  library(jsonlite)
  library(dplyr)
  library(stringr)
})

args <- commandArgs(trailingOnly = TRUE)
case <- fromJSON(args[1], simplifyVector = FALSE)

hex_to_f64 <- function(h) {
  # 16 hex digits, big-endian text -> little-endian raw bytes -> double
  bytes <- as.raw(strtoi(substring(h, seq(1, 15, 2), seq(2, 16, 2)), 16L))
  readBin(rev(bytes), "double", size = 8, endian = "little")
}
f64_to_hex <- function(x) {
  paste(rev(as.character(writeBin(as.double(x), raw(), size = 8, endian = "little"))), collapse = "")
}

versions <- list(R = paste(R.version$major, R.version$minor, sep = "."),
                 dplyr = as.character(packageVersion("dplyr")),
                 stringr = as.character(packageVersion("stringr")),
                 jsonlite = as.character(packageVersion("jsonlite")))

emit <- function(status, message = "", outputs = setNames(list(), character(0))) {
  out <- list(schema = "cjc-oracle-result/1", case = case$id, teacher = "r",
              versions = versions, status = status, message = message, outputs = outputs)
  cat(toJSON(out, auto_unbox = TRUE, null = "null", digits = NA), "\n")
}

decode_f64 <- function(inp) {
  # bits for f64; missing values come as "values" with nulls (data.na area)
  if (!is.null(inp$bits)) return(vapply(inp$bits, function(h) hex_to_f64(h), 0.0))
  vapply(inp$values, function(v) if (is.null(v)) NA_real_ else as.numeric(v), 0.0)
}

res <- tryCatch({
  op <- case$op
  if (op == "mean_skipna") {
    x <- decode_f64(case$inputs$x)
    y <- tibble(x = x) %>% summarise(m = mean(x, na.rm = TRUE)) %>% pull(m)
    emit("ok", "dplyr summarise(mean(x, na.rm = TRUE))",
         list(y = list(dtype = "f64", shape = list(), bits = list(f64_to_hex(y)))))
  } else if (op == "str_len") {
    s <- unlist(case$inputs$s$values)
    y <- str_length(s)
    emit("ok", "stringr::str_length: Unicode code points as stored (no normalisation)",
         list(y = list(dtype = "i64", shape = case$inputs$s$shape, values = as.list(as.integer(y)))))
  } else if (op == "sum") {
    x <- decode_f64(case$inputs$x)
    emit("ok", "base sum (long double accumulator on x86)",
         list(y = list(dtype = "f64", shape = list(), bits = list(f64_to_hex(sum(x))))))
  } else {
    emit("unsupported", paste("op", op))
  }
}, error = function(e) emit("error", conditionMessage(e)))
