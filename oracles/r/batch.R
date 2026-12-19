# R on a batch of fuzz cases: strings, and data-frame chains through dplyr.
# Usage: Rscript batch.R CASES.jsonl. First line: versions; then one line per case.
# Four CJC rules differ from dplyr today and are applied here, so they do not
# hide other differences: groups keep the order of first appearance; an unmatched
# left join fills with NaN, 0 or "" instead of NA; and a filter follows IEEE, so
# NaN != v is true, where dplyr drops the row. The fourth is undecided (T5 in
# journal 0011): a descending sort puts NaN first, where dplyr puts it last.
suppressPackageStartupMessages({ library(jsonlite); library(dplyr); library(stringr) })

from_hex <- function(h) {
  if (length(h) == 0) return(numeric(0))
  h <- as.character(h)
  bytes <- strtoi(substring(rep(h, each = 8), rep(seq(15, 1, -2), length(h)), rep(seq(16, 2, -2), length(h))), 16L)
  readBin(as.raw(bytes), "double", n = length(h), size = 8, endian = "little")
}
to_hex <- function(x) {
  if (length(x) == 0) return(character(0))
  b <- matrix(as.character(writeBin(as.double(x), raw(), size = 8, endian = "little")), nrow = 8)
  apply(b[8:1, , drop = FALSE], 2, paste, collapse = "")
}
frame <- function(cols) {
  out <- lapply(cols, function(c) switch(c$dtype,
    f64 = from_hex(unlist(c$bits)), i64 = as.numeric(unlist(c$values)), str = as.character(unlist(c$values))))
  names(out) <- vapply(cols, function(c) c$name, "")
  as_tibble(out)
}
compare <- list("<" = `<`, "<=" = `<=`, ">" = `>`, ">=" = `>=`, "==" = `==`, "!=" = `!=`,
                "+" = `+`, "-" = `-`, "*" = `*`)

step <- function(d, b, s) {
  switch(s$verb,
    filter = { keep <- compare[[s$op]](d[[s$col]], s$value); d[ifelse(is.na(keep), s$op == "!=", keep), ] },
    arrange = {
      keys <- unlist(lapply(s$keys, function(k) {
        if (!k$desc) return(list(expr(.data[[!!k$col]])))
        list(expr(if (is.numeric(.data[[!!k$col]])) !is.nan(.data[[!!k$col]]) else TRUE), expr(desc(.data[[!!k$col]])))
      }))
      arrange(d, !!!keys)
    },
    distinct = distinct(d, .data[[s$col]], .keep_all = TRUE) %>% select(all_of(names(d))),
    slice_head = slice_head(d, n = s$n),
    slice_tail = slice_tail(d, n = s$n),
    mutate = { d$m <- compare[[s$op]](d[[s$left]], d[[s$right]]); d },
    inner_join = inner_join(d, b, by = "k", relationship = "many-to-many"),
    left_join = left_join(d, b, by = "k", relationship = "many-to-many") %>%
      mutate(w = if_else(is.na(w), NaN, w), z = coalesce(z, 0)),
    semi_join = semi_join(d, b, by = "k"),
    anti_join = anti_join(d, b, by = "k"),
    summarise = {
      key <- d[[s$by]]
      aggs <- lapply(s$aggs, function(a) expr((!!as.name(a$agg))(.data[[!!a$col]])))
      names(aggs) <- paste0("s", seq_along(aggs) - 1)
      d %>% mutate(.g = factor(match(key, unique(key)))) %>% group_by(.g) %>%
        # Named .k first: summarise would show the new column to later aggregates.
        summarise(.k = first(.data[[s$by]]), n = n(), !!!aggs) %>% select(-.g) %>% rename(!!s$by := .k)
    })
}

columns <- function(d) lapply(names(d), function(n) {
  x <- d[[n]]
  if (is.character(x)) list(name = n, dtype = "str", values = as.list(x))
  else list(name = n, dtype = "f64", bits = as.list(to_hex(x)))
})

value <- function(case) {
  a <- case$inputs$a
  if (case$op == "tidy") {
    d <- frame(a); b <- frame(case$inputs$b)
    for (s in case$params$steps) d <- step(d, b, s)
    return(columns(d))
  }
  x <- a$values[[1]]
  y <- if (is.null(case$inputs$b)) NULL else case$inputs$b$values[[1]]
  one <- function(dtype, v) list(dtype = dtype, shape = list(), values = list(v))
  switch(case$op,
    "+" = one("str", str_c(x, y)), "==" = one("bool", x == y), "!=" = one("bool", x != y),
    # CJC's `len` counts bytes (docs/TEACHER-GAPS.md); str_length counts code points.
    str_len = one("i64", as.character(nchar(x, type = "bytes"))))
}

write <- function(x) cat(toJSON(x, auto_unbox = TRUE, digits = NA, null = "null"), "\n", sep = "")
options(warn = -1)
write(list(R = paste(R.version$major, R.version$minor, sep = "."), dplyr = as.character(packageVersion("dplyr")),
           stringr = as.character(packageVersion("stringr")), jsonlite = as.character(packageVersion("jsonlite"))))
con <- file(commandArgs(trailingOnly = TRUE)[1], encoding = "UTF-8")
for (line in readLines(con)) {
  # Cheap test first: parsing every numeric case would take minutes.
  if (!grepl('"op":"tidy"|"a":\\{"dtype":"str"', line)) next
  case <- fromJSON(line, simplifyVector = FALSE)
  write(tryCatch(list(id = case$id, y = value(case)),
                 error = function(e) list(id = case$id, error = conditionMessage(e))))
}
