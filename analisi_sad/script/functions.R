results_dir <- "analisi_sad/risultati"

load_synthbridge <- function() {
  if (!file.exists("app.R") || !dir.exists("algorithms"))
    stop("La cartella di lavoro deve essere SynthBridge.", call. = FALSE)
  source("tools/_load.R")
}

# Genera righe sintetiche con l'algoritmo definito in config.R
generate_synthetic <- function(data, n_rows, seed, params = list()) {
  spec <- find_algorithm(algorithm)
  cfg <- load_config()
  p <- default_params(spec)
  for (k in names(params)) p[[k]] <- params[[k]]
  run_algorithm_sync(spec, data, p, n_rows = n_rows, seed = seed, cfg = cfg, echo = FALSE)
}

read_dataset <- function(file, target, drop_cols = character(0)) {
  # il separatore (, o ;) si riconosce dalla prima riga
  first <- readLines(file, n = 1, warn = FALSE)
  n_semicolon <- lengths(regmatches(first, gregexpr(";", first)))
  n_comma <- lengths(regmatches(first, gregexpr(",", first)))
  d <- read.csv(file, sep = if (n_semicolon > n_comma) ";" else ",",
                stringsAsFactors = TRUE, check.names = FALSE)
  d <- d[, setdiff(names(d), drop_cols), drop = FALSE]
  d[[target]] <- factor(as.character(d[[target]]))
  d
}

logical_to_factor <- function(d) {
  for (col in names(d)) if (is.logical(d[[col]])) d[[col]] <- factor(as.character(d[[col]]))
  d
}

# Porta le colonne sintetiche agli stessi tipi (e livelli) di quelle reali
match_types <- function(synth, real) {
  to_num <- function(x) if (is.numeric(x)) x else as.numeric(as.character(x))
  for (col in names(real)) {
    r <- real[[col]]
    if (is.factor(r))        synth[[col]] <- factor(as.character(synth[[col]]), levels = levels(r))
    else if (is.logical(r))  synth[[col]] <- as.logical(as.character(synth[[col]]))
    else if (is.integer(r))  synth[[col]] <- as.integer(round(to_num(synth[[col]])))
    else if (is.numeric(r))  synth[[col]] <- to_num(synth[[col]])
  }
  synth[, names(real), drop = FALSE]
}

# Split train/test mantenendo le proporzioni delle classi
stratified_split <- function(d, target, test_size, seed) {
  set.seed(seed)
  groups <- split(seq_len(nrow(d)), d[[target]])
  test_idx <- unlist(lapply(groups, function(i) i[sample.int(length(i), round(length(i) * test_size))]))
  list(train = d[-test_idx, , drop = FALSE], test = d[test_idx, , drop = FALSE])
}

explore_dataset <- function(d, target, name) {
  tab <- table(d[[target]])
  rare_class <- names(which.min(tab))
  num_cols <- names(d)[vapply(d, is.numeric, logical(1))]

  cat("\n", name, ": ", nrow(d), " righe, ", ncol(d) - 1, " feature\n", sep = "")
  print(tab)
  cat("Classe rara:", rare_class, "=", round(100 * min(tab) / sum(tab), 1), "%\n")
  cat("Valori mancanti:", sum(is.na(d)), "| Righe duplicate:", sum(duplicated(d)), "\n")

  # outlier: valori fuori da [Q1 - 1.5 IQR, Q3 + 1.5 IQR], solo contati
  n_outliers <- vapply(num_cols, function(col) {
    x <- d[[col]]
    q <- quantile(x, c(0.25, 0.75), na.rm = TRUE)
    iqr <- q[2] - q[1]
    sum(x < q[1] - 1.5 * iqr | x > q[2] + 1.5 * iqr, na.rm = TRUE)
  }, numeric(1))
  columns <- data.frame(
    column = names(d),
    type = vapply(d, function(x) class(x)[1], character(1)),
    missing = vapply(d, function(x) sum(is.na(x)), numeric(1)),
    distinct = vapply(d, function(x) length(unique(x)), numeric(1)),
    iqr_outliers = ifelse(names(d) %in% num_cols, n_outliers[names(d)], NA),
    row.names = NULL)
  write.csv(columns, file.path(results_dir, paste0(name, "_columns.csv")), row.names = FALSE)

  summary_row <- data.frame(dataset = name, rows = nrow(d), features = ncol(d) - 1,
                            rare_class = rare_class, rare_n = min(tab),
                            rare_pct = round(100 * min(tab) / sum(tab), 2),
                            missing = sum(is.na(d)), duplicates = sum(duplicated(d)))
  write.csv(summary_row, file.path(results_dir, paste0(name, "_summary.csv")), row.names = FALSE)

  pdf(file.path(results_dir, paste0(name, "_exploration.pdf")), width = 10, height = 8)
  par(mfrow = c(3, 3))
  barplot(tab, main = paste("Classi di", target), col = "grey70")
  for (col in num_cols) hist(d[[col]], main = col, xlab = "", col = "grey70", border = "white")
  for (col in setdiff(names(d), c(num_cols, target)))
    if (length(unique(d[[col]])) <= 20) barplot(table(d[[col]]), main = col, las = 2, col = "grey70")
  dev.off()

  invisible(list(rare_class = rare_class, columns = columns))
}

auroc <- function(y, p) {
  r <- rank(p)
  n1 <- sum(y == 1)
  n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

# Regressione logistica addestrata su train e valutata su test (metriche sulla classe rara)
evaluate_classifier <- function(train, test, target, rare_class) {
  feats <- setdiff(names(train), target)
  all_x <- logical_to_factor(rbind(train[, feats, drop = FALSE], test[, feats, drop = FALSE]))
  all_x <- all_x[, vapply(all_x, function(x) length(unique(x)) > 1, logical(1)), drop = FALSE]
  m <- model.matrix(~ ., data = all_x)[, -1, drop = FALSE]
  i_train <- seq_len(nrow(train))
  x_train <- m[i_train, , drop = FALSE]
  x_test <- m[-i_train, , drop = FALSE]
  mu <- colMeans(x_train)
  s <- apply(x_train, 2, sd)
  s[is.na(s) | s == 0] <- 1
  x_train <- scale(x_train, mu, s)
  x_test <- scale(x_test, mu, s)
  y_train <- as.numeric(train[[target]] == rare_class)
  y_test <- as.numeric(test[[target]] == rare_class)

  fit <- suppressWarnings(glm.fit(cbind(1, x_train), y_train, family = binomial(),
                                  control = glm.control(maxit = 100)))
  b <- fit$coefficients
  b[is.na(b)] <- 0
  p <- as.numeric(plogis(cbind(1, x_test) %*% b))

  pred <- as.numeric(p >= 0.5)
  tp <- sum(pred == 1 & y_test == 1)
  fp <- sum(pred == 1 & y_test == 0)
  fn <- sum(pred == 0 & y_test == 1)
  tn <- sum(pred == 0 & y_test == 0)
  precision <- if (tp + fp == 0) 0 else tp / (tp + fp)
  recall <- tp / (tp + fn)
  c(auroc = auroc(y_test, p),
    f1 = if (precision + recall == 0) 0 else 2 * precision * recall / (precision + recall),
    bal_acc = (recall + tn / (tn + fp)) / 2,
    recall = recall, precision = precision)
}

# Distanza per colonna tra dati reali e sintetici: KS (numeriche) e TVD (categoriche)
fidelity <- function(real, synth) {
  real <- logical_to_factor(real)
  synth <- logical_to_factor(synth)
  rows <- lapply(names(real), function(col) {
    r <- real[[col]]
    s <- synth[[col]]
    if (is.numeric(r)) {
      d <- unname(suppressWarnings(ks.test(r, as.numeric(as.character(s)))$statistic))
      data.frame(column = col, type = "numeric", metric = "KS", distance = d)
    } else {
      lv <- union(levels(factor(r)), levels(factor(s)))
      p <- table(factor(r, lv)) / sum(!is.na(r))
      q <- table(factor(s, lv)) / sum(!is.na(s))
      data.frame(column = col, type = "categorical", metric = "TVD", distance = 0.5 * sum(abs(p - q)))
    }
  })
  do.call(rbind, rows)
}

correlation_difference <- function(real, synth) {
  num_cols <- names(real)[vapply(real, is.numeric, logical(1))]
  cr <- suppressWarnings(cor(real[num_cols], use = "pairwise.complete.obs"))
  cs <- suppressWarnings(cor(synth[num_cols], use = "pairwise.complete.obs"))
  mean(abs(cr - cs), na.rm = TRUE)
}

row_key <- function(d) {
  parts <- lapply(d, function(x) if (is.numeric(x)) format(signif(x, 6), trim = TRUE) else as.character(x))
  do.call(paste, c(parts, sep = "|"))
}

# Test di Wilcoxon appaiato (un valore per seed) tra due scenari
compare_scenarios <- function(res, a, b, metrics = c("auroc", "f1", "bal_acc", "recall")) {
  ra <- res[res$scenario == a, ]
  rb <- res[res$scenario == b, ]
  ra <- ra[order(ra$seed), ]
  rb <- rb[order(rb$seed), ]
  do.call(rbind, lapply(metrics, function(m) {
    p <- tryCatch(suppressWarnings(wilcox.test(ra[[m]], rb[[m]], paired = TRUE)$p.value),
                  error = function(e) NA_real_)
    data.frame(comparison = paste(a, "vs", b), metric = m,
               mean_a = mean(ra[[m]]), mean_b = mean(rb[[m]]),
               difference = mean(ra[[m]] - rb[[m]]), wilcoxon_p = p, n_seeds = nrow(ra))
  }))
}