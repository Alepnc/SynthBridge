# Protocollo su un dataset. Dalla Console di RStudio (cartella di lavoro = SynthBridge):
#   source("analisi_sad/script/run_dataset.R")
# Per un altro dataset si cambiano solo le impostazioni qui sotto.

source("analisi_sad/script/config.R")
source("analisi_sad/script/functions.R")
load_synthbridge()

dataset_name <- "online_shoppers"
dataset_file <- "analisi_sad/dati/online_shoppers_intention.csv"
target <- "Revenue"
drop_cols <- character(0)      # colonne da escludere, es. "ID"
run_seeds <- seeds        # prova rapida; per l'analisi finale: seeds
algorithm_params <- list()     # es. list(max_trees = 50)

dir.create(results_dir, showWarnings = FALSE, recursive = TRUE)

# 1. Lettura ed esplorazione
data <- read_dataset(dataset_file, target, drop_cols)
rare_class <- explore_dataset(data, target, dataset_name)$rare_class

# Pulizia: si tolgono le righe con valori mancanti; i duplicati si tengono
if (anyNA(data)) {
  cat("Elimino", sum(!complete.cases(data)), "righe con valori mancanti\n")
  data <- data[complete.cases(data), ]
}

# 2. Ripetizione su più seed
utility <- list()
fidelity_cols <- list()
fidelity_summary <- list()
for (seed in run_seeds) {
  cat("\nseed", seed, "\n")
  parts <- stratified_split(data, target, test_size, seed)
  train <- parts$train
  test <- parts$test

  is_rare <- train[[target]] == rare_class
  n_rare <- sum(is_rare)
  n_new <- (nrow(train) - n_rare) - n_rare     # righe da generare per pareggiare le classi
  cat("train:", nrow(train), "| classe rara:", n_rare, "| da generare:", n_new, "\n")

  # si genera solo dalla classe rara del train (feature senza target)
  rare_rows <- train[is_rare, setdiff(names(train), target), drop = FALSE]
  start <- Sys.time()
  synth <- generate_synthetic(rare_rows, n_new, seed, algorithm_params)
  cat("generazione:", round(as.numeric(difftime(Sys.time(), start, units = "secs")), 1), "s\n")
  synth <- match_types(synth, rare_rows)
  synth_full <- synth
  synth_full[[target]] <- factor(rare_class, levels = levels(train[[target]]))
  synth_full <- synth_full[, names(train)]

  # baseline: duplicazione casuale di righe della classe rara
  set.seed(seed + 1)
  resampled <- train[is_rare, ][sample.int(n_rare, n_new, replace = TRUE), ]

  scenarios <- list(original = train,
                    random_oversampling = rbind(train, resampled),
                    htdbu = rbind(train, synth_full))
  for (s in names(scenarios)) {
    m <- evaluate_classifier(scenarios[[s]], test, target, rare_class)
    utility[[length(utility) + 1]] <- data.frame(seed = seed, scenario = s, t(m))
  }

  f <- fidelity(rare_rows, synth)
  fidelity_cols[[length(fidelity_cols) + 1]] <- data.frame(seed = seed, f)
  fidelity_summary[[length(fidelity_summary) + 1]] <- data.frame(
    seed = seed,
    mean_ks = mean(f$distance[f$metric == "KS"]),
    mean_tvd = mean(f$distance[f$metric == "TVD"]),
    corr_diff = correlation_difference(logical_to_factor(rare_rows), synth),
    copies_of_real_rows = mean(row_key(synth) %in% row_key(rare_rows)),
    synthetic_duplicates = mean(duplicated(row_key(synth))),
    real_duplicates = mean(duplicated(row_key(rare_rows))))
}

utility <- do.call(rbind, utility)
fidelity_cols <- do.call(rbind, fidelity_cols)
fidelity_summary <- do.call(rbind, fidelity_summary)

# 3. Salvataggio e riepilogo
write.csv(utility, file.path(results_dir, paste0(dataset_name, "_utility.csv")), row.names = FALSE)
write.csv(fidelity_cols, file.path(results_dir, paste0(dataset_name, "_fidelity_columns.csv")), row.names = FALSE)
write.csv(fidelity_summary, file.path(results_dir, paste0(dataset_name, "_fidelity_summary.csv")), row.names = FALSE)

cat("\nUtilità (media sui seed, valutata sul test reale)\n")
print(aggregate(cbind(auroc, f1, bal_acc, recall, precision) ~ scenario, utility, mean), digits = 3)
cat("\nFedeltà (media sui seed)\n")
print(round(colMeans(fidelity_summary[, -1]), 4))

if (length(run_seeds) >= 2) {
  comparisons <- rbind(compare_scenarios(utility, "htdbu", "original"),
                       compare_scenarios(utility, "htdbu", "random_oversampling"))
  write.csv(comparisons, file.path(results_dir, paste0(dataset_name, "_comparisons.csv")), row.names = FALSE)
  cat("\nConfronti (Wilcoxon appaiato sui seed)\n")
  print(comparisons, digits = 3, row.names = FALSE)
  if (length(run_seeds) < 6)
    cat("\nCon meno di 6 seed il test non può dare p < 0.05: per l'analisi finale usa run_seeds <- seeds\n")
}
cat("\nRisultati in", results_dir, "\n")