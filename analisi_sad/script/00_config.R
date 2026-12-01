
# Configurazione condivisa: si carica all'inizio di ogni script con
#   source("analisi_sad/script/00_config.R")
# Va usata con il progetto SynthBridge aperto in RStudio.

synthbridge_dir <- getwd()
algoritmo <- "h_tdbu"

# Dieci seed per le ripetizioni (con solo cinque il test di Wilcoxon
# appaiato non può scendere sotto p = 0.0625)
seeds <- c(42, 123, 2024, 7, 11, 21, 33, 55, 77, 99)

# Quota di righe tenuta da parte come test
test_size <- 0.30

