#!/usr/bin/env Rscript
# TRADE on one pilot of the held-out pilot screens (cluster): DESeq2 and TRADE (TRADEtools) on the pilot mice of one
# split, pilot depth and cell type, for the pilot's evaluable perturbations (those of its pertscan table), with a
# jackknife over mice for the standard error of the transcriptome-wide impact (TI).
#   Pseudobulk per mouse (prepare_pseudobulk.py): the perturbation's summed counts (perturbed) and the mouse's
#   control cells' summed counts (control), over the pilot mice with at least one cell of each. DESeq2 with its
#   defaults, design ~ mouse + condition, the MLE log2 fold change of perturbed vs control and its standard error;
#   genes with a mean of at least 0.01 counts per cell over the pilot's cells of the cell type; genes whose fit did
#   not converge are dropped. TRADE univariate with the target gene excluded. Jackknife: leave one mouse out with at
#   most --jackknife-groups (10) mice, else leave out one of 10 seeded groups of mice; z = TI / SE and
#   p = 1 - pnorm(z). TI = 0 gives z = 0 and p = 0.5; fewer than three mice or SE = 0 leave z missing. The replicate
#   TIs are kept (jk_tis, in group order).
# Modes: "both" fits and jackknifes in one pass and writes <out>/trade_pairs.tsv. For a cluster array, split a
# pilot's perturbations into --n-chunks interleaved chunks, one folder per chunk (<trade dir>/c000, c001, ...), and
# run every chunk with --mode ti (the fit, trade_ti.tsv), then with --mode jk (the jackknife, trade_jk.tsv; --sub k:K
# splits a chunk's jackknife into K tasks, trade_jk.sKKofKK.tsv). merge_trade.py then writes trade_pairs.tsv. A task
# appends each finished perturbation to a .part.tsv file and resumes from it when restarted.
# Needs R 4.4 with DESeq2, TRADEtools, rhdf5, data.table and jsonlite (environments/trade_r.yml).
#
#   Rscript analyses/heldout_pilot/run_trade.R --split s1 --depth eighth_a --pseudobulk pseudobulk/shi_005 \
#       --roles splits/shi_mouse_roles.tsv --pertscan <pairs>/pertscan/shi/s1/eighth_a/005/pertscan_pairs.tsv \
#       --out <trade>/shi/s1/eighth_a/005 [--mode both|ti|jk] [--chunk k --n-chunks n] [--sub k:K]
suppressPackageStartupMessages({
  library(DESeq2); library(TRADEtools); library(rhdf5); library(data.table); library(jsonlite)
})
T0 <- Sys.time()
secs <- function(t) as.numeric(difftime(Sys.time(), t, units = "secs"))
logm <- function(...) { cat(sprintf("[%8.1fs] ", secs(T0)), ..., "\n", sep = ""); flush(stdout()) }
stopf <- function(...) { cat("ERROR: ", ..., "\n", sep = ""); quit(status = 1) }

args <- commandArgs(trailingOnly = TRUE)
opt <- list(mode = "both", chunk = "0", `n-chunks` = "1", sub = "", `jackknife-groups` = "10")
i <- 1
while (i <= length(args)) {
  if (!startsWith(args[i], "--") || i == length(args)) stopf("arguments are --name value pairs (see the header)")
  opt[[substring(args[i], 3)]] <- args[i + 1]
  i <- i + 2
}
need <- c("split", "depth", "pseudobulk", "roles", "pertscan", "out")
if (!all(need %in% names(opt))) stopf("missing ", paste0("--", setdiff(need, names(opt)), collapse = " "))
SPLIT <- opt$split; DEPTH <- opt$depth; OUT <- opt$out
CHUNK <- as.integer(opt$chunk); N_CHUNKS <- as.integer(opt[["n-chunks"]])
J_MAX <- as.integer(opt[["jackknife-groups"]])
MODE <- opt$mode
if (!MODE %in% c("ti", "jk", "both")) stopf("--mode is ti, jk or both")
SUB <- opt$sub
SUB_K <- NA_integer_; SUB_N <- NA_integer_
if (nzchar(SUB)) {
  if (MODE != "jk") stopf("--sub is for --mode jk")
  SUB_K <- as.integer(strsplit(SUB, ":")[[1]][1]); SUB_N <- as.integer(strsplit(SUB, ":")[[1]][2])
  if (!is.finite(SUB_K) || !is.finite(SUB_N) || SUB_K < 0 || SUB_K >= SUB_N) stopf("--sub k:K with 0 <= k < K")
}
MEAN_MIN <- 0.01
CTRL <- "Non_target"
DEPTHS <- list(eighth_a = "P1a", eighth_b = "P1b", shallow = c("P1a", "P1b"), deep = c("P1a", "P1b", "P2x"))
if (!DEPTH %in% names(DEPTHS)) stopf("--depth is one of ", paste(names(DEPTHS), collapse = ", "))

dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
stem <- c(ti = "trade_ti", jk = "trade_jk", both = "trade_pairs")[[MODE]]
if (nzchar(SUB)) stem <- sprintf("trade_jk.s%02dof%02d", SUB_K, SUB_N)
final_f <- file.path(OUT, paste0(stem, ".tsv"))
part_f <- file.path(OUT, paste0(stem, ".part.tsv"))
if (file.exists(final_f)) stopf(final_f, " exists")
ti_tab <- NULL
if (MODE == "jk") {
  ti_f <- file.path(OUT, "trade_ti.tsv")
  if (!file.exists(ti_f)) stopf(ti_f, " missing (run --mode ti first)")
  ti_tab <- fread(ti_f, colClasses = list(character = c("arm", "partition", "split", "depth", "dataset", "status")))
}

# ---- inputs
pb <- opt$pseudobulk
groups <- fread(paste0(pb, ".groups.tsv"), colClasses = list(character = c("arm", "mouse")))
genes <- fread(paste0(pb, ".genes.tsv"))$gene
mice_tab <- fread(paste0(pb, ".mice.tsv"), colClasses = list(character = "mouse"))
roles <- fread(opt$roles, colClasses = "character")
pilot_mice <- roles$source[roles$split == SPLIT & roles$role %in% DEPTHS[[DEPTH]]]
if (length(pilot_mice) < 2) stopf("no pilot mice for ", SPLIT, " ", DEPTH)
pairs_f <- opt$pertscan
pairs <- fread(pairs_f, colClasses = list(character = c("arm", "partition")))
PART <- unique(pairs$partition)
if (length(PART) != 1) stopf("the pertscan table holds several cell types")
TAG <- substr(PART, 1, 3)       # part of the jackknife seed

# pilot cells per perturbation from the pseudobulk = the pilot's n_pilot (same mice, same cells)
gp <- groups[groups$mouse %in% pilot_mice, ]
npil <- gp[, .(n = sum(n_cells)), by = arm]
chk <- merge(pairs[, .(arm, n_pilot)], npil, by = "arm", all.x = TRUE)
bad <- chk[is.na(n) | n != n_pilot]
if (nrow(bad)) stopf(nrow(bad), " perturbations whose pilot cells differ from the pertscan table, e.g. ", bad$arm[1])

# gene filter: mean counts per cell over the pilot's kept cells of the cell type
mt <- h5read(paste0(pb, ".h5"), "mouse_totals", bit64conversion = "double")    # genes x mice
if (!all(dim(mt) == c(length(genes), nrow(mice_tab)))) stopf("mouse_totals dims")
mcols_ <- match(pilot_mice, mice_tab$mouse)
mcols_ <- mcols_[!is.na(mcols_)]
gmean <- rowSums(mt[, mcols_, drop = FALSE]) / sum(mice_tab$n_cells[mcols_])
keep_g <- which(gmean >= MEAN_MIN)
logm(SPLIT, " ", DEPTH, " ", PART, ": ", length(pilot_mice), " pilot mice, ", nrow(pairs), " evaluable perturbations, ",
     length(keep_g), " of ", length(genes), " genes with >= ", MEAN_MIN, " counts per cell")

# chunk of perturbations (interleaved over the sorted perturbations)
arms_all <- sort(pairs$arm)
arms <- arms_all[seq_along(arms_all) %% N_CHUNKS == (CHUNK %% N_CHUNKS)]
if (MODE == "jk" && !setequal(ti_tab$arm, arms)) stopf("trade_ti.tsv perturbations != the chunk's")
if (nzchar(SUB)) arms <- arms[(seq_along(arms) - 1) %% SUB_N == SUB_K]
done <- character(0)
if (file.exists(part_f)) done <- fread(part_f, colClasses = list(character = "arm"))$arm
todo <- setdiff(arms, done)
logm("chunk ", CHUNK, "/", N_CHUNKS, ": ", length(arms), " perturbations, ", length(done), " done before, ",
     length(todo), " to do")

h5f <- paste0(pb, ".h5")
read_rows <- function(rows) {   # 0-based group rows -> genes x rows integer matrix (kept genes)
  r1 <- min(rows); r2 <- max(rows)
  m <- h5read(h5f, "counts", index = list(NULL, (r1 + 1):(r2 + 1)))
  m[keep_g, rows - r1 + 1, drop = FALSE]
}
gc_ <- gp[gp$arm == CTRL, ]
if (nrow(gc_) < 2) stopf("fewer than 2 pilot mice with controls")
ctrl_m <- read_rows(gc_$row)
colnames(ctrl_m) <- gc_$mouse
rownames(ctrl_m) <- genes[keep_g]

fit_ti <- function(pert_m, ctrl_m2, arm) {
  k <- ncol(pert_m)
  cts <- cbind(pert_m, ctrl_m2)
  storage.mode(cts) <- "integer"
  colnames(cts) <- c(paste0("p_", colnames(pert_m)), paste0("c_", colnames(ctrl_m2)))
  cd <- data.frame(mouse = factor(c(colnames(pert_m), colnames(ctrl_m2))),
                   condition = factor(rep(c("perturbed", "control"), each = k), levels = c("control", "perturbed")),
                   row.names = colnames(cts))
  dds <- DESeqDataSetFromMatrix(cts, cd, design = ~ mouse + condition)
  sf <- "ratio"
  d2 <- tryCatch(suppressWarnings(DESeq(dds, quiet = TRUE)), error = function(e) e)
  if (inherits(d2, "error") && grepl("every gene contains at least one zero", conditionMessage(d2))) {
    sf <- "poscounts"
    d2 <- tryCatch(suppressWarnings(DESeq(dds, sfType = "poscounts", quiet = TRUE)), error = function(e) e)
  }
  if (inherits(d2, "error")) return(list(status = paste0("deseq_error: ", gsub("[\t\n]", " ", conditionMessage(d2)))))
  res <- results(d2, name = "condition_perturbed_vs_control")
  conv <- mcols(d2)$betaConv
  conv[is.na(conv)] <- TRUE
  r <- as.data.frame(res)[conv, c("log2FoldChange", "lfcSE", "pvalue")]
  # TRADE() stops on NA fold changes or SEs ("please filter before running TRADE"): DESeq2 gives NA for genes
  # with zero counts in every sample of this fit. TRADE_univariate itself then drops |log2FC| > 10 and the target.
  fin <- is.finite(r$log2FoldChange) & is.finite(r$lfcSE)
  r <- r[fin, , drop = FALSE]
  tr <- tryCatch(suppressWarnings(suppressMessages(
    TRADE(mode = "univariate", results1 = r, model_significant = FALSE, genes_exclude = arm, n_sample = 1000))),
    error = function(e) e)
  if (inherits(tr, "error")) return(list(status = paste0("trade_error: ", gsub("[\t\n]", " ", conditionMessage(tr)))))
  list(status = "ok", ti = tr$distribution_summary$transcriptome_wide_impact, me = tr$distribution_summary$Me,
       mean_eff = tr$distribution_summary$mean,
       n_genes_trade = sum(abs(r$log2FoldChange) <= 10 & rownames(r) != arm),
       n_nonconv = sum(!conv), n_allzero = sum(!fin), sf = sf)
}

seed_of <- function(s) {
  v <- utf8ToInt(s)
  as.integer((sum(v * seq_along(v) * 2654435761 %% 1e6) %% 2147483646) + 1)
}

h_ti <- c("dataset", "split", "depth", "partition", "arm", "tn", "n_pilot", "n_val", "n_mice_pilot",
          "n_mice_used", "n_cells_arm", "n_cells_ctrl", "n_genes_filter", "n_genes_trade", "n_nonconv", "n_allzero",
          "ti", "me", "mean_eff", "sf_type", "status", "sec_full")
h_jk <- c("jk_groups", "jk_ok", "jk_mean", "jk_se", "z", "p", "status_jk", "sec_jk", "jk_tis")
header <- switch(MODE, ti = h_ti, jk = c("dataset", "split", "depth", "partition", "arm", "ti", "status", h_jk),
                 both = c(h_ti, h_jk))
if (!file.exists(part_f)) cat(paste(header, collapse = "\t"), "\n", file = part_f, sep = "")
fmt <- function(x) if (is.numeric(x)) format(x, digits = 8, scientific = 7) else as.character(x)

jackknife <- function(row, pert_m, cm, mice) {
  if (length(mice) <= J_MAX) {
    grp <- as.list(mice)
  } else {
    set.seed(seed_of(paste(SPLIT, DEPTH, TAG, row$arm, sep = ":")))
    pm <- sample(mice)
    grp <- split(pm, rep_len(seq_len(J_MAX), length(pm)))
  }
  t2 <- Sys.time()
  tis <- vapply(grp, function(g) {
    keep <- setdiff(mice, g)
    fj <- fit_ti(pert_m[, keep, drop = FALSE], cm[, keep, drop = FALSE], row$arm)
    if (fj$status == "ok") fj$ti else NA_real_
  }, numeric(1))
  row$sec_jk <- round(secs(t2), 2)
  row$jk_tis <- paste(vapply(tis, fmt, ""), collapse = ";")   # in group order; NA for a failed refit
  G <- length(grp)
  row$jk_groups <- G
  row$jk_ok <- sum(is.finite(tis))
  if (all(is.finite(tis))) {
    row$jk_mean <- mean(tis)
    row$jk_se <- sqrt((G - 1) / G * sum((tis - mean(tis))^2))
    row$z <- if (row$jk_se > 0) row$ti / row$jk_se else if (row$ti == 0) 0 else NA
    row$p <- if (is.finite(row$z)) pnorm(row$z, lower.tail = FALSE) else NA
    row$status_jk <- "ok"
  } else {
    row$status_jk <- "jk_incomplete"
  }
  row
}

# the loop variable must not be called "arm": inside data.table's [ ] a column of that name would shadow it
for (a_ in todo) {
  pr <- pairs[which(pairs[["arm"]] == a_)]
  ga <- gp[which(gp[["arm"]] == a_ & gp[["mouse"]] %in% gc_$mouse)]
  if (nrow(pr) != 1) stopf(nrow(pr), " pertscan rows for ", a_)
  mice <- ga$mouse
  row <- list(dataset = "shi", split = SPLIT, depth = DEPTH, partition = PART, arm = a_, tn = pr$tn,
              n_pilot = pr$n_pilot, n_val = pr$n_val, n_mice_pilot = length(pilot_mice), n_mice_used = length(mice),
              n_cells_arm = sum(ga$n_cells), n_cells_ctrl = sum(gc_$n_cells[match(mice, gc_$mouse)]),
              n_genes_filter = length(keep_g), n_genes_trade = NA, n_nonconv = NA, n_allzero = NA, ti = NA, me = NA,
              mean_eff = NA, sf_type = NA, status = NA, sec_full = NA,
              jk_groups = NA, jk_ok = NA, jk_mean = NA, jk_se = NA, z = NA, p = NA, status_jk = NA, sec_jk = NA,
              jk_tis = NA)
  pert_m <- NULL
  cm <- NULL
  load_counts <- function() {
    pm_ <- read_rows(ga$row)
    colnames(pm_) <- mice
    rownames(pm_) <- genes[keep_g]
    pm_
  }
  if (MODE %in% c("ti", "both")) {
    if (length(mice) < 2) {
      row$status <- "lt2_mice"
    } else {
      pert_m <- load_counts()
      cm <- ctrl_m[, mice, drop = FALSE]
      t1 <- Sys.time()
      f <- fit_ti(pert_m, cm, a_)
      row$sec_full <- round(secs(t1), 2)
      row$status <- f$status
      if (f$status == "ok") {
        row$ti <- f$ti; row$me <- f$me; row$mean_eff <- f$mean_eff; row$n_genes_trade <- f$n_genes_trade
        row$n_nonconv <- f$n_nonconv; row$n_allzero <- f$n_allzero; row$sf_type <- f$sf
      }
    }
  } else {
    tr_ <- ti_tab[which(ti_tab[["arm"]] == a_)]
    if (nrow(tr_) != 1 || tr_$n_mice_used != length(mice)) stopf("trade_ti.tsv row of ", a_)
    row$status <- tr_$status
    row$ti <- tr_$ti
  }
  if (MODE %in% c("jk", "both")) {
    if (row$status != "ok") {
      row$status_jk <- "no_fit"
    } else if (row$ti == 0) {
      row$z <- 0; row$p <- 0.5; row$status_jk <- "ti0"
    } else if (length(mice) < 3) {
      row$status_jk <- "lt3_mice"
    } else {
      if (is.null(pert_m)) { pert_m <- load_counts(); cm <- ctrl_m[, mice, drop = FALSE] }
      row <- jackknife(row, pert_m, cm, mice)
    }
  }
  cat(paste(vapply(row[header], fmt, ""), collapse = "\t"), "\n", file = part_f, sep = "", append = TRUE)
  logm(a_, ": ", row$status, "/", row$status_jk, " mice ", row$n_mice_used, " TI ", fmt(row$ti), " z ", fmt(row$z),
       " (", row$sec_full, " s + ", row$sec_jk, " s)")
}

res <- fread(part_f, colClasses = list(character = c("arm", "partition", "split", "depth", "dataset")))
if (!setequal(res$arm, arms) || anyDuplicated(res$arm)) stopf("the .part.tsv perturbations != the chunk's")
fwrite(res[order(res$arm)], final_f, sep = "\t")
file.remove(part_f)
meta <- list(mode = MODE, sub = SUB, split = SPLIT, depth = DEPTH, partition = PART, chunk = CHUNK, n_chunks = N_CHUNKS,
             n_arms = length(arms), J_MAX = J_MAX, mean_min = MEAN_MIN, n_genes_filter = length(keep_g),
             pilot_mice = pilot_mice,
             versions = lapply(c(DESeq2 = "DESeq2", TRADEtools = "TRADEtools", ashr = "ashr", rhdf5 = "rhdf5"),
                               function(p) as.character(packageVersion(p))),
             R = R.version.string, seconds = round(secs(T0)))
write_json(meta, file.path(OUT, paste0(stem, "_meta.json")), auto_unbox = TRUE, pretty = TRUE)
st_ <- if (MODE == "ti") res$status else paste(res$status, res$status_jk, sep = "/")
logm("done: ", nrow(res), " perturbations; status ", paste(names(table(st_)), table(st_), collapse = ", "))
