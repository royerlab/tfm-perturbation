#!/usr/bin/env Rscript
# Convert the MIC-Drop-seq 50-gene screen Seurat RDS to AnnData h5ad.
#
# Usage (on HPC):
#   module load R/4.5
#   Rscript convert_micdrop_rds_to_h5ad.R [input.RDS] [output.h5ad]
#
# Defaults point at the shared copy on /hpc/projects.
# First run will install BiocManager, SeuratObject, anndataR into R_LIBS_USER
# and provision a reticulate Python env for h5ad I/O.

args <- commandArgs(trailingOnly = TRUE)
input_rds  <- if (length(args) >= 1) args[1] else "/hpc/projects/icd.fast.ops/multpert/mic-drop-seq/input_data/micdrop_int_xfer.RDS"
output_h5  <- if (length(args) >= 2) args[2] else "/hpc/projects/icd.fast.ops/multpert/mic-drop-seq/micdrop_int_xfer.h5ad"

user_lib <- Sys.getenv("R_LIBS_USER")
dir.create(user_lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(user_lib)

if (!requireNamespace("BiocManager", quietly = TRUE))   install.packages("BiocManager", lib = user_lib)
if (!requireNamespace("SeuratObject", quietly = TRUE))  install.packages("SeuratObject", lib = user_lib)
if (!requireNamespace("anndataR", quietly = TRUE))      BiocManager::install("anndataR", lib = user_lib, update = FALSE, ask = FALSE)

library(SeuratObject)
library(anndataR)

message("Reading: ", input_rds)
obj <- readRDS(input_rds)

# Merge curated cell-type labels (paper's Supplementary Data 4, 74 cell types)
# from lineagemeta.rds — 226,492 cells; cells missing from it (~5,863) are the
# additional scDblFinder doublets filtered by the paper's pipeline.
lineage_path <- file.path(dirname(input_rds), "lineagemeta.rds")
if (file.exists(lineage_path)) {
  message("Merging curated cell-type labels from: ", lineage_path)
  lm <- readRDS(lineage_path)
  obj <- AddMetaData(obj, metadata = lm[, c("curated_cell_type2", "cell_class")])
}

# Drop metadata columns with non-ASCII bytes: anndata-python reads h5ad string
# datasets via h5py's default ASCII codec, so a stray UTF-8 byte (e.g. the 0xe2
# in "—") trips UnicodeDecodeError on load.
md <- obj@meta.data
bad <- vapply(md, function(v) {
  if (!is.character(v) && !is.factor(v)) return(FALSE)
  s <- as.character(v)
  any(!is.na(s) & is.na(iconv(s, to = "ASCII", sub = NA)))
}, logical(1))
if (any(bad)) {
  message("Dropping non-ASCII obs columns: ", paste(names(md)[bad], collapse = ", "))
  obj@meta.data <- md[, !bad, drop = FALSE]
}

message("Writing: ", output_h5)
write_h5ad(obj, output_h5, mode = "w")

message("Done.")
