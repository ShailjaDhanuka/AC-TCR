# activation_ucell.R
#
# UCell score of the 12-gene activation signature for ONE MatrixMarket chunk
# (genes x cells, log-normalised) written by activation_ucell.py. Ranking
# background = every gene in the dataset (full transcriptome); UCell's
# default maxRank (1500). UCell ranks genes within each cell, so scoring a
# dataset in cell chunks gives the same scores as scoring it in one go.
#
# CLI:
#   Rscript activation_ucell.R --mtx chunk.mtx --genes genes.txt \
#       --barcodes barcodes.txt --output chunk_ucell.csv
#
# Output: cell_id, ActivationScore_UCell
# Requires: UCell, Matrix, BiocParallel

suppressPackageStartupMessages({
  library(UCell)
  library(Matrix)
  library(BiocParallel)
})

# BiocParallel's default multicore backend does not work on Windows
BP_PARAM <- BiocParallel::SerialParam()

# The signature is passed in with --signature, one gene per line, so that
# actcr/activation.py holds the only definition. The list below is the same 12
# genes, used only when this script is run by hand without --signature.
ACTIVATION_GENES_DEFAULT <- c(
  "HAVCR2", "CTLA4", "CXCR6", "VCAM1", "ACP5", "IGFLR1",
  "GEM", "KRT86", "IFNG", "GZMB", "LAG3", "ENTPD1"
)

args <- commandArgs(trailingOnly = TRUE)
opt <- list()
for (i in seq(1, length(args), by = 2)) opt[[sub("^--", "", args[[i]])]] <- args[[i + 1]]
for (k in c("mtx", "genes", "barcodes", "output")) {
  if (is.null(opt[[k]])) stop(sprintf("--%s is required", k))
}

mat <- methods::as(Matrix::readMM(opt$mtx), "CsparseMatrix")   # genes x cells
genes <- readLines(opt$genes, warn = FALSE)
barcodes <- readLines(opt$barcodes, warn = FALSE)
if (nrow(mat) != length(genes) || ncol(mat) != length(barcodes)) {
  stop(sprintf("Shape mismatch: matrix %d x %d, %d genes, %d barcodes",
               nrow(mat), ncol(mat), length(genes), length(barcodes)))
}
rownames(mat) <- genes
colnames(mat) <- barcodes

signature <- if (is.null(opt$signature)) ACTIVATION_GENES_DEFAULT else
  readLines(opt$signature, warn = FALSE)
signature <- signature[nzchar(signature)]
if (length(signature) == 0) stop("--signature file is empty")

present <- intersect(signature, rownames(mat))
missing <- setdiff(signature, rownames(mat))
if (length(missing) > 0) cat(sprintf("NOTE: absent signature genes dropped: %s\n",
                                     paste(missing, collapse = ", ")))
if (length(present) == 0) stop("No signature genes present")

scores <- UCell::ScoreSignatures_UCell(mat, features = list(Activation = present),
                                       BPPARAM = BP_PARAM)
out <- data.frame(cell_id = colnames(mat),
                  ActivationScore_UCell = as.numeric(scores[, "Activation_UCell"]),
                  stringsAsFactors = FALSE)
write.csv(out, opt$output, row.names = FALSE)
cat(sprintf("scored %d cells with %d genes -> %s\n", nrow(out), length(present), opt$output))
