"""Rebuild binary mu_ columns in data/brca_tcga_pancan_real_survival.csv from cBioPortal data_mutations.txt."""
import sys
import pandas as pd

SILENT_TYPES = {
    "Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank",
    "IGR", "RNA", "Targeted_Region", "lincRNA",
}

def main(maf_path: str, old_csv_path: str = "../data/brca_tcga_pancan_real_survival_OLD.csv", out_csv_path: str = "../data/brca_tcga_pancan_real_survival.csv"):
    brca = pd.read_csv(old_csv_path)
    sample_ids = brca["Unnamed: 0"].astype(str).tolist()
    mu_cols = [c for c in brca.columns if c.startswith("mu_")]
    genes = [c[3:] for c in mu_cols]

    mut = pd.read_csv(
        maf_path, sep="\t", comment="#",
        usecols=["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"],
        low_memory=False,
    )
    ns = mut[
        (~mut["Variant_Classification"].isin(SILENT_TYPES))
        & (mut["Tumor_Sample_Barcode"].isin(set(sample_ids)))
        & (mut["Hugo_Symbol"].isin(set(genes)))
    ]
    mat = pd.crosstab(ns["Tumor_Sample_Barcode"], ns["Hugo_Symbol"]).reindex(
        index=sample_ids, columns=genes, fill_value=0
    )
    brca[mu_cols] = (mat.values > 0).astype(int)
    brca.to_csv(out_csv_path, index=False)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/rebuild_brca_mutations.py <path/to/data_mutations.txt>")
    main(sys.argv[1])
