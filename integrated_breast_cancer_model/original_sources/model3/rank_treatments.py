
import os
import pandas as pd

DATA_PATH = (
    "data/processed/"
    "breast_cancer_treatment_evidence.csv"
)

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load the original research evidence
df = pd.read_csv(DATA_PATH, low_memory=False)

# Clean fields
for col in [
    "gene", "variant", "therapies",
    "significance", "evidence_direction",
    "evidence_level", "disease", "citation"
]:
    df[col] = df[col].fillna("").astype(str).str.strip()

# Normalize treatment combinations without splitting them
def normalize_therapy(value):
    drugs = [
        drug.strip()
        for drug in str(value).split(",")
        if drug.strip()
    ]
    return " + ".join(sorted(set(drugs), key=str.lower))


df["normalized_therapy"] = df["therapies"].apply(
    normalize_therapy
)

df["gene_clean"] = df["gene"].str.upper().str.strip()
df["variant_clean"] = df["variant"].str.upper().str.strip()

# Read genomic input
print("\n===================================")
print("BREAST CANCER TREATMENT EVIDENCE RANKER")
print("===================================")

print("\nEnter alterations in GENE:VARIANT format.")
print("Example: PIK3CA:E545K, BRCA1:Loss-of-function")

user_input = input("\nEnter genomic alterations: ")

alterations = []

for item in user_input.split(","):
    if ":" not in item:
        print("Skipping invalid input:", item)
        continue

    gene, variant = item.split(":", 1)

    gene = gene.strip().upper()
    variant = variant.strip().upper()

    if gene and variant:
        alterations.append((gene, variant))

if not alterations:
    print("\nNo valid genomic alterations entered.")
    raise SystemExit

# Match exact gene-variant combinations
matched_parts = []

for gene, variant in alterations:

    match = df[
        (df["gene_clean"] == gene) &
        (df["variant_clean"] == variant)
    ].copy()

    if match.empty:
        print(f"\nNo exact evidence match for {gene}:{variant}")
    else:
        print(
            f"\nMatched {gene}:{variant} - "
            f"{match['evidence_id'].nunique()} unique evidence records"
        )

        match["input_alteration"] = gene + ":" + variant
        matched_parts.append(match)

if not matched_parts:
    print("\nNo matching treatment evidence was found.")
    raise SystemExit

matched = pd.concat(matched_parts, ignore_index=True)

# One evidence record should count once per treatment.
# Keep different evidence records and their citations.
records = matched.drop_duplicates(
    subset=["evidence_id", "normalized_therapy"]
).copy()

# Evidence-level ordering for display and tie-breaking.
level_order = {
    "A": 5,
    "B": 4,
    "C": 3,
    "D": 2,
    "E": 1
}

records["level_value"] = (
    records["evidence_level"].map(level_order).fillna(0)
)

# Summarize each complete treatment/regimen
results = []

for therapy, group in records.groupby("normalized_therapy"):

    sensitivity = group[
        (group["significance"] == "Sensitivity/Response") &
        (group["evidence_direction"] == "Supports")
    ]

    resistance = group[
        (group["significance"] == "Resistance") &
        (group["evidence_direction"] == "Supports")
    ]

    not_supported = group[
        group["evidence_direction"] == "Does Not Support"
    ]

    sensitivity_count = sensitivity["evidence_id"].nunique()
    resistance_count = resistance["evidence_id"].nunique()
    not_supported_count = not_supported["evidence_id"].nunique()

    levels = sorted(
        set(group["evidence_level"].dropna()) -
        {""}
    )

    citations = sorted(
        set(group["citation"].dropna()) -
        {""}
    )

    alterations_found = sorted(
        set(group["input_alteration"])
    )

    if sensitivity_count and resistance_count:
        status = "CONFLICTING EVIDENCE"
    elif sensitivity_count:
        status = "SENSITIVITY/RESPONSE EVIDENCE"
    elif resistance_count:
        status = "RESISTANCE EVIDENCE"
    else:
        status = "NO SUPPORTING SENSITIVITY EVIDENCE"

    results.append({
        "therapy": therapy,
        "alterations": "; ".join(alterations_found),
        "sensitivity_records": sensitivity_count,
        "resistance_records": resistance_count,
        "not_supporting_records": not_supported_count,
        "total_evidence": group["evidence_id"].nunique(),
        "best_evidence_level": max(
            group["level_value"]
        ),
        "average_rating": pd.to_numeric(
            group["rating"], errors="coerce"
        ).mean(),
        "evidence_levels": ", ".join(levels),
        "status": status,
        "citations": " | ".join(citations)
    })

ranking = pd.DataFrame(results)

# Transparent ordering, not a clinical suitability score.
ranking = ranking.sort_values(
    by=[
        "sensitivity_records",
        "resistance_records",
        "best_evidence_level",
        "average_rating"
    ],
    ascending=[False, True, False, False]
).reset_index(drop=True)

ranking.insert(
    0,
    "research_rank",
    range(1, len(ranking) + 1)
)

# Display results
print("\n===================================")
print("RANKED TREATMENT-ASSOCIATED EVIDENCE")
print("===================================")

for _, row in ranking.iterrows():

    print(f"\nRANK {row['research_rank']}: {row['therapy']}")
    print("Associated alterations:", row["alterations"])
    print("Status:", row["status"])
    print("Sensitivity evidence:", row["sensitivity_records"])
    print("Resistance evidence:", row["resistance_records"])
    print("Does Not Support records:", row["not_supporting_records"])
    print("Total unique evidence:", row["total_evidence"])
    print("Evidence levels:", row["evidence_levels"])
    print("Average rating:", round(row["average_rating"], 2)
          if pd.notna(row["average_rating"]) else "Unavailable")
    print("Citations:", row["citations"])

# Save results
output_path = os.path.join(
    OUTPUT_DIR,
    "treatment_ranking.csv"
)

ranking.to_csv(output_path, index=False)

print("\n===================================")
print("RANKING COMPLETED")
print("Results saved to:", output_path)
print("===================================")

print(
    "\nIMPORTANT: This is a research-evidence ranking, "
    "not a prediction of patient treatment response "
    "or clinical suitability."
)
