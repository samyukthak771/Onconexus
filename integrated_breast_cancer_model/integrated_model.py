"""Integrated wrapper around the three supplied breast-cancer research models.

No model is retrained here. Treatment ranking is CIViC evidence aggregation,
not a learned patient-level treatment-benefit prediction.
"""
from __future__ import annotations
import json, warnings
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CLINICAL_PATH = ROOT / "models" / "clinical" / "model.joblib"
RESPONSE_PATH = ROOT / "models" / "response" / "GSE25055_random_forest_pipeline.joblib"
EVIDENCE_PATH = ROOT / "data" / "breast_cancer_treatment_evidence.csv"

CLINICAL_LABELS = {
    "chemotherapy": "Chemotherapy",
    "hormone_therapy": "Hormone (endocrine) therapy",
}


def _truthy_mutation(value: Any) -> bool:
    if isinstance(value, bool): return value
    if value is None: return False
    s = str(value).strip().lower()
    return s in {"1", "true", "yes", "positive", "mutated", "pathogenic", "likely pathogenic", "altered"}


def _normalise_alterations(patient: dict) -> list[tuple[str, str]]:
    raw = patient.get("genomic_alterations", patient.get("alterations", []))
    if isinstance(raw, str):
        items = raw.split(",")
        result=[]
        for item in items:
            if ":" not in item: continue
            gene, variant = item.split(":", 1)
            if gene.strip() and variant.strip(): result.append((gene.strip().upper(), variant.strip().upper()))
        return sorted(set(result))
    result=[]
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str) and ":" in item:
                gene, variant = item.split(":", 1)
            elif isinstance(item, dict):
                gene, variant = item.get("gene", ""), item.get("variant", "")
            else: continue
            if str(gene).strip() and str(variant).strip():
                result.append((str(gene).strip().upper(), str(variant).strip().upper()))
    return sorted(set(result))


def _clinical_prediction(patient: dict) -> dict:
    bundle = joblib.load(CLINICAL_PATH)
    features, nums, cats = bundle["features"], bundle["num"], bundle["cat"]
    row = {f: patient.get(f, np.nan) for f in features}
    # Allow cancer_type to populate the existing model's histology field only
    # when histology was not separately supplied. It remains a category input.
    if pd.isna(row.get("histology")) and patient.get("cancer_type"):
        row["histology"] = patient["cancer_type"]
    frame = pd.DataFrame([row])
    for c in nums: frame[c] = pd.to_numeric(frame[c], errors="coerce")
    for c in cats: frame[c] = frame[c].where(frame[c].notna(), "Unknown").astype(object)
    output={}
    for task, label in CLINICAL_LABELS.items():
        task_bundle=bundle["models"][task]
        model=task_bundle["model"]
        probability=float(model.predict_proba(frame)[:,1][0])
        threshold=float(task_bundle["threshold"])
        # Occlusion explanations mirror the supplied original implementation.
        reasons=[]
        for feature in features:
            altered=frame.copy()
            altered[feature]=np.nan if feature in nums else "Unknown"
            changed=float(model.predict_proba(altered)[:,1][0])
            shift=probability-changed
            reasons.append({"feature":feature,"value":None if pd.isna(frame.iloc[0][feature]) else str(frame.iloc[0][feature]),
                            "effect":"raises" if shift>0 else "lowers","probability_shift":round(shift,4)})
        reasons=sorted(reasons,key=lambda x:abs(x["probability_shift"]),reverse=True)[:4]
        output[task]={"label":label,"historical_treatment_probability":round(probability,4),
                      "predicted_historical_treatment_pattern":bool(probability>=threshold),
                      "decision_threshold":round(threshold,3),"supporting_factors":reasons}
    return output


def _genomic_evidence_ranking(alterations: list[tuple[str,str]]) -> dict:
    if not alterations:
        return {"matched_alterations":[],"unmatched_alterations":[],"ranked_treatments":[],
                "note":"No genomic alterations were supplied."}
    df=pd.read_csv(EVIDENCE_PATH, low_memory=False)
    for col in ["gene","variant","therapies","evidence_id","evidence_level","significance","evidence_direction","citation","disease"]:
        df[col]=df[col].fillna("").astype(str).str.strip()
    df["gene_clean"]=df["gene"].str.upper().str.strip()
    df["variant_clean"]=df["variant"].str.upper().str.strip()
    matched_parts=[]; matched=[]; unmatched=[]
    for gene,variant in alterations:
        m=df[(df.gene_clean==gene)&(df.variant_clean==variant)].copy()
        if m.empty: unmatched.append(f"{gene}:{variant}")
        else:
            matched.append(f"{gene}:{variant}")
            m["input_alteration"]=f"{gene}:{variant}"
            matched_parts.append(m)
    if not matched_parts:
        return {"matched_alterations":matched,"unmatched_alterations":unmatched,"ranked_treatments":[],
                "note":"No exact gene-variant matches found in the supplied CIViC-derived dataset. No treatment ranking can be generated."}
    all_matches=pd.concat(matched_parts,ignore_index=True)
    def norm_therapy(value):
        drugs=[x.strip() for x in str(value).split(",") if x.strip()]
        return " + ".join(sorted(set(drugs),key=str.lower))
    all_matches["normalized_therapy"]=all_matches.therapies.apply(norm_therapy)
    records=all_matches.drop_duplicates(subset=["evidence_id","normalized_therapy"]).copy()
    level_order={"A":5,"B":4,"C":3,"D":2,"E":1}
    records["level_value"]=records.evidence_level.map(level_order).fillna(0)
    results=[]
    for therapy, group in records.groupby("normalized_therapy"):
        sens=group[(group.significance=="Sensitivity/Response")&(group.evidence_direction=="Supports")]
        resist=group[(group.significance=="Resistance")&(group.evidence_direction=="Supports")]
        notsup=group[group.evidence_direction=="Does Not Support"]
        citations=sorted(set(x for x in group.citation if x))
        levels=sorted(set(x for x in group.evidence_level if x))
        results.append({"treatment":therapy,
          "associated_alterations":sorted(set(group.input_alteration)),
          "sensitivity_evidence_records":int(sens.evidence_id.nunique()),
          "resistance_evidence_records":int(resist.evidence_id.nunique()),
          "does_not_support_records":int(notsup.evidence_id.nunique()),
          "total_unique_evidence_records":int(group.evidence_id.nunique()),
          "best_evidence_level":max(group.level_value),
          "average_evidence_rating":None if pd.to_numeric(group.rating,errors="coerce").dropna().empty else round(float(pd.to_numeric(group.rating,errors="coerce").mean()),3),
          "evidence_levels":levels,
          "status":"CONFLICTING EVIDENCE" if len(sens)>0 and len(resist)>0 else "SENSITIVITY/RESPONSE EVIDENCE" if len(sens)>0 else "RESISTANCE EVIDENCE" if len(resist)>0 else "NO SUPPORTING SENSITIVITY EVIDENCE",
          "citations":citations})
    results.sort(key=lambda x:(-x["sensitivity_evidence_records"],x["resistance_evidence_records"],-x["best_evidence_level"],-(x["average_evidence_rating"] or -1)))
    for i,item in enumerate(results,1): item["research_evidence_rank"]=i
    return {"matched_alterations":matched,"unmatched_alterations":unmatched,"ranked_treatments":results,
            "ranking_method":"Transparent CIViC evidence aggregation and sorting; not an ML treatment-benefit prediction or clinical suitability score."}


def _response_prediction(gene_expression: Any) -> dict:
    if gene_expression is None:
        return {"available":False,"status":"not_run","reason":"No 12,548-feature gene-expression matrix was supplied."}
    try:
        # Loading may fail if scikit-learn differs from the model's save version.
        response_model=joblib.load(RESPONSE_PATH)
        if isinstance(gene_expression, dict): frame=pd.DataFrame([gene_expression])
        elif isinstance(gene_expression, pd.DataFrame): frame=gene_expression.copy()
        else: return {"available":False,"status":"invalid_input","reason":"gene_expression must be a dict or pandas DataFrame."}
        expected=list(response_model.feature_names_in_)
        missing=[x for x in expected if x not in frame.columns]
        if missing:
            return {"available":False,"status":"missing_features","reason":f"{len(missing)} required gene-expression features are missing.","missing_feature_examples":missing[:10]}
        frame=frame.loc[:,expected]
        pred=response_model.predict(frame)[0]
        probs=response_model.predict_proba(frame)[0]
        return {"available":True,"status":"predicted","predicted_class":str(pred),
                "class_probabilities":{str(k):round(float(v),4) for k,v in zip(response_model.classes_,probs)},
                "scope_warning":"This is the supplied RD/pCR model for its represented neoadjuvant chemotherapy context. It does not compare drugs or predict response to a named treatment."}
    except Exception as exc:
        return {"available":False,"status":"load_or_prediction_error","reason":f"Response model could not run in this environment: {type(exc).__name__}: {exc}",
                "required_model_scikit_learn_version":"1.10.0 (as recorded in the original model requirements)",
                "scope_warning":"No response prediction has been generated."}


def predict_integrated(patient: dict, gene_expression: Any=None) -> dict:
    """Run the compatible existing components and return a transparent report."""
    if not isinstance(patient,dict): raise TypeError("patient must be a dictionary")
    alterations=_normalise_alterations(patient)
    clinical=_clinical_prediction(patient)
    genomic=_genomic_evidence_ranking(alterations)
    response=_response_prediction(gene_expression)
    er=str(patient.get("er", "")).strip().lower(); pr=str(patient.get("pr", "")).strip().lower(); her2=str(patient.get("her2", "")).strip().lower()
    hr_positive=er=="positive" or pr=="positive"
    category_flags={
      "chemotherapy":{"source":"clinical historical-pattern ML model","predicted_historical_pattern":clinical["chemotherapy"]["predicted_historical_treatment_pattern"]},
      "hormone_therapy":{"source":"clinical historical-pattern ML model","predicted_historical_pattern":clinical["hormone_therapy"]["predicted_historical_treatment_pattern"],"receptor_context":"ER and/or PR positive" if hr_positive else "Not identified as ER/PR positive from supplied status"},
      "HER2_targeted_therapy":{"source":"rule-based receptor flag; not learned by supplied model","eligibility_flag":"HER2 positive" if her2=="positive" else "not flagged from supplied HER2 status"},
      "other_targeted_therapy":{"source":"CIViC evidence matches; not patient-benefit prediction","candidate_count":len(genomic.get("ranked_treatments",[]))},
      "immunotherapy":{"status":"not_supported_by_existing_models","reason":"The supplied models do not contain a trained immunotherapy prediction task or the required PD-L1/TMB/MSI-labelled treatment outcomes."}}
    flags=[]
    if hr_positive: flags.append("ER and/or PR positive: endocrine-therapy context flag (not a prescription).")
    if her2=="positive": flags.append("HER2-positive status: HER2-targeted therapy review flag (not a learned prediction).")
    if _truthy_mutation(patient.get("pik3ca_mutated")): flags.append("PIK3CA alteration flag supplied; clinical indication depends on disease setting and full eligibility criteria.")
    if _truthy_mutation(patient.get("brca1_mutated")) or _truthy_mutation(patient.get("brca2_mutated")): flags.append("BRCA alteration flag supplied; PARP-inhibitor eligibility requires variant classification and clinical context.")
    not_used=[k for k in ["previous_treatment_history","medical_history","kidney_function","liver_function","er_expression","pr_expression","her2_expression","ki67","ca15_3"] if patient.get(k) is not None]
    return {
      "system":"Integrated Breast Cancer Research Model (existing-model integration)",
      "clinical_historical_pattern_predictions":clinical,
      "treatment_category_assessment":category_flags,
      "genomic_evidence_prioritization":genomic,
      "gene_expression_response_prediction":response,
      "rule_based_context_flags":flags,
      "provided_fields_not_used_by_any_existing_trained_model":not_used,
      "confidence_interpretation":{
        "clinical_probabilities":"Probabilities estimate historical treatment receipt in the supplied METABRIC cohort, not probability of benefit.",
        "genomic_ranking":"No patient-specific probability or confidence score is produced; ranks reflect counts and properties of matched evidence records.",
        "response_probabilities":"Only returned if the gene-expression model loads and the complete feature vector is supplied; probabilities concern RD/pCR in its studied context."},
      "clinical_safety_notice":"Research-only integration. Not a diagnosis, prescription, treatment recommendation, or substitute for an oncologist. Historical treatment receipt, CIViC evidence counts, receptor flags and pCR/RD classification are different tasks and must not be interpreted as one unified treatment-benefit probability."
    }


def main():
    import argparse
    parser=argparse.ArgumentParser(description="Run integrated existing breast-cancer research models")
    parser.add_argument("patient_json",help="Path to patient input JSON")
    parser.add_argument("--expression-csv",help="Optional one-row CSV containing all 12,548 gene-expression features")
    parser.add_argument("--output",default="integrated_report.json",help="Output JSON path")
    args=parser.parse_args()
    patient=json.loads(Path(args.patient_json).read_text(encoding="utf-8"))
    expression=pd.read_csv(args.expression_csv) if args.expression_csv else None
    result=predict_integrated(patient,expression)
    Path(args.output).write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(result,indent=2,ensure_ascii=False))
    print(f"\nSaved report: {args.output}")

if __name__=="__main__": main()
