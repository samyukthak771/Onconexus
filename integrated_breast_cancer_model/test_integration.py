import unittest
from integrated_model import predict_integrated, _normalise_alterations

class IntegrationTests(unittest.TestCase):
    def test_alteration_parsing(self):
        self.assertEqual(_normalise_alterations({"genomic_alterations":"BRCA1:Loss-of-function, PIK3CA:E545K"}),
                         [("BRCA1","LOSS-OF-FUNCTION"),("PIK3CA","E545K")])
    def test_full_example(self):
        import json
        from pathlib import Path
        patient=json.loads(Path("example_patient.json").read_text(encoding="utf-8"))
        result=predict_integrated(patient)
        self.assertIn("chemotherapy",result["clinical_historical_pattern_predictions"])
        self.assertIn("ranked_treatments",result["genomic_evidence_prioritization"])
        self.assertIn("gene_expression_response_prediction",result)

if __name__=="__main__": unittest.main()
