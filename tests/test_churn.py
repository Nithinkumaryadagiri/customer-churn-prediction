import unittest
from src.churn import make_customers,ChurnModel,evaluate
class T(unittest.TestCase):
    def setUp(self):
        rows=make_customers(800); self.model=ChurnModel().fit(rows[:600]); self.test=rows[600:]
    def test_metrics(self):
        m=evaluate(self.model,self.test); self.assertGreater(m["accuracy"],0.65); self.assertGreater(m["f1"],0.4)
    def test_at_risk_higher(self):
        loyal={"tenure_months":60,"monthly_charges":45,"support_tickets":0,"usage_score":90,"contract_month_to_month":0}
        risky={"tenure_months":3,"monthly_charges":110,"support_tickets":5,"usage_score":15,"contract_month_to_month":1}
        self.assertGreater(self.model.predict_proba(risky),self.model.predict_proba(loyal))
    def test_band(self):
        self.assertIn(self.model.risk_band(self.test[0]),{"low","medium","high"})
if __name__=="__main__": unittest.main()
