from src.churn import make_customers,ChurnModel,evaluate,FEATURES
rows=make_customers(1200); train,test=rows[:900],rows[900:]
model=ChurnModel().fit(train)
print("Churn rate:",round(sum(r["churn"] for r in rows)/len(rows),3))
print("Test metrics:",evaluate(model,test))
print("Weights:",dict(zip(FEATURES,[round(w,3) for w in model.weights])))
for label,row in [("loyal", {"tenure_months":60,"monthly_charges":45,"support_tickets":0,"usage_score":90,"contract_month_to_month":0}),("at-risk",{"tenure_months":3,"monthly_charges":110,"support_tickets":5,"usage_score":15,"contract_month_to_month":1})]:
    print(label,round(model.predict_proba(row),3),model.risk_band(row))
