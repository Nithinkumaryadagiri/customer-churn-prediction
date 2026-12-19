"""Customer churn prediction: logistic regression from scratch on synthetic data."""
import math, random
FEATURES=["tenure_months","monthly_charges","support_tickets","usage_score","contract_month_to_month"]
def make_customers(n=1000,seed=42):
    rng=random.Random(seed); rows=[]
    for _ in range(n):
        tenure=rng.randint(1,72); charges=round(rng.uniform(20,120),2); tickets=rng.randint(0,6)
        usage=round(rng.uniform(0,100),1); mtm=1 if rng.random()<0.45 else 0
        logit=-1.2-0.04*tenure+0.02*charges+0.45*tickets-0.03*usage+1.1*mtm
        p=1/(1+math.exp(-logit)); churn=1 if rng.random()<p else 0
        rows.append({"tenure_months":tenure,"monthly_charges":charges,"support_tickets":tickets,"usage_score":usage,"contract_month_to_month":mtm,"churn":churn})
    return rows
def _vec(r): return [float(r[f]) for f in FEATURES]
class ChurnModel:
    def fit(self,rows,epochs=600,lr=0.1):
        X=[_vec(r) for r in rows]; y=[r["churn"] for r in rows]
        self.means=[sum(c)/len(c) for c in zip(*X)]; self.stds=[(sum((v-m)**2 for v in c)/len(c))**0.5 or 1 for c,m in zip(zip(*X),self.means)]
        Z=[[(v-m)/s for v,m,s in zip(x,self.means,self.stds)] for x in X]
        w=[0.0]*len(FEATURES); b=0.0
        for _ in range(epochs):
            gw=[0.0]*len(w); gb=0.0
            for z,yi in zip(Z,y):
                p=1/(1+math.exp(-(sum(a*c for a,c in zip(w,z))+b))); e=p-yi
                for i in range(len(w)): gw[i]+=e*z[i]
                gb+=e
            for i in range(len(w)): w[i]-=lr*gw[i]/len(Z)
            b-=lr*gb/len(Z)
        self.weights=w; self.bias=b; return self
    def predict_proba(self,row):
        z=[(float(row[f])-m)/s for f,m,s in zip(FEATURES,self.means,self.stds)]
        return 1/(1+math.exp(-(sum(a*c for a,c in zip(self.weights,z))+self.bias)))
    def predict(self,row,threshold=0.5): return 1 if self.predict_proba(row)>=threshold else 0
    def risk_band(self,row):
        p=self.predict_proba(row); return "high" if p>=0.7 else "medium" if p>=0.4 else "low"
def evaluate(model,rows):
    tp=fp=tn=fn=0
    for r in rows:
        pred=model.predict(r)
        if pred and r["churn"]: tp+=1
        elif pred: fp+=1
        elif r["churn"]: fn+=1
        else: tn+=1
    acc=(tp+tn)/len(rows); prec=tp/(tp+fp) if tp+fp else 0; rec=tp/(tp+fn) if tp+fn else 0
    f1=2*prec*rec/(prec+rec) if prec+rec else 0
    return {"accuracy":round(acc,4),"precision":round(prec,4),"recall":round(rec,4),"f1":round(f1,4),"tp":tp,"fp":fp,"tn":tn,"fn":fn}
