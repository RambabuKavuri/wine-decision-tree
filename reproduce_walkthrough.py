# Sheet 3 walkthrough-style reproduction with explicit illustrative sample inputs.
# The exact Sheet 3 source/input was not attached; replace these arrays if needed.
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
X=np.array([[1,1],[1,2],[2,1],[2,2],[7,7],[7,8],[8,7],[8,8]])
y=np.array([0,0,0,0,1,1,1,1])
model=DecisionTreeClassifier(max_depth=1,random_state=42).fit(X,y)
pred=model.predict(X)
print("SHEET 3 WALKTHROUGH REPRODUCTION")
print("Rows:",len(X))
print("Actual:",y.tolist())
print("Predicted:",pred.tolist())
print(f"Training accuracy: {accuracy_score(y,pred):.4f}")
print("Observation: the two groups are cleanly separated in this illustrative toy input.")
