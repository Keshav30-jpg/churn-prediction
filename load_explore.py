
import pandas as pd

df = pd.read_csv("churnguard_data.csv")

print("Shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumn info:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nChurn value counts:")
print(df["Churn"].value_counts())

print("\nUnique Contract values:")
print(df["Contract"].unique())



import pandas as pd

df = pd.read_csv("churnguard_data.csv")

df.drop(columns=["customerID"], inplace=True)
df.drop_duplicates(inplace=True)

df["gender"] = df["gender"].str.strip()
df["PaymentMethod"] = df["PaymentMethod"].str.strip()

# FIX 7: All three columns standardised
df["Churn"] = df["Churn"].str.strip().str.title()
df["PhoneService"] = df["PhoneService"].str.strip().str.title()
df["PaperlessBilling"] = df["PaperlessBilling"].str.strip().str.title()

contract_map = {
    "month-to-month": "Month-to-month",
    "monthly": "Month-to-month",
    "month to month": "Month-to-month",
    "one year": "One year",
    "1 year": "One year",
    "two year": "Two year",
    "2 year": "Two year",
}

df["Contract"] = df["Contract"].str.strip().str.lower().map(contract_map)

internet_map = {
    "dsl": "DSL",
    "fiber optic": "Fiber optic",
    "fiberoptic": "Fiber optic",
    "fibre optic": "Fiber optic",
    "no": "No",
    "none": "No",
}
df["InternetService"] = df["InternetService"].str.strip().str.lower().map(internet_map)


df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

df = df[df["tenure"] > 0]
df = df[(df["MonthlyCharges"] >= 10) & (df["MonthlyCharges"] <= 200)]

df["MonthlyCharges"].fillna(df["MonthlyCharges"].mean(), inplace=True)
df["TotalCharges"].fillna(df["TotalCharges"].mean(), inplace=True)
df["tenure"].fillna(round(df["tenure"].median()), inplace=True)

print("Cleaned shape:", df.shape)
print("\nMissing values after cleaning:")
print(df.isnull().sum())



import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("churnguard_data.csv")
df.drop(columns=["customerID"], inplace=True)
df.drop_duplicates(inplace=True)
df["gender"] = df["gender"].str.strip()
df["PaymentMethod"] = df["PaymentMethod"].str.strip()
df["Churn"] = df["Churn"].str.strip().str.title()          # FIX 1 & 7
df["PhoneService"] = df["PhoneService"].str.strip().str.title()
df["PaperlessBilling"] = df["PaperlessBilling"].str.strip().str.title()
contract_map = {"month-to-month":"Month-to-month","monthly":"Month-to-month","month to month":"Month-to-month","one year":"One year","1 year":"One year","two year":"Two year","2 year":"Two year"}
df["Contract"] = df["Contract"].str.strip().str.lower().map(contract_map)  # FIX 2
internet_map = {"dsl":"DSL","fiber optic":"Fiber optic","fiberoptic":"Fiber optic","fibre optic":"Fiber optic","no":"No","none":"No"}
df["InternetService"] = df["InternetService"].str.strip().str.lower().map(internet_map)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df[df["tenure"] > 0]
df = df[(df["MonthlyCharges"] >= 10) & (df["MonthlyCharges"] <= 200)]
df["MonthlyCharges"].fillna(df["MonthlyCharges"].mean(), inplace=True)
df["TotalCharges"].fillna(df["TotalCharges"].mean(), inplace=True)
df["tenure"].fillna(round(df["tenure"].median()), inplace=True)

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})        

cat_cols = ["gender", "PhoneService", "InternetService",
            "Contract", "PaperlessBilling", "PaymentMethod"]
df = pd.get_dummies(df, columns=cat_cols, drop_first=True) 

X = df.drop(columns=["Churn"])                             
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Stay", "Churn"]))



import pandas as pd
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("churnguard_data.csv")
df.drop(columns=["customerID"], inplace=True)
df.drop_duplicates(inplace=True)
df["gender"] = df["gender"].str.strip()
df["PaymentMethod"] = df["PaymentMethod"].str.strip()
df["Churn"] = df["Churn"].str.strip().str.title()          
df["PhoneService"] = df["PhoneService"].str.strip().str.title()
df["PaperlessBilling"] = df["PaperlessBilling"].str.strip().str.title()
contract_map = {"month-to-month":"Month-to-month","monthly":"Month-to-month","month to month":"Month-to-month","one year":"One year","1 year":"One year","two year":"Two year","2 year":"Two year"}
df["Contract"] = df["Contract"].str.strip().str.lower().map(contract_map)  
internet_map = {"dsl":"DSL","fiber optic":"Fiber optic","fiberoptic":"Fiber optic","fibre optic":"Fiber optic","no":"No","none":"No"}
df["InternetService"] = df["InternetService"].str.strip().str.lower().map(internet_map)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df[df["tenure"] > 0]
df = df[(df["MonthlyCharges"] >= 10) & (df["MonthlyCharges"] <= 200)]
df["MonthlyCharges"].fillna(df["MonthlyCharges"].mean(), inplace=True)
df["TotalCharges"].fillna(df["TotalCharges"].mean(), inplace=True)
df["tenure"].fillna(round(df["tenure"].median()), inplace=True)

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})        

features = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Contract"]

contract_order = {"Month-to-month": 0, "One year": 1, "Two year": 2}
df["Contract"] = df["Contract"].map(contract_order)

X = df[features]
y = df["Churn"]

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

print("\n--- Customer Churn Prediction Tool ---")
tenure = int(input("Enter tenure (months): "))
monthly = float(input("Enter Monthly Charges: "))
total = float(input("Enter Total Charges: "))
senior = int(input("Senior Citizen? (1 = Yes, 0 = No): "))
contract = int(input("Contract type (0 = Month-to-month, 1 = One year, 2 = Two year): "))

customer = [[tenure, monthly, total, senior, contract]]
prediction = model.predict(customer)

if prediction[0] == 1:
    print("\nPrediction: This customer is likely to CHURN.")
else:
    print("\nPrediction: This customer is likely to STAY.")