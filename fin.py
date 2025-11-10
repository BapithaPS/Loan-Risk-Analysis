import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import classification_report

# Load and preprocess data
df = pd.read_excel(r"D:\loan\records.xlsx")
print(df.head())

# Clean amount column
df['Amount (₹)'] = df['Amount (₹)'].astype(str).str.replace(',', '').astype(float)

# Encode target
y = df['Risk_Label'].map({'Eligible': 1, 'Ineligible': 0})

# Prepare features
X = df.drop(columns=['Risk_Label', 'Name', 'Loan_ID', 'PAN'])
X = pd.get_dummies(X, columns=['Loan_Type'], drop_first=True)
X = X.fillna(X.mean())

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("Data splitting complete. You now have X_train, X_test, y_train, and y_test.")

# Train classification model
clf_model = LogisticRegression(max_iter=1000)
clf_model.fit(X_train, y_train)
print("Classification model training complete.")

# Train regression model to predict loan amount
reg_model = RandomForestRegressor()
reg_model.fit(X_train, df.loc[y_train.index, 'Amount (₹)'])
print("Regression model training complete.")

# Input client data
print("\n--- Enter Client Details ---")
name = input("Enter client name: ")
amt = float(input("Enter loan amount: "))
rate = float(input("Enter rate of interest (%): "))
cibil = int(input("Enter CIBIL score: "))
dti = float(input("Enter DTI rate (%): "))
dpd = int(input("Enter DPD: "))
eff = float(input("Enter rate of Efficiency (%): "))
pr = int(input("Enter PAR30 Value: "))
t = int(input("Enter number of months (tenure): "))
tl = int(input("Enter number of loans taken: "))
lpaid = int(input("Enter number of loans paid: "))
lpending = int(input("Enter number of loans pending: "))
ltype = input("Enter the loan type: ")

# Prepare input DataFrame
client_data = {
    'Amount (₹)': amt,
    'Rate (%)': rate,
    'CIBIL': cibil,
    'DTI (%)': dti,
    'DPD': dpd,
    'Efficiency (%)': eff,
    'PAR30': pr,
    'Tenure (mo)': t,
    'Total_Loans': tl,
    'Loans_Paid': lpaid,
    'Loans_Pending': lpending,
    f'Loan_Type_{ltype}': 1
}

new_df = pd.DataFrame([client_data])
for col in X.columns:
    if col not in new_df.columns:
        new_df[col] = 0
new_df = new_df[X.columns]

# Predict eligibility
prediction = clf_model.predict(new_df)[0]
probability = clf_model.predict_proba(new_df)[0][1]

# suggested loan amount
base_amt = reg_model.predict(new_df)[0]
suggested_amt = base_amt * probability

# EMI
monthly_rate = rate / 12 / 100
months = t
emi = suggested_amt * monthly_rate * (1 + monthly_rate)**months / ((1 + monthly_rate)**months - 1)

# Output results
if prediction == 1:
    n = "Eligible"
else:
    n = "Ineligible"

print("\n" + name + " is " + n + " for loan")
print("Probability of being Eligible: " , round(probability * 100,2) , "%")
print("Base predicted amount:", base_amt)
print("Eligibility probability:", round(probability,2))
print("At an interest rate of " ,(rate) ," % over " , (t), " months")
print("Estimated Monthly EMI: ₹" ,(emi))