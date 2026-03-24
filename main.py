import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# 1. Load data
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# 2. Combine data (biar preprocessing konsisten)
full = pd.concat([train, test], sort=False)

# 3. Feature Engineering 🔥

# Sex → angka
full["Sex"] = full["Sex"].map({"male": 0, "female": 1})

# Family size
full["FamilySize"] = full["SibSp"] + full["Parch"] + 1

# IsAlone
full["IsAlone"] = (full["FamilySize"] == 1).astype(int)

# Title dari nama (POWERFUL)
full["Title"] = full["Name"].str.extract(' ([A-Za-z]+)\.', expand=False)

# Simplify title
full["Title"] = full["Title"].replace(
    ['Lady', 'Countess','Capt','Col','Don','Dr','Major','Rev','Sir','Jonkheer','Dona'],
    'Rare'
)
full["Title"] = full["Title"].replace(['Mlle','Ms'], 'Miss')
full["Title"] = full["Title"].replace('Mme', 'Mrs')

# Encode Title
title_map = {"Mr":1, "Miss":2, "Mrs":3, "Master":4, "Rare":5}
full["Title"] = full["Title"].map(title_map)

# Isi Age berdasarkan Title
full["Age"] = full.groupby("Title")["Age"].transform(lambda x: x.fillna(x.median()))

# Fare
full["Fare"].fillna(full["Fare"].median(), inplace=True)

# Embarked
full["Embarked"].fillna(full["Embarked"].mode()[0], inplace=True)
full["Embarked"] = full["Embarked"].map({"S":0, "C":1, "Q":2})

# 4. Split lagi
train = full[full["Survived"].notnull()]
test = full[full["Survived"].isnull()]

# 5. Fitur final
features = [
    "Pclass", "Sex", "Age", "Fare",
    "Embarked", "FamilySize", "IsAlone", "Title"
]

X = train[features]
y = train["Survived"].astype(int)
X_test = test[features]

# 6. Model lebih optimal
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=7,
    min_samples_split=5,
    random_state=1
)

model.fit(X, y)

# 7. Prediksi
predictions = model.predict(X_test)

# 8. Submission
output = pd.DataFrame({
    "PassengerId": test["PassengerId"].astype(int),
    "Survived": predictions.astype(int)
})

output.to_csv("submission.csv", index=False)

print("Submission siap 🚀")