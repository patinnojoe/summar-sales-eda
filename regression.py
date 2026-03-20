
import os
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression
from sklearn.metrics  import accuracy_score, confusion_matrix

path = '/Users/pro2020/projects/python/summar-sales-EDA/data/raw/'
file_name = "insurance_claims_dataset.csv"

dataset = pd.read_csv(os.path.join(path, file_name))
label = LabelEncoder()
# gender 1 for male 0 for female
label.fit(dataset.Gender.drop_duplicates())
dataset.Gender = label.transform(dataset.Gender)

# smoking 1 for smoking 0 for no smoking
label.fit(dataset.Smoking.drop_duplicates())
dataset.Smoking = label.transform(dataset.Smoking)

# diabets, 0 for no diabtes 1 for diabetes
label.fit(dataset.Diabetes.drop_duplicates())
dataset.Diabetes = label.transform(dataset.Diabetes)

#claim status approve 0, denied 1
label.fit(dataset.Claim_Status.drop_duplicates())
dataset.Claim_Status = label.transform(dataset.Claim_Status)

print(dataset.head())