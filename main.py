import warnings as aws_url_environment_1
aws_url_environment_1.filterwarnings("ignore")
import pandas as aws_url_environment_2
import urllib.parse as aws_url_environment_parse
import tldextract as aws_url_environment_4
from sklearn.model_selection import train_test_split as aws_url_environment_tts
import time as aws_url_environment_5
from sklearn.metrics import classification_report as aws_url_environment_6
from sklearn.tree import DecisionTreeClassifier as aws_url_environment_A1
from sklearn.ensemble import RandomForestClassifier as aws_url_environment_A2
from sklearn.ensemble import AdaBoostClassifier as aws_url_environment_A3
from sklearn.ensemble import GradientBoostingClassifier as aws_url_environment_A4
from xgboost import XGBClassifier as aws_url_environment_A5
from sklearn.neural_network import MLPClassifier as aws_url_environment_A6
import joblib as aws_url_environment_9

# legitimate urls
leg_aws_url_environment = aws_url_environment_2.read_csv(r'data\1.Benign_list_big_final.csv', nrows=5000)
print(leg_aws_url_environment)
leg_aws_url_environment.columns= ['URL_INPUT']
leg_aws_url_environment['OUTPUT'] = 0

# illegitimate urls
illeg_aws_url_environment = aws_url_environment_2.read_csv(r'data\2.online-valid.csv', usecols=['url'], nrows=5000)
print("\n\n",illeg_aws_url_environment)
illeg_aws_url_environment.columns= ['URL_INPUT']

illeg_aws_url_environment['OUTPUT'] = 1
aws_url_environment = aws_url_environment_2.concat([leg_aws_url_environment, illeg_aws_url_environment], axis = 0)
print("\nMerged Data Frame for AWS:\n",aws_url_environment)
print("\nAWS Target:\n",aws_url_environment['OUTPUT'].value_counts())
# 0- Legitimate, 1- Illegitimate
print("\n")
print("Null Values for AWS:",aws_url_environment.isnull().values.sum())
print("Duplicate Rows for AWS:",aws_url_environment[aws_url_environment.duplicated()])

aws_url_environment.groupby('OUTPUT').size().plot(kind='pie', title='URLs type', autopct='%1.0f%%')
aws_url_environment.to_csv(r'data\merged_url_data.csv', index=False)
aws_url_environment = aws_url_environment_2.read_csv('data\merged_url_data.csv')

## function definition
def aws_url_environment_FE(FE_url):
    extracted = {}
    parsed = aws_url_environment_parse.urlparse(FE_url)
    extracted['count of subdomains'] = len(parsed.netloc.split('.'))
    extracted['len of subdomains'] = len(aws_url_environment_4.extract(parsed.netloc).subdomain)
    extracted['len of domains'] = len(aws_url_environment_4.extract(parsed.netloc).registered_domain)
    extracted['len of paths'] = len(parsed.path)
    extracted['len of queries'] = len(parsed.query)
    extracted['len of urls'] = len(FE_url)
    extracted['path of depth'] = parsed.path.count('/')
    return extracted

extracted_Frame = aws_url_environment_2.DataFrame()

for tttt in list(range(aws_url_environment.shape[0])):
    url_input = aws_url_environment.iloc[tttt]['URL_INPUT']
    fetched = aws_url_environment_FE(url_input)
    new_fetched = aws_url_environment_2.DataFrame(fetched, index = [tttt])
    extracted_Frame = aws_url_environment_2.concat([extracted_Frame, new_fetched])
extracted_Frame

#  resultant dataframe with features of urls and corresponding output
extracted_Frame['OUTPUT']= aws_url_environment['OUTPUT']
aws_url_environment = extracted_Frame

# info: 0- Legitimate, 1- Phishing
I_aws_url_environment = aws_url_environment.drop('OUTPUT',axis=1)
O_aws_url_environment = aws_url_environment['OUTPUT']

# Train Test Split
It_aws_url_environment, Is_aws_url_environment, Ot_aws_url_environment, Os_aws_url_environment = aws_url_environment_tts(I_aws_url_environment, O_aws_url_environment, test_size = 0.2, random_state= 26)

# Tree-based algorithms
# Decision tree
aws_url_VV_dt = aws_url_environment_A1()
TT1 = aws_url_environment_5.time()
aws_url_VV_dt.fit(It_aws_url_environment, Ot_aws_url_environment)
TT2 = aws_url_environment_5.time()
print('****************** Decision Tree ********************')
print("\n Training Speed for Decision Tree Algorithm === ", TT2-TT1,"\n")
TT1 = aws_url_environment_5.time()
Op_aws_url_environment = aws_url_VV_dt.predict(Is_aws_url_environment)
print(aws_url_environment_6(Os_aws_url_environment, Op_aws_url_environment))
TT2 = aws_url_environment_5.time()
print("\n Testing Speed for Decision Tree Algorithm === ", TT2-TT1,"\n")

# Random Forest
aws_url_VV_rf = aws_url_environment_A2()
TT1 = aws_url_environment_5.time()
aws_url_VV_rf.fit(It_aws_url_environment, Ot_aws_url_environment)
TT2 = aws_url_environment_5.time()
print('****************** Random Forest ********************')
print("\n Training Speed for Random Forest Algorithm === ", TT2-TT1,"\n")
TT1 = aws_url_environment_5.time()
Op_aws_url_environment = aws_url_VV_rf.predict(Is_aws_url_environment)
print(aws_url_environment_6(Os_aws_url_environment, Op_aws_url_environment))
TT2 = aws_url_environment_5.time()
print("\n Testing Speed for Random Forest Algorithm === ", TT2-TT1,"\n")

# Boosting algorithms
# 1.Adaboost
aws_url_VV_ada = aws_url_environment_A3()
TT1 = aws_url_environment_5.time()
aws_url_VV_ada.fit(It_aws_url_environment, Ot_aws_url_environment)
TT2 = aws_url_environment_5.time()
print('****************** Adaboost Algorithm ********************')
print("\n Training Speed for Adaboost Algorithm === ", TT2-TT1,"\n")
TT1 = aws_url_environment_5.time()
Op_aws_url_environment = aws_url_VV_ada.predict(Is_aws_url_environment)
print(aws_url_environment_6(Os_aws_url_environment, Op_aws_url_environment))
TT2 = aws_url_environment_5.time()
print("\n Testing Speed for Adaboost Algorithm === ", TT2-TT1,"\n")

# 2.Gradient boost
aws_url_VV_gb = aws_url_environment_A4()
TT1 = aws_url_environment_5.time()
aws_url_VV_gb.fit(It_aws_url_environment, Ot_aws_url_environment)
TT2 = aws_url_environment_5.time()
print('****************** Gradient Boost Algorithm ********************')
print("\n Training Speed for Gradient Boost Algorithm === ", TT2-TT1,"\n")
TT1 = aws_url_environment_5.time()
Op_aws_url_environment = aws_url_VV_gb.predict(Is_aws_url_environment)
print(aws_url_environment_6(Os_aws_url_environment, Op_aws_url_environment))
TT2 = aws_url_environment_5.time()
print("\n Testing Speed for Gradient Boost Algorithm === ", TT2-TT1,"\n")


# XGB Classifier
aws_url_VV_xgb = aws_url_environment_A5()
TT1 = aws_url_environment_5.time()
aws_url_VV_xgb.fit(It_aws_url_environment, Ot_aws_url_environment)
TT2 = aws_url_environment_5.time()
print('****************** XGBoost Algorithm ********************')
print("\n Training Speed for XGB Classifier === ", TT2-TT1,"\n")
TT1 = aws_url_environment_5.time()
Op_aws_url_environment = aws_url_VV_xgb.predict(Is_aws_url_environment)
print(aws_url_environment_6(Os_aws_url_environment, Op_aws_url_environment))
TT2 = aws_url_environment_5.time()
print("\n Testing Speed for XGB Classifier === ", TT2-TT1,"\n")

# Neural Network
# MLP
aws_url_VV_mlp = aws_url_environment_A6()
TT1 = aws_url_environment_5.time()
aws_url_VV_mlp.fit(It_aws_url_environment, Ot_aws_url_environment)
TT2 = aws_url_environment_5.time()
print('****************** MLP Algorithm ********************')
print("\n Training Speed for MLP Algorithm === ", TT2-TT1,"\n")
TT1 = aws_url_environment_5.time()
Op_aws_url_environment = aws_url_VV_mlp.predict(Is_aws_url_environment)
print(aws_url_environment_6(Os_aws_url_environment, Op_aws_url_environment))
TT2 = aws_url_environment_5.time()
print("\n Testing Speed for MLP Algorithm === ", TT2-TT1,"\n")

# Inference:  Comparatively both the tree based models are best. So saving one of the tree based models(DT classifier)
# saving the model_file
MMM = aws_url_environment_9.dump(aws_url_VV_dt, 'decision_tree_model.sav')
