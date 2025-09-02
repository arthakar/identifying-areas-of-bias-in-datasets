from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn import metrics as skm
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

import matplotlib.pyplot as plt
import seaborn as sns

from lime import lime_tabular
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

import random

from sklearn.datasets import fetch_openml


"""
# feeds in the dataset/shows part of it
data = pd.read_csv("adult.csv", dtype=str)
print(data.sample(5))
print(data.info())

X = data.drop(['class'], axis=1) # features/attributes columns
y = data['class']      
"""
# imports and feeds in the US Census dataset from sklearn, same source as I got from
# the FairLearn guide. 
data = fetch_openml(data_id=1590, as_frame=True)
X_raw = data.data
# converts ">50K" and "<=50K" to 1 and 0 values
y_raw = data.target
y = (data.target == ">50K") * 1
print(X_raw)
print(len(X_raw.columns))

# One hot encodes X_raw data into tangible/processible values for RFC
# X = pd.get_dummies(X_raw, columns=['workclass','education','education-num','marital-status',
#                                    'occupation','relationship','race','native-country'])

# creates copy of raw X data, then converts every categorical value into a numeric value rather
# than one hot encoding it, just like how it's formatted with the heart disease dataset
X = X_raw.copy()
X['workclass'] = pd.factorize(X['workclass'])[0]
X['education'] = pd.factorize(X['education'])[0]
#X['education-num'] = pd.factorize(X['education'])[0]
X['marital-status'] = pd.factorize(X['marital-status'])[0]
X['occupation'] = pd.factorize(X['occupation'])[0]
X['relationship'] = pd.factorize(X['relationship'])[0]
X['race'] = pd.factorize(X['race'])[0]
X['native-country'] = pd.factorize(X['native-country'])[0]

# turns "Male" into 1 and "Female" into 0 for binary categorical values. 
X ['sex'] = (X['sex'] == "Male") * 1
print(X.head())



"""
# methods used on X and y columns in order to standardize/preprocess them, thus making them more 
# suitable to be trained, since ML models may perform badly if they don't look like normally 
# distributed data (similar reason to why we normalized data in feature scaling last year)
sc = StandardScaler()
X_scaled = sc.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
le = LabelEncoder()
y = le.fit_transform(y)
"""
# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(len(X_train.columns))

# RandomForestClassifier used for training the model, outputs mean accuracy score of model as well
RF = RandomForestClassifier(random_state=42)
output = RF.fit(X_train, y_train)
print("Mean accuracy score:", RF.score(X_test, y_test))


# we can calculate predictions for confusion matrix
test_preds= RF.predict(X_test)
cm=confusion_matrix(y_test, test_preds)

# heatmap for visualizing the accuracy/precision of the data
ax=plt.subplot()
sns.heatmap(cm, annot=True, ax=ax, linewidths=1, cbar=False)
ax.set_title('Confusion Matrix')
ax.set_xlabel('Predictions', fontsize = 15)
ax.set_ylabel('Actuals', fontsize = 15)
ax.xaxis.set_ticklabels(['>50K', '<=50K'])
ax.yaxis.set_ticklabels(['>50K', '<=50K'], rotation = 0, fontsize = 10);


# This is where the LIME explaining model starts
# Using this tabular function, it's passed the training data, names of the features/attributes, 
# names of the two conidtions (does/doesn't have heart disease), and mode which is 
# classifying/logistic in this case. Instantiates explainer object 
np_data = np.array(X_train)

explainer = lime_tabular.LimeTabularExplainer(
 training_data=np.array(X_train),
 feature_names=X_train.columns,
 class_names=['<=50K', '>50K'],
 mode='classification',
)

i=random.randint(1, len(X_test)) # choosing one patient from X_test
exp = explainer.explain_instance(
 data_row = X_test.iloc[i], 
 predict_fn=RF.predict_proba,
 num_features = 119,
)
exp.show_in_notebook(show_table=True, show_predicted_value=True)

# creates a diagram displaying probability of having heart disease and measurements for each 
# feature explaining what effect they have on the model's output. 
exp.as_pyplot_figure();
exp.save_to_file("output.html");


# true label of the condition
print("X value", X_test.iloc[i])
print("True label of the condition:", y_test.iloc[i], " ", y_raw[i])

"""
weights = lime_tabular.TableDomainMapper(
    feature_names=X_train.columns,
    categorical_features=['<=50K', '>50K'])
"""


