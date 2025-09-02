from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns

from lime import lime_tabular
import numpy as np
import pandas as pd


from sklearn.model_selection import train_test_split

import random


# feeds in the dataset/shows part of it
data = pd.read_csv('heart_cleveland_upload.csv')
print(data.sample(5))
print(data.info())

x = pd.read_csv("heart_cleveland_upload.csv")




X = data.drop(['condition'], axis=1) # features/attributes columns
y = data['condition']                # condition column

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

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
ax.xaxis.set_ticklabels(['No Heart Disease', 'Heart Disease'])
ax.yaxis.set_ticklabels(['No Heart Disease', 'Heart Disease'], rotation = 0, fontsize = 10);

# This is where the LIME explaining model starts
# Using this tabular function, it's passed the training data, names of the features/attributes, 
# names of the two conidtions (does/doesn't have heart disease), and mode which is 
# classifying/logistic in this case. Instantiates explainer object 
np_data = np.array(X_train)

explainer = lime_tabular.LimeTabularExplainer(
 training_data=np.array(X_train),
 feature_names=X_train.columns,
 class_names=['No Heart Disease', 'Heart Disease'],
 mode='classification'
)



i=random.randint(1, len(X_test)) # choosing one patient from X_test
exp = explainer.explain_instance(
 data_row = X_test.iloc[i], 
 predict_fn=RF.predict_proba,
 num_features=14,
)
exp.show_in_notebook(show_table=True, show_predicted_value=True)

# creates a diagram displaying probability of having heart disease and measurements for each 
# feature explaining what effect they have on the model's output. 
exp.as_pyplot_figure();
exp.save_to_file("output.html");

# true label of the condition
print("X value", X_test.iloc[i])
print("True label of the condition:", y_test.iloc[i])

weights = lime_tabular.TableDomainMapper(
    feature_names=X_train.columns,
    categorical_features=['No Heart Disease', 'Heart Disease'])



"""


#imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import xgboost as xgb

from lime.lime_tabular import LimeTabularExplainer
import shap
shap.initjs()


#Train model
model = xgb.XGBRegressor(objective="reg:squarederror"
                         ,n_estimators=100) 
model.fit(X, y)

#Get predictions
y_pred = model.predict(X)


def return_weights(exp):
    
    #Get weights from LIME explanation object
    
    exp_list = exp.as_map()[1]
    exp_list = sorted(exp_list, key=lambda x: x[0])
    exp_weight = [x[1] for x in exp_list]
    
    return exp_weight

weights = []

#Iterate over first 100 rows in feature matrix
for x in X.values[0:100]:
    
    #Get explanation
    exp = explainer.explain_instance(x, 
                                 model.predict, 
                                 num_features=10, 
                                labels=X.columns)
    
    #Get weights
    exp_weight = return_weights(exp)
    weights.append(exp_weight)
    
#Create DataFrame
lime_weights = pd.DataFrame(data=weights,columns=X.columns)
"""

#A = data["sex"]
#data = data.drop(labels=["sex"], axis=1)

#data = pd.get_dummies(data, columns=['cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal'])
#data.head()

# Split the dataset into training and testing sets
#X = data.drop('condition', axis=1)
#y = data['condition']

#X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Train the model
#unmitigated_predictor = RandomForestClassifier()
#unmitigated_predictor.fit(X_train, Y_train)

#use logistic regression classsifier from FairLearn
#unmitigated_predictor = LogisticRegression(solver="liblinear", fit_intercept=True)
#unmitigated_predictor.fit(X_train, Y_train)


# Importing Logistic regression 

#logit = LogisticRegression(random_state = 0)
#logit.fit(X_train, y_train)

# Predicting Test Set
#y_pred = logit.predict(X_test)



#roc=roc_auc_score(y_test, y_pred)
#accuracies = cross_val_score(estimator = logit, X = X_test, y = y_test, cv = 10)
#acc = accuracies.mean()
#prec = precision_score(y_test, y_pred)
#rec = recall_score(y_test, y_pred)
#f1 = f1_score(y_test, y_pred)

#results = pd.DataFrame([['Base - Logistic Regression', acc,prec,rec, f1,roc]],
               #columns = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1 Score','ROC'])

#results


# Analyze with LIME

#explainer = lime.lime_tabular.LimeTabularExplainer(X_train_LIME.values, mode="regression", feature_names=['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'exang', 'oldpeak', 'slope', 'ca', 'thal'], class_names=['Healthy','Disease'])

#idx = random.randint(1, len(X_test))

#print("Prediction : ", unmitigated_predictor.predict(X_test[idx].reshape(1,-1)))
#print("Actual :     ", Y_test[idx])

#explanation = explainer.explain_instance(X_test[idx], unmitigated_predictor.predict, num_features=len(feature_names))

#explanation.show_in_notebook()



