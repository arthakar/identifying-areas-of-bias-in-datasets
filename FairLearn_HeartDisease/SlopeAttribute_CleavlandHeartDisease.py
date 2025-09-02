from fairlearn.reductions import GridSearch, DemographicParity, ErrorRate

from sklearn import metrics as skm
from sklearn.linear_model import LogisticRegression

import pandas as pd
from sklearn.model_selection import train_test_split
from fairlearn.metrics import (
    MetricFrame, selection_rate, count, plot_model_comparison, selection_rate_difference
)

data = pd.read_csv("heart_cleveland_upload.csv")
data.head()

# Remove duplicate rows
data = data.drop_duplicates()

# Separates the identified "sensitive attribute column" from the rest of the dataset.
A = data["slope"]
data = data.drop(labels=["slope"], axis=1)

# pandas.getDummies() helps one hot encode the different fields that include more than 2 
# classification options; in this case, all the categorical columns needed one hot encoding except
# sex, since that's already binary classified
data = pd.get_dummies(data, columns=['cp', 'fbs', 'restecg', 'exang', 'ca', 'thal'])
data.head()

# Split the dataset into training and testing sets
X = data.drop('condition', axis=1)
y = data['condition']

X_train, X_test, Y_train, Y_test, A_train, A_test = train_test_split(X, y, A, test_size=0.2, random_state=42)

# use logistic regression classsifier from FairLearn
unmitigated_predictor = LogisticRegression(solver="liblinear", fit_intercept=True)
unmitigated_predictor.fit(X_train, Y_train)

# MetricFrame helps analyze the fairness of the model by comparing the accuracies, selection rates, and 
# raw count differences between males and females. 
metric_frame = MetricFrame(
    metrics={
        "accuracy": skm.accuracy_score,
        "selection_rate": selection_rate,
        "count": count,
    },
    sensitive_features=A_test,
    y_true=Y_test,
    y_pred=unmitigated_predictor.predict(X_test),
)
print(metric_frame.overall)
print(metric_frame.by_group)
metric_frame.by_group.plot.bar(
    subplots=True,
    layout=[3, 1],
    legend=False,
    figsize=[12, 8],
    title="Accuracy and selection rate by group",
)


# GridSearch generates sequence of reweighings and relabelings, using demographic parity 
# (in this case, Demographic Parity is achieved when the classifier chooses without taking 
# gender into consideration).
sweep = GridSearch(
   LogisticRegression(solver="liblinear", fit_intercept=True),
    constraints=DemographicParity(),
    grid_size=31,
)

# using the fit() method, which specifies the column that's sensitive and number of predictors,
# GridSearch method is run and it provides multiple copies of the estimator (multiple ML models) 
sweep.fit(X_train, Y_train, sensitive_features=A_train)
predictors = sweep.predictors_

# runs through all the predictors/estimators and removes the ones that are dominated in the 
# error-disparity space by other predictors. This isn't always optimal since one isn't always
# optimizing for minimal error of sensitive feature. 
errors, disparities = [], []
for m in predictors:

    def classifier(X):
        return m.predict(X)

    error = ErrorRate()
    error.load_data(X_train, pd.Series(Y_train), sensitive_features=A_train)
    disparity = DemographicParity()
    disparity.load_data(X_train, pd.Series(Y_train), sensitive_features=A_train)

    errors.append(error.gamma(classifier)[0])
    disparities.append(disparity.gamma(classifier).max())

all_results = pd.DataFrame(
    {"predictor": predictors, "error": errors, "disparity": disparities}
)

non_dominated = []
for row in all_results.itertuples():
    errors_for_lower_or_eq_disparity = all_results["error"][
        all_results["disparity"] <= row.disparity
    ]
    if row.error <= errors_for_lower_or_eq_disparity.min():
        non_dominated.append(row.predictor)
      

    
# helps evaluate/compare/contrast dominant models against the unmitigated one.       
predictions = {"unmitigated": unmitigated_predictor.predict(X_test)}

metric_frames = {"unmitigated": metric_frame}
for i in range(len(non_dominated)):
    key = "dominant_model_{0}".format(i)
    predictions[key] = non_dominated[i].predict(X_test)

    metric_frames[key] = MetricFrame(
        metrics={
            "accuracy": skm.accuracy_score,
            "selection_rate": selection_rate,
            "count": count,
        },
        sensitive_features=A_test,
        y_true=Y_test,
        y_pred=predictions[key],
    )
    
import matplotlib.pyplot as plt

# creates new window for new graph
plt.figure()
# assigns both the axes for the graph 
x = [metric_frame.overall["accuracy"] for metric_frame in metric_frames.values()]
y = [
    metric_frame.difference()["selection_rate"]
    for metric_frame in metric_frames.values()
]


# creates dictionary of lengths of each model from optimal defined point
lenFromOptimal = {}
# creates dictionary of "coordinates" to all the models
coordinatesOfModels = {}

# graphs comparing the accuracies and selection rates between females (0) and males (1)
keys = list(metric_frames.keys())
plt.scatter(x, y)
for i in range(len(x)):
    plt.annotate(keys[i], (x[i] + 0.0003, y[i])) 
    # addes coordinates of each model to dictionary, with their string name as the key
    coordinatesOfModels[ keys[i] ] = (x[i],y[i])
    # using distance formula, calculates distance of model's coordinates to optimal point of (1,0)
    lenFromOptimal[ keys[i] ] = ((x[i]-1)**2 + (y[i]-0)**2)**(1/2)

plt.xlabel("accuracy")
plt.ylabel("selection rate difference")

# Takes all the calculated distances of each of the models and outputs the lowest one,
# which is the one closest to the optimal point of (1,0)
print("Optimal overall:", min(lenFromOptimal, key=lenFromOptimal.get) )
print("Distance of optimal model from optimal point:", min(lenFromOptimal.values()) )

# creates new window for new graph
plt.figure()
# Plot model comparison between unmitigated and several dominating mitigated ML models
plot_model_comparison(
    x_axis_metric=skm.accuracy_score,
    y_axis_metric=selection_rate_difference,
    y_true=Y_test,
    y_preds=predictions,
    sensitive_features=A_test,
    point_labels=True,
    show_plot=True
)
# End model comparison



