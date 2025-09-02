# Identifying Areas of Bias in Datasets

Exploring how dataset composition influences machine learning model behavior, and questioning whether the metrics we use to evaluate fairness are sufficient.

## Why This Research Topic Was Chosen
Bias in machine learning systems is not only pervasive, but also difficult to detect. When a model is trained on data that encodes sensitive attributes—such as race, sex, or age—it can unintentionally reinforce social inequities. While toolkits for mitigating bias exist, they often have steep learning curves or produce results may not be intuitive to interpret.

This project seeks to investigate how different datasets affect the presence of bias in models and to reflect on the validity of the metrics we use to measure fairness. By doing so, it contributes to the ongoing effort of making AI systems more equitable and socially responsible.

## High-Level of What’s in this Repository
* Python programs that train identical ML models on two datasets
* Use of FairLearn metrics to evaluate dataset bias
* Application of LIME (Local Interpretable Model-Agnostic Explanations) to assess feature influence
* A synthesis of findings from a broader research paper
Key question: Are our current fairness metrics capturing the right dimensions of bias?

## Main Findings
* The same model trained on different datasets can exhibit contradictory biases.
* Sensitive attributes (e.g., sex) often appear as strong predictors, but their role in model accuracy is complex.
* Mitigation algorithms can reduce disparities, though sometimes at the cost of overall accuracy.
* Fairness metrics alone are insufficient; context and interpretability matter.

## Software Packages, Libraries Used
* Azure VMs
* Azure ML Dashboard
* azureml-contrib-fairness
* fairlearn&gt;=0.6.2
* joblib
* liac-arff
* raiwidgets
* fairlearn 0.8.0 (bias metrics and mitigation algorithms)
* LIME (explainable AI framework for feature weight analysis)
* pandas, NumPy, scikit-learn

## Datasets Used
One of the first tasks was to choose a dataset that was easily available and known to have
sensitive features, hence the potential to have bias.
* [1994 US Census Dataset](https://www.openml.org/search?type=data&sort=runs&id=1590&status=active) from Open ML: A sample dataset used with the guide that was
provided with FairLearn.
* [Heart Disease Cleveland UCI Dataset](https://www.kaggle.com/datasets/cherngs/heart-disease-cleveland-uci?resource=download): A dataset that was analyzed using LIME in a
research paper about the intersection of Explainable AI and Healthcare.

## Patterns Noticed
1. Evaluate the context: what is the model outputting? What are the sensitive attributes
that one should be aware of, if there are any? How likely are these sensitive attributes to
cause bias?
2. Explain the model: what attributes are more weighted and what are less weighted?
    * If the model’s high weighted attributes are leading to more accuracy, then there’s
    a less chance that they are biased.
    * However, if the model is inaccurate and its accuracy is potentially associated with
    the excessive weightage of a given sensitive attribute, then it's more likely to
    have bias.

## Questions Raised
- What constitutes a valid fairness metric?
- Should fairness be defined in terms of accuracy trade-offs, social outcomes, or both?
- How do proxy variables perpetuate bias even when sensitive attributes are removed?
- Can explainable AI frameworks like LIME or SHAP sufficiently capture the nuanced effects of sensitive features?

