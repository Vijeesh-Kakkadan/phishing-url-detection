# Phishing URL Detection with Machine Learning

This was my MSc final project at the University of Hertfordshire (MSc Computer Networks and Systems Security, 2024).

The aim was to tell if a website address (URL) is safe or a phishing link, using only features taken from the URL itself. I trained and compared six machine learning models, saved the best one and ran it as a small web API on an AWS EC2 server.

## How it works

1. **Data.** 5,000 legitimate URLs and 5,000 phishing URLs are loaded and merged into one table (0 = legitimate, 1 = phishing).
2. **Features.** For each URL the code works out seven simple features: number of subdomains, length of the subdomain, length of the domain, length of the path, length of the query, total length of the URL and path depth.
3. **Training.** The data is split 80/20 into training and test sets. Six models are trained and tested: Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost and an MLP neural network.
4. **Saving.** The Decision Tree model is saved as `decision_tree_model.sav`.
5. **API.** `phishing_url_api.py` loads the saved model and runs a small web service with Bottle. You send it a URL and it replies with "legitimate" or "phishing". I deployed this on an AWS EC2 instance and tested it with Postman.

## Results

On the test set of 2,000 URLs:

| Model | Accuracy |
|---|---|
| Decision Tree | 0.99 |
| Random Forest | 0.99 |
| AdaBoost | 0.99 |
| Gradient Boosting | 0.99 |
| XGBoost | 0.99 |
| MLP neural network | 0.97 |

The tree based models did best, and the Decision Tree was also very fast to train and test, so I used it for the API. The full reports for each model are in the `screenshots` folder.

## Files

- `main.py` loads the data, extracts the features, trains the six models and saves the Decision Tree.
- `main.ipynb` is the same work as a Jupyter notebook, with the outputs.
- `phishing_url_api.py` is the web API that uses the saved model.
- `decision_tree_model.sav` is the trained model.
- `screenshots/` has the results for each model and parts of the code.

The datasets are not included in this repository. The code expects them in a `data` folder as `1.Benign_list_big_final.csv` (legitimate URLs) and `2.online-valid.csv` (phishing URLs).

## How to run

```
pip install -r requirements.txt
python main.py              # train the models (needs the data folder)
python phishing_url_api.py  # start the API on port 8080
```

Then send a POST request to `http://localhost:8080/aws_phishing_url_check/` with a body like:

```
{"url": "https://example.com"}
```

The reply looks like `{"output": "legitimate"}` or `{"output": "phishing"}`.

## Tools

Python, pandas, scikit-learn, XGBoost, tldextract, joblib, Bottle, Jupyter, AWS EC2, Postman.

## Author

Vijeesh Kakkadan. [LinkedIn](https://www.linkedin.com/in/vijeeshkakkadan)
