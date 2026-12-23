from bottle import Bottle, request, run
import pandas as AWS_Phishing_Pandas
import numpy as AWS_Phishing_NumPy
import tldextract as AWS_Phishing_TldExtract
from urllib.parse import urlparse as AWS_Phishing_UrlParse
import joblib as AWS_Phishing_Joblib


app = Bottle()
phishing_model = AWS_Phishing_Joblib.load("decision_tree_model.sav")


def extract_aws_url_features(aws_phishing_url):
    aws_features = {}
    parsed_url = AWS_Phishing_UrlParse(aws_phishing_url)
    aws_features['aws_count_of_subdomains'] = len(parsed_url.netloc.split('.'))
    aws_features['aws_len_of_subdomains'] = len(AWS_Phishing_TldExtract.extract(parsed_url.netloc).subdomain)
    aws_features['aws_len_of_domains'] = len(AWS_Phishing_TldExtract.extract(parsed_url.netloc).registered_domain)
    aws_features['aws_len_of_paths'] = len(parsed_url.path)
    aws_features['aws_len_of_queries'] = len(parsed_url.query)
    aws_features['aws_len_of_urls'] = len(aws_phishing_url)
    aws_features['aws_path_depth'] = parsed_url.path.count('/')
    return aws_features


def aws_check_url(aws_url: str) -> str:
    aws_features = extract_aws_url_features(aws_url)
    aws_features_df = AWS_Phishing_Pandas.DataFrame(aws_features, index=[0])
    aws_features_np = AWS_Phishing_NumPy.array(aws_features_df)
    aws_result_pred = phishing_model.predict(aws_features_np)[0]
    print(aws_result_pred)
    if aws_result_pred == 0:
        return "legitimate"
    elif aws_result_pred == 1:
        return "phishing"


@app.post("/aws_phishing_url_check/")
def aws_url_check():
    aws_data = request.json
    aws_url = aws_data["url"]
    result = aws_check_url(aws_url)
    return {"output": result}


if __name__ == "__main__":
    run(app, host="0.0.0.0" , port=8080, debug=True)

