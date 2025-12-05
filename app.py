from flask import Flask,render_template,request
import os,joblib
import pandas as pd

model_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)),'model')
scalar = None
model = None
pca = None
features = None
accuracy = None
try:
    scalar=joblib.load(os.path.join(model_dir,'scalar.pkl'))
    model=joblib.load(os.path.join(model_dir,'model.pkl'))
    pca=joblib.load(os.path.join(model_dir,'pca.pkl'))
    features=joblib.load(os.path.join(model_dir,'features.pkl'))
    accuracy=joblib.load(os.path.join(model_dir,'accuracy.pkl'))
    print('Model loaded succesfully!')
except Exception as e:
    print(f'Error: {e}')

app=Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html', model_accuracy=accuracy)

@app.route('/predict',methods=['POST'])
def prediction():
    user_data={}
    for feature_name in features:
        input_value = request.form.get(feature_name)
        try:
            user_data[feature_name] = float(input_value)
        except (ValueError,TypeError):
            print('Enter a number')
            return f"Invalid input for {feature_name}. Please enter a number."

    user_data_df = pd.DataFrame([user_data], columns=features)
    user_scaled = scalar.transform(user_data_df)
    user_pca = pca.transform(user_scaled)
    predicted_label = model.predict(user_pca)[0]

    return render_template('index.html', prediction=predicted_label, user_inputs=user_data)

if __name__ == '__main__':
    app.run(debug=True)