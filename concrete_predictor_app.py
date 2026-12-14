from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
st.set_page_config(page_title='Concrete Strength Predictor')
st.title('Concrete Compressive Strength Predictor')
st.caption('Random Forest trained on 824 of 1,030 UCI concrete records; original test R² about 0.879.')
@st.cache_resource
def model_load():
    data=pd.read_csv(Path(__file__).with_name('concrete_training_data.csv'))
    X=data.iloc[:,:-1];y=data.iloc[:,-1]
    Xtr,_,ytr,_=train_test_split(X,y,test_size=.2,random_state=42)
    model=RandomForestRegressor(n_estimators=300,random_state=42,n_jobs=-1)
    model.fit(Xtr,ytr)
    return model
model=model_load()
labels=['Cement','Blast furnace slag','Fly ash','Water','Superplasticizer','Coarse aggregate','Fine aggregate','Age']
defaults=[350.,100.,50.,180.,8.,1000.,750.,28.]
with st.form('inputs'):
    cols=st.columns(2)
    vals=[]
    for i,(name,val) in enumerate(zip(labels,defaults)):
        with cols[i%2]:
            vals.append(st.number_input(f'{name} ({"days" if i==7 else "kg/m³"})',min_value=0.,max_value=10000.,value=val))
    go=st.form_submit_button('Predict compressive strength',type='primary')
if go:
    if vals[-1]<=0 or sum(vals[:7])<=0:
        st.error('Enter a nonzero composition and age greater than zero.')
    else:
        x=pd.DataFrame([vals],columns=model.feature_names_in_)
        pred=float(model.predict(x)[0])
        st.metric('Predicted compressive strength',f'{pred:.2f} MPa')
        st.caption('Estimate only; less reliable for mixtures outside the training data range.')
        st.download_button('Download prediction CSV',pd.DataFrame([{**dict(zip(labels,vals)),'Predicted strength (MPa)':pred}]).to_csv(index=False),'prediction.csv','text/csv')
