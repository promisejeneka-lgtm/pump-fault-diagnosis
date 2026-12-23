import streamlit as st, pandas as pd, joblib
from features import features, WIN

st.title('Centrifugal Pump Fault Diagnosis')
st.caption('Educational model trained on laboratory test-rig data.')
st.warning('Performed well on later parts of familiar recordings, but poorly on '
           'fault combinations it had not seen. Do not use for maintenance decisions.')
saved = joblib.load('pump_models.joblib')
names = {'bearing':['Healthy','Inner race','Outer race','Rolling element','Cage','Mixed'],
         'impeller':['Healthy','Cracked','Worn','Holed']}
up = st.file_uploader('Vibration signal (2000 Hz)', type=['csv','xlsx'])
if up:
    read = pd.read_csv if up.name.endswith('.csv') else pd.read_excel
    x = read(up, header=None)[0].to_numpy(float)
    if len(x) < WIN:
        st.error(f'Need at least {WIN} readings.'); st.stop()
    st.line_chart(x[:WIN])
    rows = [features(x[i:i+WIN]) for i in range(0, len(x)-WIN+1, WIN)]
    X = pd.DataFrame(rows)[saved['columns']]
    for target, m in saved['models'].items():
        votes = pd.Series(m.predict(X)).astype(int)
        top = votes.mode()[0]
        st.metric(target.title(), names[target][top],
                  f'{(votes==top).mean():.0%} of windows agree', delta_color='off')
