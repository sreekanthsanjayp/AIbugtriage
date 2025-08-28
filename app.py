import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sentence_transformers import SentenceTransformer
from jira import JIRA

@st.cache_resource
def load_models():
    clf_comp = joblib.load("clf_comp.pkl")
    clf_prio = joblib.load("clf_prio.pkl")
    comp_encoder = joblib.load("comp_encoder.pkl")
    prio_encoder = joblib.load("prio_encoder.pkl")
    ohe = joblib.load("ohe.pkl")
    text_model = SentenceTransformer('all-MiniLM-L6-v2')
    return {
        "clf_comp": clf_comp,
        "clf_prio": clf_prio,
        "comp_encoder": comp_encoder,
        "prio_encoder": prio_encoder,
        "ohe": ohe,
        "text_model": text_model,
    }

def predict_bugs(model_objs, df):
    df["full_text"] = df["Title"].astype(str) + " " + df["Description"].astype(str)
    df = df.fillna("")

    # Transform
    text_emb = model_objs["text_model"].encode(df["full_text"].tolist())
    df['Status'] = df['Status'].astype('string')
    df['Resolution'] = df['Resolution'].astype('string')
    df['Version'] = df['Version'].astype('string')
    metadata_cols = ["Status", "Resolution", "Version"]
    metadata_features = model_objs["ohe"].transform(df[metadata_cols])
    features = np.hstack([text_emb, metadata_features])

    # Predict
    comp_pred = model_objs["clf_comp"].predict(features)
    prio_pred = model_objs["clf_prio"].predict(features)

    # Decode
    df["Predicted_Component"] = model_objs["comp_encoder"].inverse_transform(comp_pred)
    df["Predicted_Priority"] = model_objs["prio_encoder"].inverse_transform(prio_pred)
    return df

def modify_results(df):
    df['JIRA_Prediction_Label'] = df['Predicted_Priority'].apply(
        lambda x: 'Highest' if x == 'P1' 
        else 'High' if x == 'P2' 
        else 'Medium' if x == 'P3' 
        else 'Low' if x == 'P4' 
        else 'Lowest'
    )
    df['JIRA_Component_Label'] = df['Predicted_Component'].str.strip().str.upper().apply(
        lambda x: '10020' if x == 'ANT'
        else '10021' if x == 'SWT'
        else '10022' if x == 'SEARCH'
        else '10023' if x == 'DEBUG'
        else '10024'
    )
    return df

def assign_developers(results_df, employee_df):
    merged_df = pd.merge(results_df, employee_df, on='Predicted_Component', how='left')
    return merged_df

def connect_jira(email, token, url):
    options = {"server": url}
    jira = JIRA(options=options, basic_auth=(email, token))
    return jira

def create_jira_issues(jira, df):
    logs = []
    for _, row in df.iterrows():
        dev_account_id = row["User ID"]
        component_id = str(row["JIRA_Component_Label"])
        bugs = jira.search_issues(
            f'project = SCRUM AND issuetype = Bug AND resolution = Unresolved AND assignee = {dev_account_id}',
            maxResults=1000
        )
        explanation = (
            f"Should be Assigned to {row['Employee name']} ({dev_account_id}) for component '{component_id}'. "
            f"Reason: {row['Employee name']} is an expert in {row['Predicted_Component']} "
            f"and has {len(bugs)} open bugs (limit: 2)."
        )
        issue_dict = {
            "project": {"key": "SCRUM"},
            "summary": row["Title"],
            "description": row["Description"],
            "issuetype": {"name": "Bug"},
            "priority": {"name": row["JIRA_Prediction_Label"]},
            "customfield_10058": {"id": component_id},
        }
        if len(bugs) <= 2:
            issue_dict["assignee"] = {"id": dev_account_id}
        else:
            st.warning(f"Developer {row['Employee name']} has more than 2 open bugs; bug created unassigned.")
        new_issue = jira.create_issue(fields=issue_dict)
        jira.add_comment(new_issue, explanation)
        logs.append({"Issue": new_issue.key, "Explanation": explanation})
    return logs

# Streamlit UI
st.title("Bug Triage AI System")

model_objs = load_models()

bug_file = st.file_uploader("Upload New Bugs File (CSV or Excel)", type=["csv", "xlsx"])
employee_file = st.file_uploader("Upload Employee Profile File (CSV or Excel)")

jira_email = st.sidebar.text_input("JIRA Email", key="jira_email")
jira_token = st.sidebar.text_input("JIRA API Token", type="password", key="jira_token")
jira_url = st.sidebar.text_input("JIRA URL", value="https://bugtriageai.atlassian.net", key="jira_url")

if bug_file is not None and employee_file is not None and jira_email and jira_token and jira_url:
    if bug_file.name.endswith('.csv'):
        bugs_df = pd.read_csv(bug_file)
    else:
        bugs_df = pd.read_excel(bug_file)

    if employee_file.name.endswith('.csv'):
        employee_df = pd.read_csv(employee_file)
    else:
        employee_df = pd.read_excel(employee_file)

    st.write("Preview Bug Data")
    st.dataframe(bugs_df.head())

    if st.button("Run Bug Triage and Assign"):
        preds_df = predict_bugs(model_objs, bugs_df)
        modified_df = modify_results(preds_df)
        assigned_df = assign_developers(modified_df, employee_df)

        try:
            jira = connect_jira(jira_email, jira_token, jira_url)
            logs = create_jira_issues(jira, assigned_df)
            st.success("Issues created successfully!")
            st.table(logs)
        except Exception as e:
            st.error(f"Error creating JIRA issues: {e}")
else:
    st.info("Please upload bug file, employee profile, and enter JIRA credentials.")
