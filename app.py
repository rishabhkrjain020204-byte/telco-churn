import io
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix,
                             roc_curve, precision_recall_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

SEED = 42
st.set_page_config(page_title="Telco Churn Intelligence", page_icon="📡", layout="wide",
                   initial_sidebar_state="expanded")

# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background: radial-gradient(circle at 10% 0%, #172c4c 0, #0b1220 36%, #080e19 100%); color:#edf3ff;}
[data-testid="stSidebar"] {background:#101b2d; border-right:1px solid #243653;}
h1,h2,h3 {font-family:'Manrope',sans-serif; letter-spacing:-.5px;}
.hero {padding:26px 30px; border:1px solid #2b4162; border-radius:22px;
background:linear-gradient(115deg,rgba(28,53,86,.96),rgba(15,27,46,.92));
box-shadow:0 18px 55px rgba(0,0,0,.22); margin-bottom:18px;}
.eyebrow {color:#8fbaff; text-transform:uppercase; letter-spacing:2px; font-size:11px; font-weight:700;}
.hero h1 {font-size:34px; margin:6px 0 4px; color:#f6f9ff;}
.hero p {color:#b8c8df; margin:0; font-size:14px;}
.metric {background:linear-gradient(145deg,#172944,#111d30); border:1px solid #2b4160;
border-radius:17px; padding:17px 18px; min-height:112px;}
.metric-label {color:#a8bbd5; font-size:12px; font-weight:600;}
.metric-value {color:#f5f8ff; font-family:'Manrope'; font-size:29px; font-weight:800; margin-top:6px;}
.metric-note {color:#7fa7d8; font-size:11px; margin-top:2px;}
.section-kicker {color:#81b5ff; font-size:11px; font-weight:700; letter-spacing:1.5px; text-transform:uppercase;}
div[data-testid="stPlotlyChart"] {background:#101b2b; border:1px solid #263a56; border-radius:16px; padding:8px;}
div[data-testid="stDataFrame"] {border:1px solid #263a56; border-radius:12px;}
.stTabs [data-baseweb="tab-list"] {gap:8px;}
.stTabs [data-baseweb="tab"] {background:#14243a; border-radius:10px 10px 0 0; padding:10px 18px;}
div.stButton > button {border-radius:10px; border:1px solid #4a79b7; background:#24558c; color:white;}
div.stButton > button:hover {background:#3272b8; border-color:#76aef0;}
.small-muted {color:#9aacc5; font-size:12px;}
</style>
""", unsafe_allow_html=True)

CHURN_COLOR = "#ff6b78"
STAY_COLOR = "#43c6a5"
BLUE = "#75aaff"
PLOT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans", color="#dce8f8"), margin=dict(l=20,r=20,t=55,b=25))
ADDON_COLS = ["OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]
REQUIRED = {"tenure","MonthlyCharges","TotalCharges","Churn","Contract","InternetService","PaymentMethod"}

def clean_data(frame):
    df = frame.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(sorted(missing)))
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank_new = df["tenure"].eq(0) & df["TotalCharges"].isna()
    df.loc[blank_new, "TotalCharges"] = 0.0
    df["SeniorCitizen"] = df.get("SeniorCitizen", pd.Series("No", index=df.index)).replace({0:"No",1:"Yes"})
    replacements = {"No internet service":"No", "No phone service":"No"}
    for c in ADDON_COLS + ["MultipleLines"]:
        if c in df.columns:
            df[c] = df[c].replace(replacements)
    if df.drop(columns=["Churn"], errors="ignore").isna().any().any():
        bad = df.drop(columns=["Churn"], errors="ignore").isna().sum()
        bad = bad[bad > 0].to_dict()
        raise ValueError(f"Unexpected missing values remain after documented cleaning: {bad}")
    df["ChurnFlag"] = df["Churn"].astype(str).str.strip().str.lower().map({"yes":1,"no":0})
    if df["ChurnFlag"].isna().any():
        raise ValueError("Churn column must contain Yes/No values.")
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    df["TenureBand"] = pd.cut(df["tenure"], [-1,6,12,24,48,72],
                              labels=["0–6","7–12","13–24","25–48","49–72"])
    return df

def money(x):
    return f"${x:,.0f}"

@st.cache_data(show_spinner=False)
def load_csv(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes))

@st.cache_resource(show_spinner="Training six classifiers on the uploaded dataset…")
def train_models(df_hash, X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.20, stratify=y, random_state=SEED)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=180, max_depth=10, min_samples_leaf=8,
                                                class_weight="balanced", n_jobs=-1, random_state=SEED),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=31, weights="distance"),
        "Support Vector Machine": SVC(C=1, kernel="rbf", probability=True, class_weight="balanced", random_state=SEED),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=160, learning_rate=.08, max_leaf_nodes=15, random_state=SEED)
    }
    numeric = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical = X_train.select_dtypes(exclude=np.number).columns.tolist()
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),("scale",StandardScaler())]), numeric),
        ("cat", Pipeline([("impute",SimpleImputer(strategy="most_frequent")),
                          ("onehot",OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical)
    ])
    fitted, rows, scores = {}, [], {}
    for name, estimator in models.items():
        pipe = Pipeline([("prep",prep),("model",estimator)])
        pipe.fit(X_train,y_train)
        prob = pipe.predict_proba(X_test)[:,1]
        pred = (prob >= .5).astype(int)
        fitted[name] = pipe
        scores[name] = prob
        rows.append({"Model":name,"Accuracy":accuracy_score(y_test,pred),
                     "Precision":precision_score(y_test,pred,zero_division=0),
                     "Recall":recall_score(y_test,pred,zero_division=0),
                     "F1":f1_score(y_test,pred,zero_division=0),
                     "ROC-AUC":roc_auc_score(y_test,prob)})
    return X_train, X_test, y_train, y_test, fitted, pd.DataFrame(rows), scores

# ---------- Sidebar and data ----------
with st.sidebar:
    st.markdown("## 📡 TELCO / INSIGHTS")
    st.caption("Customer retention intelligence")
    page = st.radio("WORKSPACE", ["Executive Overview","Churn Drivers","Customer Segments","Predictive Lab","Retention Playbook"])
    st.divider()
    uploaded = st.file_uploader("Upload the IBM Telco CSV", type=["csv"])
    st.caption("Expected file: WA_Fn-UseC_-Telco-Customer-Churn.csv")
    st.divider()
    st.markdown("<span class='small-muted'>Research project · IBM Telco sample · Seed 42</span>",unsafe_allow_html=True)

if uploaded:
    raw = load_csv(uploaded.getvalue())
else:
    st.markdown("<div class='hero'><div class='eyebrow'>CUSTOMER ANALYTICS / TELECOMMUNICATIONS</div><h1>Customer Churn Intelligence</h1><p>Turn customer behaviour into retention decisions. Upload your IBM Telco CSV in the sidebar to activate the dashboard.</p></div>",unsafe_allow_html=True)
    st.info("Upload **WA_Fn-UseC_-Telco-Customer-Churn.csv** in the left sidebar. The notebook file alone does not contain the underlying customer-level CSV.")
    st.markdown("### What this workspace contains")
    a,b,c,d=st.columns(4)
    for col, title, desc in [(a,"01 · Overview","Customer base, churn, revenue"),(b,"02 · Drivers","Contracts, tenure, services"),(c,"03 · Segments","Filter and compare risk groups"),(d,"04 · Predictive lab","Six model benchmark and risk ranking")]:
        with col:
            st.markdown(f"<div class='metric'><div class='metric-label'>{title}</div><div class='metric-note'>{desc}</div></div>",unsafe_allow_html=True)
    st.stop()

try:
    data = clean_data(raw)
except Exception as e:
    st.error(str(e))
    st.stop()

# global filters
with st.sidebar:
    st.markdown("### FILTERS")
    contracts = st.multiselect("Contract", sorted(data["Contract"].dropna().unique()), default=sorted(data["Contract"].dropna().unique()))
    internet = st.multiselect("Internet service", sorted(data["InternetService"].dropna().unique()), default=sorted(data["InternetService"].dropna().unique()))
    if "PaymentMethod" in data:
        payments = st.multiselect("Payment method", sorted(data["PaymentMethod"].dropna().unique()), default=sorted(data["PaymentMethod"].dropna().unique()))
    else: payments = []
    tenure_range = st.slider("Tenure (months)", int(data.tenure.min()), int(data.tenure.max()),
                              (int(data.tenure.min()),int(data.tenure.max())))
filtered = data[data.Contract.isin(contracts) & data.InternetService.isin(internet) &
                data.PaymentMethod.isin(payments) & data.tenure.between(*tenure_range)].copy()
if filtered.empty:
    st.warning("No customers match the current filters. Adjust the sidebar filters.")
    st.stop()

n = len(filtered)
churn_rate = filtered.ChurnFlag.mean()
churners = int(filtered.ChurnFlag.sum())
revenue = filtered.MonthlyCharges.sum()
avg_monthly = filtered.MonthlyCharges.mean()
st.markdown(f"<div class='hero'><div class='eyebrow'>TELCO CUSTOMER CHURN / LIVE ANALYTICS</div><h1>{page}</h1><p>Explore churn behaviour, identify high-risk customer groups and translate model outputs into retention priorities.</p></div>",unsafe_allow_html=True)

def metric(col,label,value,note):
    col.markdown(f"<div class='metric'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div><div class='metric-note'>{note}</div></div>",unsafe_allow_html=True)

if page == "Executive Overview":
    st.markdown("<div class='section-kicker'>01 / Portfolio health</div>",unsafe_allow_html=True)
    k=st.columns(4)
    metric(k[0],"CUSTOMERS",f"{n:,}","Customers in current filter")
    metric(k[1],"CHURN RATE",f"{churn_rate:.1%}",f"{churners:,} customers churned")
    metric(k[2],"MONTHLY CHARGES",money(revenue),"Sum of monthly charges")
    metric(k[3],"AVG. MONTHLY CHARGE",money(avg_monthly),"Per customer")
    l,r=st.columns([1.15,1])
    with l:
        counts=filtered["Churn"].value_counts().rename_axis("Status").reset_index(name="Customers")
        fig=px.pie(counts,names="Status",values="Customers",hole=.68,color="Status",
                   color_discrete_map={"No":STAY_COLOR,"Yes":CHURN_COLOR},title="Customer mix")
        fig.update_traces(textposition="outside",textinfo="percent+label")
        fig.update_layout(**PLOT,showlegend=False,annotations=[dict(text=f"{churn_rate:.1%}<br><sup>churn</sup>",x=.5,y=.5,showarrow=False,font=dict(size=22,color="white"))])
        st.plotly_chart(fig,use_container_width=True)
    with r:
        by_contract=filtered.groupby("Contract",observed=True).agg(customers=("ChurnFlag","size"),churn_rate=("ChurnFlag","mean")).reset_index()
        fig=px.bar(by_contract,x="Contract",y="churn_rate",color="churn_rate",color_continuous_scale=["#43c6a5","#ffbd69","#ff6b78"],
                   text=by_contract.churn_rate.map(lambda x:f"{x:.1%}"),title="Churn rate by contract")
        fig.update_layout(**PLOT,yaxis_tickformat=".0%",coloraxis_showscale=False)
        st.plotly_chart(fig,use_container_width=True)
    l,r=st.columns(2)
    with l:
        tenure=filtered.groupby("TenureBand",observed=True).agg(churn_rate=("ChurnFlag","mean"),customers=("ChurnFlag","size")).reset_index()
        fig=px.bar(tenure,x="TenureBand",y="churn_rate",text=tenure.churn_rate.map(lambda x:f"{x:.1%}"),
                   color="churn_rate",color_continuous_scale=["#43c6a5","#ff6b78"],title="Churn concentration by tenure")
        fig.update_layout(**PLOT,yaxis_tickformat=".0%",coloraxis_showscale=False)
        st.plotly_chart(fig,use_container_width=True)
    with r:
        monthly=filtered.groupby("Churn")["MonthlyCharges"].median().reset_index()
        fig=px.bar(monthly,x="Churn",y="MonthlyCharges",color="Churn",
                   color_discrete_map={"No":STAY_COLOR,"Yes":CHURN_COLOR},title="Median monthly charges")
        fig.update_layout(**PLOT,showlegend=False)
        st.plotly_chart(fig,use_container_width=True)
    st.caption("All figures are descriptive for the filtered sample. Associations do not establish causation.")

elif page == "Churn Drivers":
    st.markdown("<div class='section-kicker'>02 / Understand the signals</div>",unsafe_allow_html=True)
    left,right=st.columns(2)
    with left:
        for col,title in [("InternetService","Internet service"),("PaymentMethod","Payment method"),("PaperlessBilling","Paperless billing"),("SeniorCitizen","Senior citizen")]:
            if col in filtered:
                t=filtered.groupby(col,observed=True).agg(churn_rate=("ChurnFlag","mean"),customers=("ChurnFlag","size")).reset_index()
                fig=px.bar(t,x=col,y="churn_rate",color="churn_rate",color_continuous_scale=["#43c6a5","#ff6b78"],
                           text=t.churn_rate.map(lambda x:f"{x:.1%}"),title=f"Churn by {title}")
                fig.update_layout(**PLOT,yaxis_tickformat=".0%",coloraxis_showscale=False)
                st.plotly_chart(fig,use_container_width=True)
    with right:
        if all(c in filtered for c in ADDON_COLS):
            add=[]
            internet_users=filtered[filtered.InternetService!="No"]
            for c in ADDON_COLS:
                for val in ["No","Yes"]:
                    g=internet_users[internet_users[c]==val]
                    if len(g): add.append({"Service":c.replace("Streaming","Streaming "),"Has add-on":val,"Churn rate":g.ChurnFlag.mean(),"Customers":len(g)})
            at=pd.DataFrame(add)
            fig=px.bar(at,x="Service",y="Churn rate",color="Has add-on",barmode="group",
                       color_discrete_map={"No":CHURN_COLOR,"Yes":STAY_COLOR},title="Add-on services and churn (internet users)")
            fig.update_layout(**PLOT,yaxis_tickformat=".0%",xaxis_tickangle=-25)
            st.plotly_chart(fig,use_container_width=True)
        box=px.box(filtered,x="Churn",y="TotalCharges",color="Churn",
                   color_discrete_map={"No":STAY_COLOR,"Yes":CHURN_COLOR},points=False,title="Total charges by churn status")
        box.update_layout(**PLOT,showlegend=False)
        st.plotly_chart(box,use_container_width=True)
    st.markdown("#### Highest-risk contract × internet combinations")
    seg=filtered.groupby(["Contract","InternetService"],observed=True).agg(customers=("ChurnFlag","size"),churn_rate=("ChurnFlag","mean")).reset_index()
    pivot=seg.pivot(index="Contract",columns="InternetService",values="churn_rate")
    fig=px.imshow(pivot, text_auto=".1%", aspect="auto", color_continuous_scale=["#163e4d","#f0b45c","#ff6b78"],
                  title="Churn rate heatmap: contract × internet service")
    fig.update_layout(**PLOT)
    st.plotly_chart(fig,use_container_width=True)
    st.caption("The notebook treats EDA as descriptive: these are associations, not causal effects.")

elif page == "Customer Segments":
    st.markdown("<div class='section-kicker'>03 / Find the cohorts that need attention</div>",unsafe_allow_html=True)
    dims=[c for c in ["Contract","InternetService","PaymentMethod","TenureBand","SeniorCitizen","Partner","Dependents","PaperlessBilling"] if c in filtered]
    dim=st.selectbox("Segment customers by",dims,index=0)
    tab=filtered.groupby(dim,observed=True).agg(Customers=("ChurnFlag","size"),Churners=("ChurnFlag","sum"),
          Churn_rate=("ChurnFlag","mean"),Avg_monthly_charge=("MonthlyCharges","mean"),
          Median_tenure=("tenure","median")).reset_index().sort_values("Churn_rate",ascending=False)
    a,b,c=st.columns(3)
    metric(a,"SEGMENTS",str(len(tab)),"Groups in selected dimension")
    metric(b,"HIGHEST CHURN",f"{tab.Churn_rate.max():.1%}",str(tab.iloc[0][dim]))
    metric(c,"LARGEST SEGMENT",f"{int(tab.Customers.max()):,}",str(tab.loc[tab.Customers.idxmax(),dim]))
    
    fig = px.scatter(
     tab,
     x=dim,
     y="Churn_rate",
     size="Customers",
     color="Churn_rate",
     color_continuous_scale=["#43c6a5", "#ffbd69", "#ff6b78"],
     size_max=55,
     hover_data=[
        "Customers",
        "Churners",
        "Avg_monthly_charge",
        "Median_tenure"
     ],
     title=f"Churn rate by {dim} (bubble size = customers)"
     )

    fig.update_layout(
     template="plotly_dark",
     height=450,
     xaxis_title=dim,
     yaxis_title="Churn Rate"
     )

    st.plotly_chart(fig, use_container_width=True)

    fig.update_layout(**PLOT,yaxis_tickformat=".0%",coloraxis_showscale=False)
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(tab.style.format({"Churn_rate":"{:.1%}","Avg_monthly_charge":"${:,.2f}","Median_tenure":"{:.0f}"}),use_container_width=True,hide_index=True)
    st.download_button("⬇ Download segment table",tab.to_csv(index=False),"telco_segment_analysis.csv","text/csv")

elif page == "Predictive Lab":
    st.markdown("<div class='section-kicker'>04 / Predictive analytics</div>",unsafe_allow_html=True)
    st.warning("This dashboard trains fresh benchmark models on an 80/20 stratified split with fixed settings and a 0.50 threshold. These are dashboard-run estimates, not the notebook's nested cross-validation or tuned-threshold results.")
    model_df=data.drop(columns=["Churn","ChurnFlag","TenureBand"],errors="ignore").copy()
    y=data["ChurnFlag"].astype(int)
    # Feature parity: drop customer identifier and engineer NumAddOns as in feature set C
    if all(c in model_df for c in ADDON_COLS):
        model_df["NumAddOns"]=model_df[ADDON_COLS].eq("Yes").sum(axis=1)
    if "customerID" in model_df: model_df=model_df.drop(columns=["customerID"])
    try:
        import hashlib
        df_hash=hashlib.md5(pd.util.hash_pandas_object(model_df,index=True).values.tobytes()).hexdigest()
        Xtr,Xte,ytr,yte,fitted,results,scores=train_models(df_hash,model_df,y)
    except Exception as e:
        st.error(f"Model training failed: {e}")
        st.stop()
    results=results.sort_values("ROC-AUC",ascending=False)
    a,b,c,d=st.columns(4)
    best=results.iloc[0]
    metric(a,"TOP ROC-AUC",f"{best['ROC-AUC']:.3f}",best["Model"])
    metric(b,"TOP RECALL",f"{results.Recall.max():.1%}",results.loc[results.Recall.idxmax(),"Model"])
    metric(c,"TEST CUSTOMERS",f"{len(yte):,}","20% holdout")
    metric(d,"CHURNERS IN TEST",f"{int(yte.sum()):,}",f"{yte.mean():.1%} test churn")
    fig=px.bar(results.melt(id_vars="Model",value_vars=["ROC-AUC","Recall","F1"],var_name="Metric",value_name="Score"),
               x="Model",y="Score",color="Metric",barmode="group",title="Six-model benchmark (dashboard holdout)")
    fig.update_layout(**PLOT,yaxis_range=[0,1],xaxis_tickangle=-20)
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(results.style.format({c:"{:.3f}" for c in ["Accuracy","Precision","Recall","F1","ROC-AUC"]}),use_container_width=True,hide_index=True)
    chosen=st.selectbox("Inspect model",list(fitted.keys()),index=list(fitted.keys()).index(best["Model"]))
    prob=scores[chosen]
    threshold=st.slider("Decision threshold",.05,.95,.50,.01)
    pred=(prob>=threshold).astype(int)
    cm=confusion_matrix(yte,pred,labels=[0,1])
    l,r=st.columns(2)
    with l:
        fig=px.imshow(cm,text_auto=True,x=["Predicted stay","Predicted churn"],y=["Actual stay","Actual churn"],
                      color_continuous_scale=["#14243a","#367e9f"],title=f"Confusion matrix · {chosen}")
        fig.update_layout(**PLOT)
        st.plotly_chart(fig,use_container_width=True)
    with r:
        fpr,tpr,_=roc_curve(yte,prob)
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",name=f"ROC-AUC {roc_auc_score(yte,prob):.3f}",line=dict(color=BLUE,width=3)))
        fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",name="Random baseline",line=dict(color="#8293aa",dash="dash")))
        fig.update_layout(**PLOT,title="ROC curve",xaxis_title="False positive rate",yaxis_title="True positive rate")
        st.plotly_chart(fig,use_container_width=True)
    # Top-risk list is scored from the selected model's held-out test data
    risk=Xte.copy()
    risk["Actual churn"]=yte.values
    risk["Churn risk score"]=prob
    risk["Predicted churn"]=(prob>=threshold).astype(int)
    if "MonthlyCharges" in risk:
        risk["MonthlyCharges"]=risk["MonthlyCharges"].map(lambda v:round(float(v),2))
    risk=risk.sort_values("Churn risk score",ascending=False).head(30)
    st.markdown("#### Top 30 highest-risk customers in the test sample")
    st.dataframe(risk,use_container_width=True,hide_index=True)
    st.download_button("⬇ Download top-risk list",risk.to_csv(index=False),"telco_top_risk_customers.csv","text/csv")
    st.caption("This model lab is for demonstration and prioritisation. It is not a guarantee that an individual customer will churn.")

elif page == "Retention Playbook":
    st.markdown("<div class='section-kicker'>05 / Turn evidence into action</div>",unsafe_allow_html=True)
    overall=data.ChurnFlag.mean()
    contracts=data.groupby("Contract",observed=True).agg(rate=("ChurnFlag","mean"),n=("ChurnFlag","size")).sort_values("rate",ascending=False)
    tenure=data.groupby("TenureBand",observed=True).agg(rate=("ChurnFlag","mean"),n=("ChurnFlag","size")).sort_values("rate",ascending=False)
    internet=data[data.InternetService!="No"].groupby("InternetService",observed=True).agg(rate=("ChurnFlag","mean"),n=("ChurnFlag","size"))
    st.markdown("### Retention priorities suggested by the observed patterns")
    priorities=[
      ("01","Protect the first 6 months","Build an early-life onboarding journey: welcome calls, installation checks and proactive issue resolution. The notebook reports the highest churn in the 0–6 month tenure band.","Early tenure"),
      ("02","Reduce month-to-month exposure","Test renewal incentives and clear value communication before contract renewal. The notebook reports substantially higher churn for month-to-month contracts.","Contract"),
      ("03","Investigate fibre customer experience","Review service quality, price perception and support contacts for fibre customers. Higher observed churn is an association, not proof that fibre causes churn.","Internet service"),
      ("04","Offer relevant support add-ons","Test targeted education or bundles for online security and tech support among eligible internet customers. Measure incremental retention against a control group.","Add-on services"),
      ("05","Prioritise outreach by risk and capacity","Use a validated risk ranking to contact a manageable top-risk group first; monitor top-k capture, precision and save rate before scaling.","Predictive model")]
    for num,title,desc,tag in priorities:
        st.markdown(f"""<div class="metric" style="margin:10px 0;min-height:0"><div class="eyebrow">{num} / {tag}</div><div style="font-family:Manrope;font-size:19px;font-weight:800;color:#f4f7ff;margin:5px 0">{title}</div><div style="color:#b5c5dc;font-size:13px;line-height:1.6">{desc}</div></div>""",unsafe_allow_html=True)
    st.markdown("### Current filtered cohort")
    x,y,z=st.columns(3)
    metric(x,"FILTERED CHURN",f"{churn_rate:.1%}",f"{churners:,} churners")
    metric(y,"OVERALL DATASET CHURN",f"{overall:.1%}","Unfiltered sample")
    metric(z,"MONTHLY CHARGES AT RISK",money(filtered.loc[filtered.ChurnFlag==1,"MonthlyCharges"].sum()),"Churned customers' monthly charges")
    st.caption("Recommendations are hypotheses to test, not causal conclusions. Track save rate, incremental margin, contact cost and customer experience.")

st.markdown("<div style='text-align:center;color:#7186a4;font-size:11px;padding:26px 0 8px'>TELCO CUSTOMER CHURN INTELLIGENCE · Built from the project notebook's documented cleaning and analysis scope</div>",unsafe_allow_html=True)
