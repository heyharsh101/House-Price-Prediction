"""HouseXAI localhost capstone. Launch with streamlit run app.py."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv/matplotlib-cache"))

import pandas as pd
import streamlit as st

from src.inference import load_bundle, predict, read_json, sample_property
from src.preparation import FEATURES

PAGES = ("Home", "Predict House Price", "Model Performance", "Explainable AI", "Research and Reliability")
NAMES = {"linear":"Linear Regression", "forest":"Random Forest", "xgb":"XGBoost", "median":"Training median"}
HISTORY = ("Historical Ames, Iowa sales from 2006–2010. "
           "Use these estimates for the capstone demonstration only. Current market valuation requires current market data.")
GROUPS = {
    "Location": {"neighborhood":"Neighbourhood"},
    "Property size": {"lot_area":"Lot area","gr_liv_area":"Above-grade living area",
                      "1st_flr_sf":"First-floor area","total_bsmt_sf":"Basement area"},
    "Construction details": {"year_built":"Year built","year_remod_add":"Year remodelled",
                             "house_style":"House style","bldg_type":"Building type"},
    "Rooms and facilities": {"full_bath":"Full bathrooms","half_bath":"Half bathrooms",
                             "bedroom_abvgr":"Above-grade bedrooms","totrms_abvgrd":"Above-grade rooms",
                             "garage_type":"Garage type","garage_cars":"Garage capacity","garage_area":"Garage area"},
    "Property quality": {"overall_qual":"Overall quality","overall_cond":"Overall condition",
                         "exter_qual":"Exterior quality","kitchen_qual":"Kitchen quality"},
}
LABELS = {field:label for group in GROUPS.values() for field,label in group.items()}


@st.cache_data
def results():
    data = read_json(ROOT/"results/summary.json", "python -m scripts.consolidate")
    schema = read_json(ROOT/"data/processed/feature_schema.json", "python -m scripts.prepare")
    if schema != data["feature_schema"] or set(schema) != set(FEATURES) or set(schema) != set(LABELS):
        raise ValueError("Feature schema mismatch. Run python -m scripts.prepare and python -m scripts.consolidate.")
    return data


@st.cache_resource
def deployment():
    return load_bundle(results())


@st.cache_data
def sample():
    return sample_property()


def table(data, name, fields=None, **filters):
    frame = pd.DataFrame(data["data"][name])
    for key,value in filters.items():
        frame = frame.loc[frame[key]==value]
    if fields:
        frame = frame[list(fields)]
    for field in ("model","family"):
        if field in frame:
            frame = frame.assign(**{field:frame[field].map(NAMES).fillna(frame[field])})
    st.dataframe(frame, hide_index=True, width="stretch")


def images(phase, *names):
    for column, name in zip(st.columns(len(names)), names):
        path = ROOT/f"results/figures/{phase}/{name}.png"
        if path.is_file():
            column.image(str(path), width="stretch")
        else:
            command = {"phase4":"evaluate","phase5":"explain","phase6":"stability","phase7":"robustness --summaries-only"}[phase]
            column.error(f"Missing chart {name}. Run python -m scripts.{command}.")


def home(data):
    st.header("Explainable Machine Learning for Reliable House Price Prediction")
    st.caption("B.Tech capstone · Project BT0144")
    st.write("Estimate a historical sale price, see which property details drove the estimate, and inspect how model reliability changes with missing inputs and unseen neighbourhoods.")
    dataset = data["dataset"]
    for col,label,value in zip(st.columns(3), ("Sales","Neighbourhoods","Sale years"),
                               (f'{dataset["rows"]:,}',dataset["neighborhoods"],"2006–2010")):
        col.metric(label,value)
    st.subheader("Models and reliability")
    st.write("Linear Regression, Random Forest and XGBoost were compared using cross-validation. "
             "The deployment model returns a split-conformal prediction interval and signed SHAP contributions. "
             "The research pages include held-out neighbourhoods, repeated-fit explanation stability and controlled missing-data experiments.")
    st.warning(HISTORY)


def fill(values):
    for f in FEATURES:
        st.session_state[f"property_{f}"] = values.get(f)


def prediction_page(data):
    st.warning(HISTORY)
    load, reset = st.columns(2)
    if load.button("Load sample property"):
        try:
            fill(sample())
            st.session_state.pop("prediction",None)
        except (OSError, ValueError, KeyError) as exc:
            st.error(f"Sample unavailable. Restore the dataset with python -m scripts.acquire_ames. {exc}")
    if reset.button("Clear property"):
        fill({})
        st.session_state.pop("prediction",None)
    st.caption("Leave an input blank to mark it unknown. Choose Absent for a property without a garage.")
    with st.form("property"):
        inputs = {}
        for group, fields in GROUPS.items():
            st.subheader(group)
            columns = st.columns(2)
            for i,(field,label) in enumerate(fields.items()):
                parent = columns[i%2]
                schema = data["feature_schema"][field]
                key = f"property_{field}"
                if schema["type"] == "categorical":
                    inputs[field] = parent.selectbox(label,schema["training_categories"],index=None,
                        placeholder="Unknown",accept_new_options=True,key=key)
                else:
                    if schema["unit"] not in ("year","count"):
                        label += f" ({schema['unit']})"
                    inputs[field] = parent.number_input(label,value=None,step=1,key=key,placeholder="Unknown")
        submitted = st.form_submit_button("Predict",type="primary")
    if submitted:
        st.session_state.pop("prediction",None)
        try:
            with st.spinner("Calculating prediction and SHAP contributions…"):
                st.session_state.prediction = predict(inputs,deployment())
        except Exception as exc:
            st.error(f"Prediction unavailable. {exc}")
    if "prediction" not in st.session_state:
        return
    r = st.session_state.prediction
    st.subheader("Prediction result")
    st.caption(f"{NAMES[r['model']]} · calibration target {r['target_coverage']:.0%}")
    for col,label,value in zip(st.columns(3),("Estimated sale price","Interval lower bound","Interval upper bound"),
                               (r["price"],r["lower"],r["upper"])):
        col.metric(label,f"${value:,.0f}")
    st.write(f"Empirical test coverage was **{r['empirical_coverage']:.2%}** across **{r['test_n']} held-out sales**. "
             "This is the fraction of those sales covered by their intervals.")
    st.write(f"**Unknown inputs ({len(r['missing'])})** · " +
             (", ".join(LABELS[f] for f in r["missing"]) if r["missing"] else "None"))
    if r["unseen"]:
        st.warning("Unseen categories were encoded with all indicator columns off for " +
                   ", ".join(LABELS[f] for f in r["unseen"]) + ".")
    st.subheader("Local SHAP explanation")
    st.caption(f"Training-background prediction ${r['base']:,.0f}. Signed USD contributions sum to the estimate relative to this base.")
    values = pd.Series({LABELS[k]:v for k,v in r["contributions"].items()},name="Contribution (USD)")
    st.bar_chart(values, horizontal=True)
    positive, negative = st.columns(2)
    for col,title,selected in ((positive,"Top positive",values[values>0].nlargest(5)),
                               (negative,"Top negative",values[values<0].nsmallest(5))):
        col.markdown(f"**{title}**")
        if selected.empty:
            col.caption("None")
        for name, value in selected.items():
            col.write(f"{name} · {value:+,.0f} USD")


def performance(data):
    st.subheader("Cross-validation on training partitions")
    st.write("Deployment uses the primary random split winner by mean validation MAE. RMSE breaks ties. "
             "Final test metrics were computed after model selection.")
    table(data,"cross_validation",("split","family","mae","rmse","r2","mae_sd","seconds"))
    st.subheader("Frozen final test results")
    table(data,"final_test",("protocol","seed","model","n","mae","rmse","r2","bias"))
    st.caption("MAE, RMSE and bias are in historical USD.")
    images("phase4","actual_predicted","residuals")
    images("phase4","mae","rmse","r2")


def explainability(data):
    st.write("SHAP assigns each feature a signed contribution relative to a training-background prediction. "
             "Contributions explain the fitted model and do not establish causal effects.")
    family = st.selectbox("Model",list(NAMES)[:3],format_func=NAMES.get)
    table(data,"global_shap",model=family)
    images("phase5",f"{family}_importance",f"{family}_summary")
    st.subheader("Local examples")
    case = st.selectbox("Example",["representative","low_error","high_error","unseen"])
    table(data,"local_shap",case=case)
    images("phase5",f"waterfall_{case}")
    st.subheader("Repeated-fit stability")
    table(data,"stability",("protocol","jaccard_mean","spearman_mean","sign_agreement_mean","prediction_sd_usd_mean"))
    images("phase6","random_ranking","neighborhood_ranking")


def reliability(data):
    st.write("Random splits distribute individual sales across partitions. Neighbourhood holdout keeps whole neighbourhoods separate. "
             "Coverage under neighbourhood shift or missing inputs is measured empirically and may differ from the 90% target.")
    images("phase4","protocol_comparison","coverage","mean_width")
    table(data,"intervals")
    st.subheader("Neighbourhood-level performance")
    protocol = st.selectbox("Protocol",["neighborhood","random"])
    table(data,"neighborhood",protocol=protocol)
    st.subheader("Missing-input robustness")
    st.caption("Three mask seeds per condition. Frozen conformal radii keep interval widths fixed.")
    table(data,"robustness",("protocol","model","level","mae_mean","mae_std","coverage_mean","mean_width_mean"))
    images("phase7","mae","coverage")
    st.subheader("Explanation stability and sensitivity")
    st.write("Stability compares refits with fixed property inputs. Sensitivity compares masked and original inputs with a fixed model.")
    table(data,"stability",("protocol","jaccard_mean","spearman_mean","sign_agreement_mean","prediction_sd_usd_mean"))
    table(data,"shap_sensitivity",("protocol","model","level","jaccard_mean","spearman_mean","sign_change_mean","absolute_price_change_usd_mean"))
    images("phase7","stability_comparison","shap_jaccard")
    with st.expander("Study limitations"):
        for item in data["limitations"]:
            st.write("• " + item)


def main():
    st.set_page_config(page_title="HouseXAI",layout="wide")
    st.sidebar.title("HouseXAI")
    page = st.sidebar.radio("Navigate",PAGES)
    st.title("HouseXAI" if page=="Home" else page)
    try:
        data = results()
        dict(zip(PAGES,(home,prediction_page,performance,explainability,reliability),strict=True))[page](data)
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        st.error(f"HouseXAI data unavailable. {exc}")


if __name__=="__main__":
    main()
