import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Config
# -----------------------------
MODEL_FILE = "decision_tree_readmission_model.pkl"  # change if your saved file name is different

X_COLUMNS = [
    'race', 'gender', 'age', 'admission_type_id',
    'discharge_disposition_id', 'admission_source_id', 'time_in_hospital',
    'payer_code', 'medical_specialty', 'num_lab_procedures',
    'num_procedures', 'num_medications', 'number_outpatient',
    'number_emergency', 'number_inpatient', 'diag_1', 'diag_2', 'diag_3',
    'number_diagnoses', 'max_glu_serum', 'A1Cresult', 'metformin',
    'repaglinide', 'nateglinide', 'chlorpropamide', 'glimepiride',
    'acetohexamide', 'glipizide', 'glyburide', 'tolbutamide',
    'pioglitazone', 'rosiglitazone', 'acarbose', 'miglitol', 'troglitazone',
    'tolazamide', 'examide', 'citoglipton', 'insulin',
    'glyburide-metformin', 'glipizide-metformin',
    'glimepiride-pioglitazone', 'metformin-rosiglitazone',
    'metformin-pioglitazone', 'change', 'diabetesMed'
]

# -----------------------------
# Page setup
# -----------------------------
st.set_page_config(page_title="Readmission Risk Checker", page_icon="🏥", layout="wide")

st.title("🏥 30-Day Readmission Risk Checker")
st.caption("A lightweight, user-friendly Streamlit deployment of the final Decision Tree pipeline.")

# -----------------------------
# Load model
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

model = load_model()

# -----------------------------
# Helpers
# -----------------------------
def clamp_int(x, low, high, name):
    x = int(x)
    if x < low or x > high:
        raise ValueError(f"{name} must be between {low} and {high}.")
    return x

def get_cat_options(col_name, fallback=None, top_k=30):
    """
    Pull real categories from the OneHotEncoder inside your saved pipeline.
    This prevents mismatch issues (unknown categories).
    """
    try:
        pre = model.named_steps["preprocessor"]
        cat_pipe = pre.named_transformers_["cat"]
        ohe = cat_pipe.named_steps["onehot"]

        # cat_cols stored in ColumnTransformer: locate 'cat' transformer
        cat_cols = None
        for name, transformer, cols in pre.transformers_:
            if name == "cat":
                cat_cols = list(cols)
                break

        if (cat_cols is None) or (col_name not in cat_cols):
            return fallback if fallback else []

        idx = cat_cols.index(col_name)
        cats = list(ohe.categories_[idx])

        # Keep UI manageable: show top_k categories + "Other/Unknown" if present
        # (categories are already sorted by sklearn; not frequency-based)
        if len(cats) > top_k:
            cats = cats[:top_k]

        return cats
    except Exception:
        return fallback if fallback else []

def build_input_row(user_inputs):
    """
    Create a full 47-column row. Only a few values come from UI; the rest are safe defaults.
    """
    defaults = {
        # Demographic / admin
        "race": "Unknown",
        "gender": "Female",
        "age": 6,
        "admission_type_id": 1,
        "discharge_disposition_id": 1,
        "admission_source_id": 1,
        "time_in_hospital": 3,
        "payer_code": "Unknown",
        "medical_specialty": "Unknown",

        # Numeric utilisation
        "num_lab_procedures": 40,
        "num_procedures": 1,
        "num_medications": 10,
        "number_outpatient": 0,
        "number_emergency": 0,
        "number_inpatient": 0,
        "number_diagnoses": 5,

        # Diagnosis (set to valid category later via options if available)
        "diag_1": "Other",
        "diag_2": "Other",
        "diag_3": "Other",

        # Lab results
        "max_glu_serum": "None",
        "A1Cresult": "None",

        # Medication defaults
        "metformin": "no",
        "repaglinide": "no",
        "nateglinide": "no",
        "chlorpropamide": "no",
        "glimepiride": "no",
        "acetohexamide": "no",
        "glipizide": "no",
        "glyburide": "no",
        "tolbutamide": "no",
        "pioglitazone": "no",
        "rosiglitazone": "no",
        "acarbose": "no",
        "miglitol": "no",
        "troglitazone": "no",
        "tolazamide": "no",
        "examide": "no",
        "citoglipton": "no",
        "insulin": "no",
        "glyburide-metformin": "no",
        "glipizide-metformin": "no",
        "glimepiride-pioglitazone": "no",
        "metformin-rosiglitazone": "no",
        "metformin-pioglitazone": "no",

        # Change indicators
        "change": "No",
        "diabetesMed": "No",
    }

    defaults.update(user_inputs)
    row = {c: defaults[c] for c in X_COLUMNS}
    return pd.DataFrame([row])

def get_prob_class1(df_input):
    """
    Safely get probability of class 1 even if class ordering is [1,0] etc.
    """
    if not hasattr(model, "predict_proba"):
        return None
    probs = model.predict_proba(df_input)[0]
    # get classes from classifier step if available
    try:
        clf = model.named_steps["classifier"]
        classes = list(clf.classes_)
        proba_map = dict(zip(classes, probs))
        return float(proba_map.get(1, probs[-1]))
    except Exception:
        return float(probs[-1])

# -----------------------------
# Sidebar controls (simple + useful)
# -----------------------------
st.sidebar.header("⚙️ Controls")
show_prob = st.sidebar.toggle("Show probability", value=True)
threshold = st.sidebar.slider("High-risk threshold", 0.05, 0.95, 0.30, 0.05)
show_debug = st.sidebar.toggle("Show input row (debug)", value=False)

st.sidebar.markdown("---")
st.sidebar.write("Lower threshold = catch more high-risk patients (higher recall).")

# -----------------------------
# Build dropdown options from model categories (best practice)
# -----------------------------
race_opts = get_cat_options("race", fallback=["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Unknown"])
gender_opts = get_cat_options("gender", fallback=["Male", "Female"])
diag1_opts = get_cat_options("diag_1", fallback=["Other"])
diag2_opts = get_cat_options("diag_2", fallback=["Other"])
diag3_opts = get_cat_options("diag_3", fallback=["Other"])
max_glu_opts = get_cat_options("max_glu_serum", fallback=["None", "Norm", ">200", ">300"])
a1c_opts = get_cat_options("A1Cresult", fallback=["None", "Norm", ">7", ">8"])
change_opts = get_cat_options("change", fallback=["No", "Ch"])
diabmed_opts = get_cat_options("diabetesMed", fallback=["No", "Yes"])

drug_opts = get_cat_options("insulin", fallback=["no", "steady", "up", "down"])  # typical
if not drug_opts:
    drug_opts = ["no", "steady", "up", "down"]

# -----------------------------
# Main UI (much simpler)
# -----------------------------
st.subheader("Enter key encounter details (quick form)")

# Safe defaults (always defined even if user doesn't open Advanced)
diag_1, diag_2, diag_3 = "Other", "Other", "Other"
insulin, metformin, glipizide = "no", "no", "no"

with st.form("quick_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        race = st.selectbox("Race", race_opts if race_opts else ["Unknown"])
        gender = st.selectbox("Gender", gender_opts if gender_opts else ["Female", "Male"])
        age = st.slider("Age group (0=0-10 ... 9=90-100)", 0, 9, 6)

    with c2:
        time_in_hospital = st.number_input("Time in hospital (days)", 1, 30, 3, 1)
        num_medications = st.number_input("Number of medications", 0, 100, 10, 1)
        num_lab_procedures = st.number_input("Number of lab procedures", 0, 200, 40, 1)

    with c3:
        number_inpatient = st.number_input("Inpatient visits (past year)", 0, 50, 0, 1)
        number_emergency = st.number_input("Emergency visits (past year)", 0, 50, 0, 1)
        number_outpatient = st.number_input("Outpatient visits (past year)", 0, 50, 0, 1)

    st.markdown("---")
    c4, c5, c6 = st.columns(3)

    with c4:
      admission_type_map = {
        1: "Emergency",
        2: "Urgent",
        3: "Elective",
        4: "Newborn",
        5: "Not Available",
        6: "NULL",
        7: "Trauma Center",
        8: "Not Mapped"
      }

      admission_type_label = st.selectbox(
        "Admission Type",
        options=[f"{k} - {v}" for k, v in admission_type_map.items()],
        index=0
      )

      admission_type_id = int(admission_type_label.split(" - ")[0])

      admission_source_id = st.selectbox(
        "Admission Source ID",
        list(range(1, 26)),
        index=0
      )


    with c5:
        discharge_disposition_id = st.selectbox("Discharge disposition ID", list(range(1, 31)), index=0)
        number_diagnoses = st.number_input("Number of diagnoses", 1, 20, 5, 1)

    with c6:
        A1Cresult = st.selectbox("A1C result", a1c_opts if a1c_opts else ["None"])
        max_glu_serum = st.selectbox("Max glucose serum", max_glu_opts if max_glu_opts else ["None"])
        change = st.selectbox("Change in diabetic meds", change_opts if change_opts else ["No", "Ch"])
        diabetesMed = st.selectbox("Diabetes medication prescribed", diabmed_opts if diabmed_opts else ["No", "Yes"])

    st.markdown("### Optional (Advanced)")
    with st.expander("Advanced: diagnosis + insulin (optional)"):
      st.caption("Only change these if you know what they mean. Leaving defaults is fine.")
      d1, d2 = st.columns(2)

    with d1:
        st.write("Diagnosis groups are defaulted to **Other** for usability.")
        # Keep them fixed as Other (no dropdown)
        diag_1, diag_2, diag_3 = "Other", "Other", "Other"

    with d2:
        insulin = st.selectbox("Insulin", drug_opts, index=drug_opts.index("no") if "no" in drug_opts else 0)
        metformin = st.selectbox("Metformin", drug_opts, index=drug_opts.index("no") if "no" in drug_opts else 0)
        glipizide = st.selectbox("Glipizide", drug_opts, index=drug_opts.index("no") if "no" in drug_opts else 0)


    submitted = st.form_submit_button("🔍 Predict risk")

# -----------------------------
# Predict
# -----------------------------
if submitted:
    try:
        # Basic validations
        time_in_hospital = clamp_int(time_in_hospital, 1, 30, "Time in hospital")
        num_medications = clamp_int(num_medications, 0, 100, "Number of medications")
        num_lab_procedures = clamp_int(num_lab_procedures, 0, 200, "Number of lab procedures")

        number_inpatient = clamp_int(number_inpatient, 0, 50, "Inpatient visits")
        number_emergency = clamp_int(number_emergency, 0, 50, "Emergency visits")
        number_outpatient = clamp_int(number_outpatient, 0, 50, "Outpatient visits")
        number_diagnoses = clamp_int(number_diagnoses, 1, 20, "Number of diagnoses")

        user_inputs = {
            "race": race,
            "gender": gender,
            "age": int(age),

            "admission_type_id": int(admission_type_id),
            "admission_source_id": int(admission_source_id),
            "discharge_disposition_id": int(discharge_disposition_id),

            "time_in_hospital": time_in_hospital,
            "num_medications": num_medications,
            "num_lab_procedures": num_lab_procedures,

            "number_inpatient": number_inpatient,
            "number_emergency": number_emergency,
            "number_outpatient": number_outpatient,
            "number_diagnoses": number_diagnoses,

            "A1Cresult": A1Cresult,
            "max_glu_serum": max_glu_serum,
            "change": change,
            "diabetesMed": diabetesMed,
        }

        # Advanced options only exist if expander used (Streamlit still defines variables)
        # Use safe defaults if not available
        user_inputs["diag_1"] = diag_1,
        user_inputs["diag_2"] = diag_2,
        user_inputs["diag_3"] = diag_3,
        user_inputs["insulin"] = locals().get("insulin", "no")
        user_inputs["metformin"] = locals().get("metformin", "no")
        user_inputs["glipizide"] = locals().get("glipizide", "no")

        df_input = build_input_row(user_inputs)

        pred_class = int(model.predict(df_input)[0])
        pred_prob = get_prob_class1(df_input) if show_prob else None

        st.subheader("✅ Prediction Result")

        if pred_prob is not None:
            st.metric("Probability of <30-day readmission", f"{pred_prob:.6f}")
            st.caption("Note: Decision Tree probabilities are often 0 or 1 due to pure leaf nodes.")
            high_risk = pred_prob >= threshold
        else:
            high_risk = (pred_class == 1)

        if high_risk:
            st.error("High risk: patient may be readmitted within **30 days**.")
            st.info("Suggested action: earlier follow-up, discharge planning support, medication review.")
        else:
            st.success("Lower risk: patient is less likely to be readmitted within **30 days**.")

        if show_debug:
            with st.expander("Debug: input row sent to the model"):
                st.dataframe(df_input)

    except Exception as e:
        st.warning("⚠️ Unable to generate prediction due to invalid input.")
        st.write(f"Details: {e}")

# -----------------------------
# About section
# -----------------------------
st.markdown("---")
with st.expander("ℹ️ About this app"):
    st.write(
        """
        This Streamlit app deploys a trained **Decision Tree** model using a scikit-learn Pipeline.
        The Pipeline includes preprocessing (OneHotEncoder for categorical features), so the app only needs
        to send a row with the **same feature columns** used during training.
        
        **Note:** This dataset is imbalanced, so the app includes a threshold slider to control how strict
        the “High risk” flag is.
        """
    )
