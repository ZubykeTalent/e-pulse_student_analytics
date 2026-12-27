import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="EduPulse | Student Performance & Risk Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# 2. SYNTHETIC DATASET & ML MODEL TRAINING (CACHED)
# ---------------------------------------------------------
@st.cache_data
def load_student_data() -> pd.DataFrame:
    np.random.seed(42)
    n_students = 400

    departments = ["Computer Science", "Engineering", "Business Admin", "Biological Sciences", "Mathematics"]
    study_modes = ["On-Campus", "Hybrid", "Remote"]

    dept = np.random.choice(departments, n_students, p=[0.28, 0.24, 0.20, 0.16, 0.12])
    mode = np.random.choice(study_modes, n_students, p=[0.55, 0.30, 0.15])
    attendance = np.clip(np.random.normal(82, 13, n_students), 40, 100).round(1)
    study_hours = np.clip(np.random.normal(14, 5.5, n_students), 1, 35).round(1)
    assignments_pct = np.clip(attendance * 0.55 + study_hours * 1.4 + np.random.normal(18, 8, n_students), 30, 100).round(1)
    previous_gpa = np.clip(np.random.normal(3.35, 0.75, n_students), 1.50, 5.00).round(2)
    sleep_hours = np.clip(np.random.normal(6.6, 1.2, n_students), 3.5, 9.5).round(1)

    # Compute realistic Final Exam Score (0-100)
    raw_score = (
        0.30 * attendance
        + 0.25 * assignments_pct
        + 0.90 * study_hours
        + 4.50 * previous_gpa
        + 0.80 * sleep_hours
        + np.random.normal(0, 4.5, n_students)
    )
    final_score = np.clip(raw_score, 25, 100).round(1)

    # Risk classification: At Risk if Final Score < 55 or Attendance < 65
    at_risk = ((final_score < 55) | (attendance < 65)).astype(int)

    df = pd.DataFrame({
        "Student_ID": [f"STU-{1001 + i}" for i in range(n_students)],
        "Department": dept,
        "Study_Mode": mode,
        "Attendance_Pct": attendance,
        "Weekly_Study_Hours": study_hours,
        "Assignments_Score": assignments_pct,
        "Previous_CGPA": previous_gpa,
        "Sleep_Hours": sleep_hours,
        "Final_Exam_Score": final_score,
        "Risk_Status": np.where(at_risk == 1, "At Risk", "On Track"),
        "At_Risk_Flag": at_risk
    })
    return df


@st.cache_resource
def train_risk_model(df: pd.DataFrame):
    features = [
        "Attendance_Pct",
        "Weekly_Study_Hours",
        "Assignments_Score",
        "Previous_CGPA",
        "Sleep_Hours"
    ]
    X = df[features]
    y = df["At_Risk_Flag"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=120, max_depth=6, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))

    importances = pd.Series(model.feature_importances_, index=[
        "Attendance (%)",
        "Weekly Study Hours",
        "Assignments Score",
        "Previous CGPA (5.0 scale)",
        "Sleep Hours / Night"
    ]).sort_values(ascending=True)

    return model, acc, importances


# ---------------------------------------------------------
# 3. AUTHENTICATION FLOW (STEP-BY-STEP GATE)
# ---------------------------------------------------------
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "user_role" not in st.session_state:
    st.session_state.user_role = ""


def login_screen():
    st.markdown("## 🎓 EduPulse: Student Academic Performance & Risk Analytics")
    st.caption("Interactive Data Visualization & Predictive Early-Intervention Platform")
    st.divider()

    col1, col2 = st.columns([1.15, 1], gap="large")

    with col1:
        st.subheader("Step 1: Reviewer & Educator Sign-In")
        st.info(
            "**Demo Access Credentials for Evaluators:**\n"
            "- **Username:** `educator`\n"
            "- **Password:** `edu2026`\n\n"
            "You can enter the credentials below or use the **Quick Demo Login** button."
        )

        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter educator")
            password = st.text_input("Password", type="password", placeholder="Enter edu2026")
            submitted = st.form_submit_button("Sign In to Dashboard", type="primary", use_container_width=True)

            if submitted:
                if username.strip().lower() == "educator" and password.strip() == "edu2026":
                    st.session_state.authenticated = True
                    st.session_state.user_role = "Academic Advisor (educator)"
                    st.rerun()
                else:
                    st.error("Invalid credentials. Please use `educator` / `edu2026` or click Quick Demo Login.")

        if st.button("⚡ 1-Click Quick Demo Login", use_container_width=True):
            st.session_state.authenticated = True
            st.session_state.user_role = "Academic Advisor (Demo)"
            st.rerun()

    with col2:
        st.subheader("Platform Walkthrough Guide")
        st.markdown(
            """
            1. **Sign In:** Authenticate via the portal on the left.
            2. **Filter & Explore (Step 2):** Use the left sidebar to slice student performance by Department, Study Mode, or upload your own CSV cohort.
            3. **Analyze Visual Insights (Step 3):** Inspect KPI metrics, score distributions, attendance correlations, and department benchmarks.
            4. **Run ML Risk Predictor (Step 4):** Input a student's academic metrics to compute their real-time **At-Risk Probability** using a trained Random Forest classifier.
            """
        )


# ---------------------------------------------------------
# 4. MAIN APPLICATION DASHBOARD
# ---------------------------------------------------------
def main_dashboard():
    # Initialize dataset in session state so users can also append new records
    if "student_df" not in st.session_state:
        st.session_state.student_df = load_student_data()

    df = st.session_state.student_df
    model, model_acc, feature_importances = train_risk_model(load_student_data())

    # Sidebar Navigation & Filters
    with st.sidebar:
        st.markdown(f"### 👤 {st.session_state.user_role}")
        if st.button("Log Out", use_container_width=True):
            st.session_state.authenticated = False
            st.rerun()

        st.divider()
        st.subheader("Step 2: Filter Cohort Data")

        selected_depts = st.multiselect(
            "Select Departments",
            options=sorted(df["Department"].unique()),
            default=sorted(df["Department"].unique())
        )

        selected_modes = st.multiselect(
            "Select Study Mode",
            options=sorted(df["Study_Mode"].unique()),
            default=sorted(df["Study_Mode"].unique())
        )

        min_att = st.slider("Minimum Attendance (%)", 40, 100, 40)

        st.divider()
        st.subheader("Optional: Upload Custom CSV")
        uploaded_file = st.file_uploader("Upload student CSV", type=["csv"], help="Must match template columns")
        if uploaded_file is not None:
            try:
                custom_df = pd.read_csv(uploaded_file)
                required_cols = {"Department", "Study_Mode", "Attendance_Pct", "Weekly_Study_Hours", "Assignments_Score", "Previous_CGPA", "Sleep_Hours", "Final_Exam_Score", "Risk_Status"}
                if required_cols.issubset(set(custom_df.columns)):
                    st.session_state.student_df = custom_df
                    df = custom_df
                    st.success("Custom cohort loaded!")
                else:
                    st.warning("CSV missing required columns. Using default cohort.")
            except Exception as e:
                st.error(f"Error reading file: {e}")

        # Download sample CSV for testers who want to test uploading
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Cohort CSV",
            data=csv_bytes,
            file_name="edupulse_student_cohort.csv",
            mime="text/csv",
            use_container_width=True
        )

    # Apply Filters
    filtered_df = df[
        (df["Department"].isin(selected_depts)) &
        (df["Study_Mode"].isin(selected_modes)) &
        (df["Attendance_Pct"] >= min_att)
    ]

    # Header
    st.title("🎓 EduPulse: Student Performance & Risk Analytics")
    st.caption("Follow Steps 2–4 using the sidebar filters and interactive tabs below.")

    if filtered_df.empty:
        st.warning("No students match your current filter selection. Please broaden your filters in the sidebar.")
        return

    # KPI Summary Row
    k1, k2, k3, k4 = st.columns(4)
    avg_score = filtered_df["Final_Exam_Score"].mean()
    avg_att = filtered_df["Attendance_Pct"].mean()
    at_risk_count = (filtered_df["Risk_Status"] == "At Risk").sum()
    at_risk_pct = (at_risk_count / len(filtered_df)) * 100

    k1.metric("Active Students Analyzed", f"{len(filtered_df):,}")
    k2.metric("Average Exam Score", f"{avg_score:.1f} / 100", delta=f"{avg_score - 65:.1f} vs Pass Target")
    k3.metric("Mean Attendance Rate", f"{avg_att:.1f}%")
    k4.metric("At-Risk Students Flagged", f"{at_risk_count} ({at_risk_pct:.1f}%)", delta_color="inverse")

    st.divider()

    # Step 3 & Step 4 Tabs
    tab_viz, tab_ml, tab_data = st.tabs([
        "📊 Step 3: Exploratory Data Visualization",
        "🤖 Step 4: Predictive Risk Simulator (ML)",
        "📋 Cohort Records & Export"
    ])

    # ---------------- TAB 1: DATA VISUALIZATION ----------------
    with tab_viz:
        c1, c2 = st.columns(2)

        with c1:
            fig_scatter = px.scatter(
                filtered_df,
                x="Attendance_Pct",
                y="Final_Exam_Score",
                color="Risk_Status",
                size="Weekly_Study_Hours",
                hover_data=["Student_ID", "Department", "Previous_CGPA"],
                color_discrete_map={"On Track": "#10B981", "At Risk": "#EF4444"},
                title="Attendance vs. Final Exam Score (Sized by Study Hours)",
                labels={"Attendance_Pct": "Attendance Rate (%)", "Final_Exam_Score": "Final Exam Score"}
            )
            fig_scatter.add_hline(y=55, line_dash="dash", line_color="gray", annotation_text="Pass Threshold (55)")
            st.plotly_chart(fig_scatter, use_container_width=True)

        with c2:
            dept_summary = (
                filtered_df.groupby(["Department", "Risk_Status"])
                .size()
                .reset_index(name="Student_Count")
            )
            fig_bar = px.bar(
                dept_summary,
                x="Department",
                y="Student_Count",
                color="Risk_Status",
                barmode="group",
                color_discrete_map={"On Track": "#3B82F6", "At Risk": "#F59E0B"},
                title="Student Risk Breakdown by Academic Department",
                labels={"Student_Count": "Number of Students"}
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        c3, c4 = st.columns(2)

        with c3:
            fig_box = px.box(
                filtered_df,
                x="Study_Mode",
                y="Final_Exam_Score",
                color="Study_Mode",
                title="Exam Score Distribution Across Learning Modes",
                labels={"Study_Mode": "Learning Mode", "Final_Exam_Score": "Final Exam Score"}
            )
            fig_box.update_layout(showlegend=False)
            st.plotly_chart(fig_box, use_container_width=True)

        with c4:
            fig_imp = px.bar(
                x=feature_importances.values,
                y=feature_importances.index,
                orientation="h",
                title=f"Key Drivers of Academic Risk (Model Accuracy: {model_acc:.1%})",
                labels={"x": "Relative Feature Importance", "y": "Student Metric"},
                color_discrete_sequence=["#6366F1"]
            )
            st.plotly_chart(fig_imp, use_container_width=True)

    # ---------------- TAB 2: PREDICTIVE ML SIMULATOR ----------------
    with tab_ml:
        st.subheader("Interactive Student Academic Risk Predictor")
        st.write(
            "Adjust the student parameters below and click **Predict Academic Risk** to evaluate "
            "intervention priority and optionally add the record into the live cohort dashboard."
        )

        with st.form("prediction_form"):
            p1, p2, p3 = st.columns(3)
            with p1:
                in_dept = st.selectbox("Department", sorted(df["Department"].unique()))
                in_mode = st.selectbox("Study Mode", sorted(df["Study_Mode"].unique()))
            with p2:
                in_att = st.slider("Attendance Rate (%)", 40.0, 100.0, 74.0, 0.5)
                in_hours = st.slider("Weekly Self-Study Hours", 1.0, 35.0, 10.0, 0.5)
            with p3:
                in_assign = st.slider("Continuous Assessment / Assignments (%)", 30.0, 100.0, 68.0, 0.5)
                in_cgpa = st.slider("Previous CGPA (5.00 Scale)", 1.50, 5.00, 3.10, 0.05)
                in_sleep = st.slider("Average Sleep Hours / Night", 3.5, 9.5, 6.0, 0.5)

            add_to_cohort = st.checkbox("Also append this simulated student to the live cohort dataset", value=True)
            predict_btn = st.form_submit_button("🔍 Predict Academic Risk", type="primary")

        if predict_btn:
            input_features = pd.DataFrame([{
                "Attendance_Pct": in_att,
                "Weekly_Study_Hours": in_hours,
                "Assignments_Score": in_assign,
                "Previous_CGPA": in_cgpa,
                "Sleep_Hours": in_sleep
            }])

            risk_prob = model.predict_proba(input_features)[0][1] * 100
            pred_label = "At Risk" if risk_prob >= 50 else "On Track"

            est_score = np.clip(
                0.30 * in_att + 0.25 * in_assign + 0.90 * in_hours + 4.50 * in_cgpa + 0.80 * in_sleep,
                25, 100
            )

            res_col1, res_col2 = st.columns([1, 1.3])
            with res_col1:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=risk_prob,
                    number={"suffix": "%"},
                    title={"text": "Predicted At-Risk Probability"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#EF4444" if risk_prob >= 50 else "#10B981"},
                        "steps": [
                            {"range": [0, 35], "color": "#D1FAE5"},
                            {"range": [35, 65], "color": "#FEF3C7"},
                            {"range": [65, 100], "color": "#FEE2E2"},
                        ],
                    }
                ))
                fig_gauge.update_layout(height=280, margin=dict(t=50, b=10, l=20, r=20))
                st.plotly_chart(fig_gauge, use_container_width=True)

            with res_col2:
                st.markdown("### Diagnostic Summary & Recommended Action")
                st.metric("Projected Final Exam Score", f"{est_score:.1f} / 100")

                if risk_prob >= 50:
                    st.error(f"**Status: {pred_label} ({risk_prob:.1f}% Risk Probability)**")
                    recommendations = []
                    if in_att < 75:
                        recommendations.append("Schedule advisor check-in to address class attendance (< 75%).")
                    if in_hours < 12:
                        recommendations.append("Assign peer study group to increase weekly study hours above 12 hrs.")
                    if in_assign < 65:
                        recommendations.append("Provide supplementary coursework tutoring for continuous assessments.")
                    if not recommendations:
                        recommendations.append("Monitor mid-semester progress closely and send automated study reminders.")
                    for rec in recommendations:
                        st.markdown(f"- {rec}")
                else:
                    st.success(f"**Status: {pred_label} ({risk_prob:.1f}% Risk Probability)**")
                    st.markdown("- Student metrics indicate strong academic standing. Maintain current study schedule.")

            if add_to_cohort:
                new_id = f"STU-{1001 + len(st.session_state.student_df)}"
                new_row = pd.DataFrame([{
                    "Student_ID": new_id,
                    "Department": in_dept,
                    "Study_Mode": in_mode,
                    "Attendance_Pct": in_att,
                    "Weekly_Study_Hours": in_hours,
                    "Assignments_Score": in_assign,
                    "Previous_CGPA": in_cgpa,
                    "Sleep_Hours": in_sleep,
                    "Final_Exam_Score": round(float(est_score), 1),
                    "Risk_Status": pred_label,
                    "At_Risk_Flag": 1 if pred_label == "At Risk" else 0
                }])
                st.session_state.student_df = pd.concat([new_row, st.session_state.student_df], ignore_index=True)
                st.toast(f"Added {new_id} to live cohort! Switch to Step 3 or Step 4 tabs to see updated totals.")

    # ---------------- TAB 3: DATA TABLE ----------------
    with tab_data:
        st.subheader("Filtered Student Cohort Records")
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# 5. APP ROUTER
# ---------------------------------------------------------
if not st.session_state.authenticated:
    login_screen()
else:
    main_dashboard()