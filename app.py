
"""
DineSense Analytics
Restaurant Customer Experience Intelligence System

A research decision-support prototype integrating:
- Statistical risk prediction
- Explainable predictions
- Customer feedback mining
- Comparative model evaluation
- Responsible model monitoring
"""

from pathlib import Path
import ast
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.prediction_engine import (
    load_model,
    parse_ratings,
    predict_ratings
)


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DineSense Analytics",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "reports" / "results"

FIGURES = ROOT / "reports" / "figures"

PRIMARY = "#087F8C"

SECONDARY = "#14B8A6"

NAVY = "#102B3D"

WARNING = "#D97706"

DANGER = "#DC2626"


# ============================================================
# 2. APPLICATION STYLING
# ============================================================

st.markdown(
    """
    <style>

    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        background: linear-gradient(
            120deg,
            #102B3D,
            #087F8C
        );
        padding: 32px;
        border-radius: 18px;
        margin-bottom: 25px;
        color: white;
    }

    .hero h1 {
        color: white;
        font-size: 2.5rem;
        margin-bottom: 8px;
    }

    .hero p {
        color: #D5F5F3;
        font-size: 1.05rem;
        margin-bottom: 0;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        padding: 16px;
    }

    .footer {
        text-align: center;
        opacity: 0.7;
        font-size: 0.85rem;
        padding: 18px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. LOAD VERIFIED PROJECT ARTIFACTS
# ============================================================

@st.cache_resource
def get_model():

    return load_model()


@st.cache_data
def read_csv(filename):

    path = RESULTS / filename

    if not path.exists():

        raise FileNotFoundError(
            f"Required result file missing: {filename}"
        )

    return pd.read_csv(path)


@st.cache_data
def read_json(filename):

    path = RESULTS / filename

    if not path.exists():

        raise FileNotFoundError(
            f"Required summary missing: {filename}"
        )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


try:

    model = get_model()

    evaluation = read_json(
        "final_test_evaluation_summary.json"
    )

    recommendation = read_json(
        "model_recommendation_summary.json"
    )

    nlp_summary = read_json(
        "nlp_preprocessing_summary.json"
    )

    comparison = read_csv(
        "final_test_model_comparison.csv"
    )

except Exception as error:

    st.error(
        f"Application initialization failed: {error}"
    )

    st.stop()


# ============================================================
# 4. REUSABLE DISPLAY FUNCTIONS
# ============================================================

def hero(title, subtitle):

    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_figure(folder, filename):

    path = FIGURES / folder / filename

    if path.exists():

        st.image(
            str(path),
            width="stretch"
        )

    else:

        st.warning(
            f"Figure unavailable: {filename}"
        )


def section_intro(title, description):

    st.header(title)

    st.write(description)


def display_table(data):

    st.dataframe(
        data,
        width="stretch",
        hide_index=True
    )


def model_label(name):

    labels = {

        "Enhanced_Logistic_Regression":
            "Enhanced logistic regression",

        "Random_Forest":
            "Random Forest",

        "Baseline":
            "Baseline"
    }

    return labels.get(
        name,
        name
    )


def probability_gauge(probability, threshold):

    color = (

        WARNING

        if probability >= threshold

        else SECONDARY
    )

    figure = go.Figure(

        go.Indicator(

            mode="gauge+number",

            value=probability * 100,

            number={
                "suffix": "%",
                "valueformat": ".2f"
            },

            title={
                "text": "Estimated negative review risk"
            },

            gauge={

                "axis": {
                    "range": [0, 100]
                },

                "bar": {
                    "color": color
                },

                "steps": [

                    {
                        "range": [
                            0,
                            threshold * 100
                        ],

                        "color": "#D1FAE5"
                    },

                    {
                        "range": [
                            threshold * 100,
                            100
                        ],

                        "color": "#FDE68A"
                    }
                ],

                "threshold": {

                    "line": {
                        "color": DANGER,
                        "width": 4
                    },

                    "thickness": 0.8,

                    "value": threshold * 100
                }
            }
        )
    )

    figure.update_layout(

        height=300,

        margin=dict(
            l=25,
            r=25,
            t=70,
            b=15
        )
    )

    return figure


# ============================================================
# 5. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.title("🍽️ DineSense")

    st.caption(
        "Customer Experience Intelligence"
    )

    st.divider()

    page = st.radio(

        "Navigation",

        [

            "Executive Overview",

            "Risk Prediction",

            "Model Explainability",

            "Customer Feedback",

            "Model Performance",

            "Monitoring and Ethics"
        ]
    )

    st.divider()

    st.subheader("Deployment information")

    st.write(
        "**Model:** Enhanced logistic regression"
    )

    st.write(
        f"**Alert threshold:** "
        f"{model['classification_threshold']:.0%}"
    )

    st.write(
        f"**Minimum history:** "
        f"{model['minimum_prior_reviews']} reviews"
    )

    st.info(
        "Research prototype — human review required."
    )

    st.caption(
        "DSC8203 | Data Science Lifecycle"
    )

    st.caption(
        "Uganda Christian University"
    )


# ============================================================
# 6. EXECUTIVE OVERVIEW
# ============================================================

if page == "Executive Overview":

    hero(

        "DineSense Analytics",

        "Predictive risk assessment and customer "
        "feedback intelligence for restaurant management."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Modelled reviews",
        "51,138"
    )

    c2.metric(
        "Restaurants",
        "487"
    )

    c3.metric(

        "Held-out ROC-AUC",

        f"{model['evaluation_metadata']['test_roc_auc']:.2%}"
    )

    c4.metric(

        "Text reviews analysed",

        f"{nlp_summary['final_documents']:,}"
    )

    st.divider()

    left, right = st.columns([3, 2])

    with left:

        st.subheader("Business problem")

        st.write(
            "Restaurant managers often identify customer "
            "experience problems only after negative "
            "feedback has been published."
        )

        st.write(
            "DineSense estimates the probability that "
            "the next customer review will receive "
            "one or two stars, using only previously "
            "observed rating information."
        )

        st.subheader("Decision-support objectives")

        st.markdown(
            """
            - Identify elevated negative review risk.
            - Support prioritisation of quality investigations.
            - Explain historical factors contributing to risk.
            - Discover recurring customer feedback themes.
            - Support responsible performance monitoring.
            """
        )

    with right:

        st.subheader("Key research findings")

        st.metric(

            "Negative reviews detected",

            "975",

            help="True positives on the final holdout."
        )

        st.metric(

            "Negative review recall",

            f"{model['evaluation_metadata']['test_recall']:.2%}"
        )

        st.metric(

            "Log-loss reduction vs baseline",

            f"{recommendation['operational_improvements']['log_loss_reduction_vs_baseline_pct']:.2f}%"
        )

        st.metric(

            "Service complaint theme negative rate",

            "69.11%"
        )

    st.divider()

    st.subheader("Data science lifecycle")

    stages = [

        "Business understanding",

        "Data understanding",

        "Data preparation",

        "Modelling",

        "Evaluation",

        "Deployment"
    ]

    columns = st.columns(6)

    for index, stage in enumerate(stages):

        with columns[index]:

            st.success(
                f"{index + 1}. {stage}"
            )

    st.warning(
        "The study uses historical Yelp restaurant data "
        "from selected North American markets. "
        "It has not established prospective performance "
        "or generalisability to Uganda."
    )


# ============================================================
# 7. INTERACTIVE RISK PREDICTION
# ============================================================

elif page == "Risk Prediction":

    hero(

        "Customer Experience Risk",

        "Estimate next-review risk from chronological "
        "historical ratings."
    )

    scenarios = read_csv(
        "illustrative_prediction_scenarios.csv"
    )

    scenario_names = [

        "Custom rating history"

    ] + scenarios["scenario"].tolist()

    selected = st.selectbox(

        "Choose an illustrative scenario",

        scenario_names,

        format_func=lambda value:
            value.replace("_", " ")
    )

    if selected == "Custom rating history":

        default_text = "5, 4, 4, 3, 5, 2, 4, 3, 2, 1"

    else:

        row = scenarios.loc[
            scenarios["scenario"] == selected
        ].iloc[0]

        default_text = ", ".join(

            map(
                str,
                ast.literal_eval(
                    row["historical_ratings"]
                )
            )
        )

    with st.form("prediction_form"):

        ratings_text = st.text_area(

            "Historical star ratings",

            value=default_text,

            height=120,

            key=f"ratings_{selected}",

            help=(
                "Enter at least five whole-number "
                "ratings between 1 and 5, from "
                "oldest to newest."
            )
        )

        st.caption(
            "Enter historical ratings only. "
            "Do not enter customer names or personal data."
        )

        submitted = st.form_submit_button(

            "Calculate negative review risk",

            type="primary",

            width="stretch"
        )

    if submitted:

        try:

            ratings = parse_ratings(
                ratings_text
            )

            result = predict_ratings(
                ratings,
                model
            )

            st.session_state["prediction_result"] = result

            st.session_state["prediction_ratings"] = ratings

        except ValueError as error:

            st.session_state.pop(
                "prediction_result",
                None
            )

            st.session_state.pop(
                "prediction_ratings",
                None
            )

            st.error(str(error))

    if "prediction_result" in st.session_state:

        result = st.session_state[
            "prediction_result"
        ]

        ratings = st.session_state[
            "prediction_ratings"
        ]

        features = result["features"]

        prediction = result["prediction"]

        st.caption(
            "Results below correspond to the most "
            "recent successfully submitted rating history."
        )

        left, right = st.columns(2)

        with left:

            st.plotly_chart(

                probability_gauge(

                    prediction["probability"],

                    prediction["threshold"]
                ),

                width="stretch"
            )

        with right:

            st.subheader("Prediction result")

            st.metric(

                "Estimated negative review probability",

                f"{prediction['probability']:.2%}"
            )

            st.write(

                "**95% conditional confidence interval:** "

                f"{prediction['lower_95']:.2%} – "

                f"{prediction['upper_95']:.2%}"
            )

            st.write(

                "**Alert threshold:** "

                f"{prediction['threshold']:.0%}"
            )

            if prediction["elevated_risk_alert"]:

                st.warning(
                    "Elevated risk: management investigation "
                    "is recommended."
                )

            else:

                st.success(
                    "Below alert threshold: continue "
                    "routine monitoring."
                )

            if prediction["threshold_inside_interval"]:

                st.warning(
                    "The confidence interval crosses or "
                    "touches the alert threshold."
                )

        st.caption(
            "The interval describes conditional coefficient "
            "uncertainty in the estimated probability. "
            "It excludes calibration parameter uncertainty "
            "and is not an interval for an individual outcome."
        )

        st.divider()

        st.subheader("Historical rating profile")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(

            "Prior reviews",

            features["prior_review_count"]
        )

        c2.metric(

            "Historical mean",

            f"{features['historical_mean_rating']:.2f}/5"
        )

        c3.metric(

            "Recent five-review mean",

            f"{features['recent_mean_rating']:.2f}/5"
        )

        c4.metric(

            "Rating trend",

            f"{features['rating_trend']:+.2f}"
        )

        history = pd.DataFrame({

            "Review": np.arange(
                1,
                len(ratings) + 1
            ),

            "Stars": ratings
        })

        figure = px.line(

            history,

            x="Review",

            y="Stars",

            markers=True,

            title="Chronological customer rating history"
        )

        figure.update_traces(
            line_color=PRIMARY
        )

        figure.update_yaxes(
            range=[0.8, 5.2],
            dtick=1
        )

        figure.add_hline(

            y=features["historical_mean_rating"],

            line_dash="dash",

            annotation_text="Historical mean"
        )

        st.plotly_chart(
            figure,
            width="stretch"
        )

        with st.expander(
            "View all engineered model features"
        ):

            feature_table = pd.DataFrame({

                "Feature": list(
                    features.keys()
                ),

                "Value": list(
                    features.values()
                )
            })

            display_table(feature_table)

        st.subheader("Management recommendations")

        for index, advice in enumerate(

            result["recommendations"],

            start=1
        ):

            st.write(
                f"**{index}.** {advice}"
            )

        st.info(
            "Open Model Explainability in the sidebar "
            "to investigate the factors contributing "
            "to this prediction."
        )


# ============================================================
# 8. MODEL EXPLAINABILITY
# ============================================================

elif page == "Model Explainability":

    hero(

        "Explainable Predictions",

        "Understand the historical factors contributing "
        "to estimated customer experience risk."
    )

    if "prediction_result" not in st.session_state:

        st.info(
            "Generate a prediction in the Risk Prediction "
            "section first."
        )

    else:

        result = st.session_state[
            "prediction_result"
        ]

        prediction = result["prediction"]

        explanation = result["explanation"]

        contributions = explanation[
            "contributions"
        ].copy()

        c1, c2, c3 = st.columns(3)

        c1.metric(

            "Reference probability",

            f"{explanation['reference_probability']:.2%}"
        )

        c2.metric(

            "Current estimated risk",

            f"{prediction['probability']:.2%}"
        )

        difference = (

            prediction["probability"]

            - explanation["reference_probability"]
        )

        c3.metric(

            "Difference from reference",

            f"{difference * 100:+.2f} pp"
        )

        contributions["Effect"] = np.where(

            contributions["log_odds_contribution"] > 0,

            "Risk increasing",

            np.where(

                contributions["log_odds_contribution"] < 0,

                "Risk decreasing",

                "Neutral"
            )
        )

        figure = px.bar(

            contributions.sort_values(
                "absolute_contribution"
            ),

            x="log_odds_contribution",

            y="label",

            color="Effect",

            orientation="h",

            color_discrete_map={

                "Risk increasing": WARNING,

                "Risk decreasing": SECONDARY,

                "Neutral": "#94A3B8"
            },

            title=(
                "Contribution relative to the "
                "training reference profile"
            )
        )

        figure.add_vline(
            x=0,
            line_color="#94A3B8"
        )

        figure.update_layout(

            xaxis_title="Contribution to calibrated log-odds",

            yaxis_title="Historical feature",

            height=420
        )

        st.plotly_chart(
            figure,
            width="stretch"
        )

        st.subheader("Detailed explanation")

        display_table(

            contributions[

                [

                    "label",

                    "log_odds_contribution",

                    "direction"
                ]
            ]
        )

        st.success(
            "Additive explanation consistency verified."
        )

        st.subheader("How to interpret the explanation")

        st.write(
            "Positive contributions increase estimated "
            "log-odds relative to the reference profile. "
            "Negative contributions reduce them."
        )

        st.write(
            "The previous-rating contribution combines "
            "the linear and quadratic terms."
        )

        st.warning(
            "These are model-based associations, "
            "not causal effects or percentage-point "
            "contributions. The reference profile is "
            "a statistical benchmark, not an ideal restaurant."
        )

    st.divider()

    st.subheader("Nonlinear previous-rating relationship")

    show_figure(

        "final_statistical",

        "03_nonlinear_rating_effect.png"
    )


# ============================================================
# 9. CUSTOMER FEEDBACK INTELLIGENCE
# ============================================================

elif page == "Customer Feedback":

    hero(

        "Customer Feedback Intelligence",

        "Explore historical review themes and "
        "identify operational investigation priorities."
    )

    themes = read_csv(
        "nlp_cluster_summary.csv"
    )

    insights = read_csv(
        "dashboard_nlp_insights.csv"
    )

    clustering = read_json(
        "nlp_clustering_summary.json"
    )

    labels = {

        0: "Bar and nightlife",

        1: "Service delays and complaints",

        2: "Burger experiences",

        3: "Mexican cuisine",

        4: "General food and menu",

        5: "Specialty dining",

        6: "Pizza experiences",

        7: "Positive customer experiences",

        8: "Breakfast and brunch"
    }

    themes["Theme"] = themes["cluster"].map(
        labels
    )

    themes["Negative review rate (%)"] = (

        themes["negative_rate"] * 100
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Documents",
        f"{clustering['documents']:,}"
    )

    c2.metric(
        "Restaurants",
        clustering["restaurants"]
    )

    c3.metric(
        "Themes",
        clustering["selected_clusters"]
    )

    c4.metric(

        "Overall negative rate",

        f"{clustering['overall_negative_rate']:.2%}"
    )

    figure = px.bar(

        themes.sort_values(
            "Negative review rate (%)"
        ),

        x="Negative review rate (%)",

        y="Theme",

        orientation="h",

        color="Negative review rate (%)",

        color_continuous_scale=[
            "#14B8A6",
            "#F59E0B",
            "#DC2626"
        ],

        hover_data=[
            "documents",
            "restaurants",
            "negative_documents"
        ],

        title="Negative review prevalence by feedback theme"
    )

    figure.add_vline(

        x=clustering["overall_negative_rate"] * 100,

        line_dash="dash",

        annotation_text="Corpus average"
    )

    figure.update_layout(
        height=520
    )

    st.plotly_chart(
        figure,
        width="stretch"
    )

    selected_theme = st.selectbox(

        "Investigate a feedback theme",

        list(labels.keys()),

        index=1,

        format_func=lambda value:
            labels[value]
    )

    selected_row = themes.loc[

        themes["cluster"] == selected_theme

    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(

        "Documents",

        int(selected_row["documents"])
    )

    c2.metric(

        "Negative review prevalence",

        f"{selected_row['negative_rate']:.2%}"
    )

    c3.metric(

        "Mean star rating",

        f"{selected_row['mean_stars']:.2f}/5"
    )

    actions = {

        0: (
            "Investigate beverage service, atmosphere "
            "and customer experience during busy periods."
        ),

        1: (
            "Investigate waiting times, order accuracy, "
            "staff communication and complaint resolution."
        ),

        2: (
            "Review food preparation consistency "
            "and order fulfilment."
        ),

        3: (
            "Review menu quality, ingredient consistency "
            "and customer expectations."
        ),

        4: (
            "Investigate food quality, portion consistency "
            "and menu execution."
        ),

        5: (
            "Investigate locally relevant specialty dining "
            "practices without generalising the cluster."
        ),

        6: (
            "Review pizza preparation, order accuracy "
            "and product consistency."
        ),

        7: (
            "Identify and maintain effective service "
            "and customer experience practices."
        ),

        8: (
            "Review breakfast service, preparation "
            "consistency and peak-period staffing."
        )
    }

    st.info(
        actions[selected_theme]
    )

    if selected_theme == 5:

        st.warning(
            "Approximately 84.62% of this cluster's "
            "documents originate from one restaurant. "
            "Its findings are not representative of "
            "specialty dining generally."
        )

    st.subheader("Integrated NLP insights")

    display_table(insights)

    with st.expander(
        "View clustering visualisation"
    ):

        show_figure(

            "clustering",

            "02_cluster_visualization.png"
        )

    st.warning(
        "Cluster separation is weak "
        "(common-space silhouette approximately 0.0082). "
        "The themes are exploratory and may overlap. "
        "They provide indirect operational context and "
        "are not inputs to the frozen predictive model."
    )


# ============================================================
# 10. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    hero(

        "Predictive Model Evaluation",

        "Compare frozen models on the same "
        "chronological held-out dataset."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(

        "Test observations",

        f"{evaluation['test_observations']:,}"
    )

    c2.metric(

        "Test restaurants",

        evaluation["test_restaurants"]
    )

    c3.metric(

        "Negative review prevalence",

        f"{evaluation['negative_prevalence']:.2%}"
    )

    performance = comparison.copy()

    performance["Model"] = performance[
        "model"
    ].map(model_label)

    metric = st.selectbox(

        "Select comparison metric",

        [

            "roc_auc",

            "average_precision",

            "f1_score",

            "recall",

            "precision",

            "balanced_accuracy",

            "accuracy",

            "log_loss",

            "brier_score"
        ]
    )

    lower_is_better = metric in {

        "log_loss",

        "brier_score"
    }

    st.caption(

        "Lower values are better."

        if lower_is_better

        else "Higher values are better."
    )

    figure = px.bar(

        performance,

        x="Model",

        y=metric,

        color="Model",

        text_auto=".4f",

        title=metric.replace(
            "_",
            " "
        ).upper(),

        color_discrete_sequence=[
            PRIMARY,
            SECONDARY,
            "#94A3B8"
        ]
    )

    figure.update_layout(
        showlegend=False,
        height=400
    )

    st.plotly_chart(
        figure,
        width="stretch"
    )

    st.subheader("Complete held-out results")

    display_table(

        performance[

            [

                "Model",

                "accuracy",

                "balanced_accuracy",

                "precision",

                "recall",

                "f1_score",

                "roc_auc",

                "average_precision",

                "log_loss",

                "brier_score"
            ]
        ].round(4)
    )

    st.subheader("Recommended model")

    st.success(
        "Enhanced logistic regression"
    )

    for reason in recommendation["selection_basis"]:

        st.write(
            f"• {reason}"
        )

    st.warning(
        "Paired bootstrap confidence intervals include "
        "zero. Statistical superiority over Random Forest "
        "has not been established."
    )

    tab1, tab2, tab3, tab4 = st.tabs(

        [

            "ROC curves",

            "Precision-recall",

            "Calibration",

            "Confusion matrices"
        ]
    )

    with tab1:

        show_figure(

            "final_evaluation",

            "01_final_roc_comparison.png"
        )

    with tab2:

        show_figure(

            "final_evaluation",

            "02_final_precision_recall.png"
        )

    with tab3:

        show_figure(

            "final_evaluation",

            "03_final_calibration.png"
        )

    with tab4:

        show_figure(

            "final_evaluation",

            "04_final_confusion_matrices.png"
        )

    st.subheader("Restaurant-cluster uncertainty")

    intervals = read_csv(
        "final_test_confidence_intervals.csv"
    )

    display_table(
        intervals.round(4)
    )

    st.subheader("Paired model differences")

    paired = read_csv(
        "paired_model_comparison.csv"
    )

    display_table(
        paired.round(6)
    )


# ============================================================
# 11. MONITORING AND ETHICS
# ============================================================

elif page == "Monitoring and Ethics":

    hero(

        "Responsible Model Deployment",

        "Monitor performance, investigate drift and "
        "maintain human oversight."
    )

    st.subheader("Historical temporal performance")

    temporal = read_csv(
        "temporal_test_performance.csv"
    )

    selected_temporal = temporal.loc[

        temporal["model"]

        == "Enhanced_Logistic_Regression"

    ].copy()

    figure = go.Figure()

    figure.add_trace(

        go.Scatter(

            x=selected_temporal["year"],

            y=selected_temporal[
                "observed_negative_rate"
            ] * 100,

            mode="lines+markers",

            name="Observed negative rate"
        )
    )

    figure.add_trace(

        go.Scatter(

            x=selected_temporal["year"],

            y=selected_temporal[
                "mean_predicted_risk"
            ] * 100,

            mode="lines+markers",

            name="Mean predicted risk"
        )
    )

    figure.update_layout(

        title="Historical probability monitoring",

        xaxis_title="Year",

        yaxis_title="Percentage",

        height=380
    )

    st.plotly_chart(
        figure,
        width="stretch"
    )

    st.caption(
        "These are retrospective evaluation results, "
        "not live operational monitoring. "
        "The 2022 period contains only 226 observations."
    )

    st.subheader("Proposed monitoring policy")

    monitoring = pd.DataFrame({

        "Indicator": [

            "Negative review prevalence",

            "ROC-AUC",

            "Log loss",

            "Calibration gap",

            "Missing or invalid inputs",

            "Restaurant subgroup performance"
        ],

        "Suggested frequency": [

            "Monthly",

            "Monthly when outcomes are available",

            "Monthly when outcomes are available",

            "Monthly",

            "Every prediction",

            "Quarterly"
        ],

        "Proposed investigation trigger": [

            "Change of at least 5 percentage points",

            "Decrease of at least 0.05",

            "Increase of at least 10%",

            "Absolute gap above 5 percentage points",

            "Any invalid input",

            "Persistent material performance differences"
        ]
    })

    display_table(monitoring)

    st.caption(
        "These are illustrative monitoring triggers, "
        "not empirically validated deployment standards. "
        "They require stakeholder agreement and "
        "prospective validation."
    )

    st.subheader("Model limitations")

    for limitation in recommendation["limitations"]:

        st.write(
            f"• {limitation}"
        )

    st.subheader("Responsible use requirements")

    st.markdown(
        """
        - Use predictions to support investigation,
          not automatic disciplinary action.
        - Avoid collecting unnecessary personal information.
        - Confirm customer complaints through human review.
        - Do not interpret associations as causal effects.
        - Monitor false alerts and missed negative reviews.
        - Validate performance on recent local data
          before operational adoption.
        - Recalibrate or retrain only after documented
          evaluation and approval.
        """
    )

    st.error(
        "Dataset governance: redistribution permissions "
        "remain unresolved. Keep the dataset and "
        "restricted derived artifacts local until "
        "appropriate authorization is established."
    )

    st.info(
        "Deployment status: research prototype "
        "requiring prospective validation."
    )


# ============================================================
# 12. APPLICATION FOOTER
# ============================================================

st.divider()

st.markdown(

    """
    <div class="footer">
        DineSense Analytics |
        DSC8203 Data Science Lifecycle |
        Uganda Christian University
        <br>
        Academic research prototype —
        not an autonomous management decision system.
    </div>
    """,

    unsafe_allow_html=True
)
