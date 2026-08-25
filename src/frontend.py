import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import pickle
import plotly.express as px
import time
import os
from worker import DEHB_Worker
from shade_ils import SHADE_DEHB_ILS
import threading
import json
from streamlit_autorefresh import st_autorefresh

meta_file = "meta_knowledge.csv"


def get_user_log_dir():
    """
    Generates a unique logging directory based on the user's Streamlit session ID
    to ensure multi-user isolation.
    """
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        ctx = get_script_run_ctx()
        if ctx is not None:
            return f"./temp_logs/{ctx.session_id}"
    except Exception:
        pass
    return "./temp_logs/default_session"


def local_css():
    """
    Applies custom CSS styling for button interactions and customized Streamlit tabs
    """
    st.markdown("""
        <style>
        div.stButton > button {
            border-radius: 5px;
            font-weight: 600;
            border: 1px solid #dcdcdc;
            background-color: #018730; 
            color: white;
            transition: all 0.3s;
        }
        div.stButton > button:hover {
            border-color: #018730;
            color: #018730;
            background-color: #f0f7ff;
        }
        .stTabs [data-baseweb="tab-list"] {
            display: flex;
            justify-content: center;
            background-color: #018730;
            border-bottom: 2px solid #e0e0e0;
        }
        .stTabs [data-baseweb="tab"] {
            height: 50px;
            white-space: pre-wrap;
            gap: 1px;
            padding: 10px 20px;
            font-weight: 600;
            color: white;
            transition: all 0.2s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            background-color: #f1f3f5;
            color: #007BFF;
        }
        .stTabs [aria-selected="true"] {
            background-color: #f1f3f5;
            color: #007BFF;
            border-color: #004719;
            box-shadow: 0px 4px 10px rgba(0, 123, 255, 0.2);
        }
        .stTabs [data-baseweb="tab"]:focus {
            outline: none;
        }
        </style>
    """, unsafe_allow_html=True)


def create_donut_chart(value, label, color):
    """
    Generates a custom Plotly donut chart to display structural model distributions
    """
    fig = go.Figure(go.Pie(
        values=[value, 0], hole=.65,
        marker_colors=[color, '#018730'],
        textinfo='none', hoverinfo='none'
    ))
    fig.update_layout(
        annotations=[dict(text=str(value), x=0.5, y=0.5, font_size=20, showarrow=False, font_weight="bold")],
        height=150, width=150, showlegend=False, margin=dict(t=0, b=0, l=0, r=0),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
    )
    return fig


@st.dialog("Ghid de Utilizare")
def show_ghid_dialog():
    st.write("1. Încărcare Date: Selectați un fișier CSV.")
    st.write("2. Configurare: Alege tipul problemei și coloana țintă.")
    st.write("3. Optimizare: Setați bugetul și apăsați START.")
    st.write("4. Rezultate: Sistemul va afișa cel mai potrivit algoritm împreună cu configurațiile acestuia.")


@st.dialog("Informații")
def show_info_dialog():
    st.write("Distribuția modelelor în spațiul de căutare:")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(create_donut_chart(11, "Clasificare", "#007BFF"), width='stretch')
        st.html("""
                            <div style="text-align: left; margin-left: 20px;">
                                <b style="display: block; text-align: center; margin-bottom: 10px;">Clasificare</b>
                                <ul style="font-size: 0.85rem; color: #444; line-height: 1.4;">
                                    <li>Logistic Regression</li><li>Random Forest</li><li>Extra Trees</li><li>Gradient Boosting</li>
                                    <li>AdaBoost</li><li>Hist Gradient Boosting</li><li>SVC (SVM)</li><li>K-Neighbors</li>
                                    <li>Gaussian Naive Bayes</li><li>Decision Tree</li><li>MLP Classifier</li>
                                </ul>
                            </div>
                        """)
    with c2:
        st.plotly_chart(create_donut_chart(16, "Regresie", "#2ecc71"), width='stretch')
        st.html("""
                            <div style="text-align: left; margin-left: 20px;">
                                <b style="display: block; text-align: center; margin-bottom: 10px;">Regresie</b>
                                <ul style="font-size: 0.85rem; color: #444; line-height: 1.4;">
                                    <li>Linear Regressor</li><li>Ridge</li><li>Lasso</li><li>ElasticNet / SGD</li>
                                    <li>Bayesian Ridge</li><li>Huber Regressor</li><li>Random Forest</li><li>Extra Trees</li>
                                    <li>Gradient Boosting</li><li>AdaBoost</li><li>Hist Gradient Boosting</li><li>SVR (SVM)</li>
                                    <li>K-Neighbors</li><li>Decision Tree</li><li>MLP Regressor</li>
                                </ul>
                            </div>
                        """)


def get_cached_history_df(user_dir, _shade_results, task_type, iterations):
    """
    Reads and processes the optimization history from Parquet format
    """
    log_path = os.path.join(user_dir, "history.parquet.gzip")
    if not os.path.exists(log_path):
        return None

    history_df = pd.read_parquet(log_path)
    translated_rows = []

    for _, row in history_df.iterrows():
        try:
            config_vector = np.array(row['config'], dtype=float)
            config_obj = _shade_results.vector_to_configspace(config_vector)
            c_dict = dict(config_obj)
            current_model_prefix = c_dict.get('estimator', '').lower()
            active_params = {k: v for k, v in c_dict.items() if k != 'estimator' and current_model_prefix in k}

            translated_rows.append({
                'Model': current_model_prefix.upper(),
                'Fitness': float(row['fitness']),
                'Fidelitate': int(row['fidelity']),
                'Cost': float(row['cost']),
                'Configurație': str(active_params),
            })
        except:
            continue

    return pd.DataFrame(translated_rows) if translated_rows else None


def generate_cached_plots(df_plot):
    """
    Generates Plotly chart assets once and caches them to completely block visual reloading
    """
    df_plot['Best_Fitness'] = df_plot['Fitness'].cummin()

    fig1 = px.line(
        df_plot, x='index', y='Best_Fitness',
        title='Evoluția Celei Mai Bune Performanțe',
        labels={'index': 'Nr. Evaluare', 'Best_Fitness': 'Eroare Minimă'},
        markers=True, template="plotly_white"
    )

    fig2 = px.scatter(
        df_plot, x='index', y='Fitness', color='Model', size='Fidelitate',
        hover_data=['Configurație'], title='Distribuția Configurațiilor Explorate',
        labels={'index': 'Nr. Evaluare'}, template="plotly_white"
    )

    return fig1, fig2


def run_optimization(df, target, task, budget, user_dir, seed=42):
    """
    Core interface executing the backend SHADE-DEHB-ILS system.
    Strictly validates input data types and sanitizes target to a safe 1D layout.
    """
    # 1. Isolate features and identify columns that are strictly numeric
    features_df = df.drop(columns=[target])
    numeric_features_df = features_df.select_dtypes(include=[np.number])

    # Validation: If text columns exist, stop execution gracefully
    if len(numeric_features_df.columns) < len(features_df.columns):
        raise ValueError(
            "Setul de date conține coloane de tip Text/Categoric în atribute. "
            "Vă rugăm să aplicați One-Hot Encoding sau Label Encoding înainte de încărcare."
        )

    # 2. Extract targets as a raw object array to strip Pandas specialized StringDtype
    y_raw_array = np.array(df[target].tolist(), dtype=object)

    if task == "Clasificare":
        # pd.factorize accepts np.ndarray perfectly now
        y_encoded, _ = pd.factorize(y_raw_array)
        y = np.asarray(y_encoded, dtype=np.int64).ravel()
    else:
        # For regression, safely coerce to float numbers
        y = pd.to_numeric(y_raw_array, errors='coerce').fillna(0).astype(np.float64).ravel()

    # 3. Extract features matrix safely using raw float matrix allocation
    X = numeric_features_df.to_numpy(dtype=np.float64)

    # 4. Initialize and trigger the evolutionary backend
    worker = DEHB_Worker(X, y, task)
    cs = worker.get_space()

    shade_dehb = SHADE_DEHB_ILS(
        f=worker.compute, cs=cs, dimensions=len(cs.get_hyperparameters()),
        min_fidelity=10, max_fidelity=budget, n_workers=1,
        output_path=user_dir, seed=seed, memory_size=30, p_best_rate=0.1
    )
    shade_dehb.run(fevals=budget + 50)
    return shade_dehb


def run_optimization_wrapper(df, target, task, budget, user_dir, state_reference):
    """
    Thread wrapper managing file workspace lifecycle, final model training,
    meta-learning registry outputs, and asynchronous state notifications
    """
    try:
        if not os.path.exists(user_dir):
            os.makedirs(user_dir)

        results = run_optimization(df, target, task, budget, user_dir)

        if results and results.inc_config is not None:
            best_config = results.vector_to_configspace(results.inc_config)

            # Re-run clean and safe numeric isolation inside the thread setup
            features_df_final = df.drop(columns=[target])
            numeric_features_final = features_df_final.select_dtypes(include=[np.number])

            X_final = numeric_features_final.to_numpy(dtype=np.float64)

            # Re-apply the raw object array sanitizer to protect the final training pipeline
            y_final_raw_array = np.array(df[target].tolist(), dtype=object)

            if task == "Clasificare":
                y_final_encoded, _ = pd.factorize(y_final_raw_array)
                y_final = np.asarray(y_final_encoded, dtype=np.int64).ravel()
            else:
                y_final = pd.to_numeric(y_final_raw_array, errors='coerce').fillna(0).astype(np.float64).ravel()

            final_worker = DEHB_Worker(X_final, y_final, task)
            state_reference.final_trained_model = final_worker.train_final_model(best_config)
            # Register run details to the global Meta-Knowledge base
            best_config_dict = dict(best_config)
            display_str = f"{1.0 - results.inc_score:.2%}" if task == "Clasificare" else f"{results.inc_score:.4f}"

            new_data = pd.DataFrame([{
                "Data_Rularii": time.strftime("%Y-%m-%d %H:%M:%S"),
                "Set_Date": "date.csv",
                "Tip_Task": task,
                "Cel_Mai_Bun_Model": best_config_dict['estimator'].upper(),
                "Scor": display_str,
                "Iteratii": budget
            }])
            new_data.to_csv(meta_file, mode='a', header=not os.path.exists(meta_file), index=False)

        state_reference.results = results
        state_reference.optimized = True
        state_reference.running = False

    except Exception as e:
        state_reference.running = False
        state_reference.error_msg = str(e)


def render_multi_tab_application(df, task_type, iterations, user_dir):
    """
    Main rendering layout engine managing information distribution tabs
    """
    tab_prog, tab_res, tab_ana = st.tabs(["Monitorizare", "Rezultate", "Analiză Statistică"])

    with tab_prog:
        # Main tab
        col_st, col_dr = st.columns([6, 4])
        with col_st:
            st.markdown("#### Vizualizare Date")
            if df is not None:
                st.dataframe(df, width='stretch', height=400)
            else:
                st.info("Încarcă un fișier în stânga pentru a putea vizualiza setul de date.")
        with col_dr:
            st.markdown("#### Status Progres")
            if st.session_state.optimized:
                st.success("Optimizare finalizată! Datele sunt disponibile în secțiunile 'Rezultate' și 'Analiza Statistică'.")
            elif st.session_state.running:
                st.info(
                    "Optimizarea rulează... Rezultatele se vor încărca imediat ce procesul se încheie.")
            else:
                st.warning("Sistemul este inactiv. Configurați parametrii din bară și apăsați butonul START.")

    if st.session_state.optimized and st.session_state.results is not None:
        shade_results = st.session_state.results

        with tab_res:
            # Rezults tab
            st.header("Rezultate")
            if shade_results.inc_config is None:
                st.error("Sistemul nu a găsit nicio configurație validă.")
            else:
                best_config = shade_results.vector_to_configspace(shade_results.inc_config)
                best_config_dict = dict(best_config)
                best_loss = shade_results.inc_score

                try:
                    h_df = pd.read_parquet(os.path.join(user_dir, "history.parquet.gzip"))
                    best_cost = h_df[h_df['fitness'] == best_loss]['cost'].iloc[0]
                except:
                    best_cost = 0.1

                metric_name = "Acuratețe" if task_type == "Clasificare" else "MSE"
                display_str = f"{1.0 - best_loss:.2%}" if task_type == "Clasificare" else f"{best_loss:.4f}"
                current_estimator = best_config_dict['estimator']

                clean_params = {k.split(':')[-1].split('_')[-1]: v
                                for k, v in best_config_dict.items()
                                if k != 'estimator' and (current_estimator in k)}

                c1, c2, c3 = st.columns([1, 1, 2])
                with c1:
                    st.metric("Model Optim", current_estimator.upper())
                with c2:
                    st.metric(metric_name, display_str)
                    st.metric("Cost Antrenare (Incumbent)", f"{best_cost:.2f}s")
                with c3:
                    with st.expander("Detalii Hiperparametri"): st.json(clean_params)

                # Alternative Configurations
                try:
                    log_path = os.path.join(user_log_dir, "history.parquet.gzip")
                    if os.path.exists(log_path):
                        history_df = pd.read_parquet(log_path)
                        similar_perf_df = history_df[(history_df['fitness'] == best_loss)].copy()

                        if not similar_perf_df.empty:
                            st.write("Configurații alternative cu performanță similară:")

                            is_regression = task_type in ["Regresie", "Regression"]
                            nume_metrica = "Scor R²" if is_regression else "Acuratețe"

                            try:
                                best_loss_numeric = float(best_loss)
                                valoare_procentuala = (1.0 - best_loss_numeric) * 100
                                display_performance = f"{valoare_procentuala:.2f}%"
                            except:
                                display_performance = "0.00%"
                            # -------------------------------------------------------------

                            parsed_similars = []
                            for _, r in similar_perf_df.iterrows():
                                try:
                                    if np.array_equal(r['config'], shade_results.inc_config):
                                        continue
                                    c_obj = dict(shade_results.vector_to_configspace(r['config']))
                                    hyper_params = {k.split(':')[-1].split('_')[-1]: v for k, v in c_obj.items() if
                                                    k != 'estimator'}

                                    parsed_similars.append({
                                        'Algoritm': str(c_obj.get('estimator', 'UNK')).upper(),
                                        nume_metrica: display_performance,
                                        'Cost (Timp)': f"{r['cost']:.2f} sec",
                                        'Hiperparametrii': json.dumps(hyper_params)
                                    })
                                except:
                                    continue

                            if parsed_similars:
                                st.dataframe(pd.DataFrame(parsed_similars), width='stretch')

                            st.info("""
                                💡 **Notă privind selecția și costul configurațiilor:**
                                Algoritmul **SHADE-DEHB-ILS** folosește o strategie de 
                                optimizare de tip **Multi-Fidelitate**. 
                                Unele configurații din tabelul de mai sus pot prezenta un **Cost (Timp) mai mic** 
                                decât modelul ales drept optim, deși au performanțe identice. 
                                Acest lucru se datorează faptului că acele instanțe au fost evaluate în fazele incipiente 
                                ale optimizării pe fracțiuni reduse din setul de date sau cu un număr mai mic 
                                de iterații interne. 
                                Conform specificațiilor matematice ale algoritmului, sistemul declară drept **Model Optim** 
                                exclusiv configurația care a obținut cea mai bună performanță fiind validată la 
                                **Buget maxim**.
                                """)
                        else:
                            st.info(
                            "Modelul ales este cel mai eficient din punct de vedere al costului pentru configurările efectuate.")

                except:
                    pass

                # Meta-Knowledge evaluation
                if os.path.exists(meta_file):
                    try:
                        st.divider()
                        st.subheader("Analiză Istorică (Meta-Knowledge)")
                        meta_df = pd.read_csv(meta_file, names=[
                            "Data_Rularii", "Set_Date", "Task", "Model_Optim", "Scor", "Iteratii"
                        ])
                        filtrare_task = meta_df[meta_df['Task'] == task_type]
                        if not filtrare_task.empty:
                            model_frecvent = filtrare_task['Model_Optim'].mode()[0]
                            st.success(f"**Analiză istorică:** Pentru probleme de tip **{task_type}**, "
                                       f"modelul cel mai de succes detectat în rulările anterioare este **{model_frecvent}**.")
                    except:
                        pass

                # Final trained model export manager
                st.divider()
                st.subheader("Model Antrenat")
                if st.session_state.final_trained_model is not None:
                    try:
                        col_dl, _ = st.columns([2, 2])
                        with col_dl:
                            model_pickle = pickle.dumps(st.session_state.final_trained_model)
                            st.download_button(
                                label="Descarcă Modelul Antrenat (.pkl)", data=model_pickle,
                                file_name=f"model_{current_estimator}_{task_type}.pkl",
                                mime="application/octet-stream", width='stretch'
                            )
                        st.success("Modelul este gata de descărcare!")
                    except Exception as e:
                        st.error(f"Eroare la procesarea modelului final: {e}")

        with tab_ana:
            # Statistics tab
            try:
                full_history = get_cached_history_df(user_dir, shade_results, task_type, iterations)

                if full_history is not None and not full_history.empty:
                    st.write(f"S-au explorat în total {len(full_history)} configurații.")

                    is_regression = task_type in ["Regresie", "Regression"]
                    nume_metrica = "Scor R²" if is_regression else "Acuratețe"

                    df_display = full_history.copy()

                    df_display['Fitness_Numeric'] = pd.to_numeric(df_display['Fitness'], errors='coerce')

                    df_display['Fitness_Numeric'] = df_display['Fitness_Numeric'].fillna(1.0)

                    df_display[nume_metrica] = (1.0 - df_display['Fitness_Numeric']) * 100

                    df_display[nume_metrica] = df_display[nume_metrica].apply(lambda x: f"{x:.2f}%")

                    st.dataframe(df_display[['Model', nume_metrica, 'Fidelitate', 'Cost', 'Configurație']],
                                 width='stretch', height=300)

                    df_plot = full_history.copy().reset_index()
                    df_plot['Fitness'] = pd.to_numeric(df_plot['Fitness'], errors='coerce').fillna(1.0)
                    df_plot = df_plot[df_plot['Fitness'] < 1e9]

                    if not df_plot.empty:
                        fig_line, fig_scatter = generate_cached_plots(df_plot)
                        tab_c1, tab_c2 = st.columns([1, 1])

                        with tab_c1:
                            st.plotly_chart(fig_line, width='stretch')
                        with tab_c2:
                            st.plotly_chart(fig_scatter, width='stretch')
                    else:
                        st.warning("Nu există date valide pentru a genera graficele.")
                else:
                    st.info("Analiza statistică va fi disponibilă după finalizarea procesului de optimizare.")
            except Exception as e:
                st.error(f"Eroare la procesarea istoricului: {e}")


def main():
    st.set_page_config(page_title="AutoML", layout="wide")
    local_css()

    global user_log_dir
    user_log_dir = get_user_log_dir()

    # Session State dictionary initialization keys
    if 'optimized' not in st.session_state: st.session_state.optimized = False
    if 'running' not in st.session_state: st.session_state.running = False
    if 'results' not in st.session_state: st.session_state.results = None
    if 'error_msg' not in st.session_state: st.session_state.error_msg = None
    if 'final_trained_model' not in st.session_state: st.session_state.final_trained_model = None

    iterations = 20
    if st.session_state.running:
        # Automated tick-refresh loop strictly during thread lifetime
        st_autorefresh(interval=2000, key="global_data_refresh")
    h_col1, h_col2, h_col3 = st.columns([10, 2, 2])
    with h_col1:
        st.subheader("Sistem AutoML bazat pe SHADE-DEHB-ILS")
    with h_col2:
        if st.button("Ghid Utilizare", width='stretch'): show_ghid_dialog()
    with h_col3:
        if st.button("Informații", width='stretch'): show_info_dialog()

    with st.sidebar:
        # Sidebar
        st.header("Configurare")
        uploaded_file = st.file_uploader("1. Încarcă Date (CSV)", type=["csv"])
        task_type = st.selectbox("2. Tipul Problemei", ["Clasificare", "Regresie"])
        df = None

        # Force immediate reset if user removes or drops the file uploader asset
        if uploaded_file is None:
            st.session_state.running = False
            st.session_state.optimized = False
            st.session_state.results = None
            st.session_state.final_trained_model = None

        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            target_col = st.selectbox("Selectează Coloana Țintă", df.columns)
            iterations = st.slider("Număr iterații", 10, 200, 20)
            st.sidebar.info("""
                    💡 **De ce contează iterațiile?**
                    * **Explorare:** Mai multe iterații permit algoritmului să testeze o varietate mai mare de modele
                    * **Rafinare:**  Cu cât DEHB are mai multe iterații, cu atât poate "antrena" mai mult configurațiile 
                                    promițătoare la fidelitate maximă.
                    * **Compromis:** 
                        - **Puține (10-30):** Rapid, dar poate rata configurația optimă.
                        - **Multe (100+):** Șanse mari de succes, dar crește timpul de așteptare.
                    """)

            # Button remains disabled only while running is active
            if st.button("START", type="primary", width='stretch',
                         disabled=st.session_state.running):
                st.session_state.running = True
                st.session_state.optimized = False
                st.session_state.results = None
                st.session_state.error_msg = None
                st.session_state.final_trained_model = None

                from streamlit.runtime.scriptrunner import get_script_run_ctx, add_script_run_ctx
                ctx = get_script_run_ctx()

                # Dispatching asynchronous search thread worker
                thread = threading.Thread(
                    target=run_optimization_wrapper,
                    args=(df, target_col, task_type, iterations, user_log_dir, st.session_state),
                    daemon=True
                )
                if ctx is not None:
                    add_script_run_ctx(thread, ctx)
                thread.start()
                st.rerun()

    if st.session_state.error_msg:
        st.error(f"Eroare în execuție: {st.session_state.error_msg}")
    render_multi_tab_application(
        df=df,
        task_type=task_type,
        iterations=iterations,
        user_dir=user_log_dir
    )


if __name__ == "__main__":
    main()