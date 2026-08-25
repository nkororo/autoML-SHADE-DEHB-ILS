import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import friedmanchisquare, wilcoxon
import os

CSV_FILE = "rulari_dehb_shade.csv"
pd.set_option('display.max_columns', None)
pd.set_option('display.expand_frame_repr', False)
pd.set_option('display.precision', 6)

if not os.path.exists(CSV_FILE):
    print(f"Eroare: Nu gasesc fisierul {CSV_FILE}")
    exit()
df = pd.read_csv(CSV_FILE)

algoritmi = ['DEHB', 'SHADE-ILS-DEHB', 'BO-SMAC']

classification_ds = [
    'Auction Verification',
    'Breast Cancer',
    'Diabetes 130-US',
    'TalkingData Fraud',
    'Water Quality'
]

regression_ds = [
    'Ames Housing',
    'BMW Sales',
    'California Housing',
    'Medical Cost'
]
datasets = df['Dataset'].unique()

mediane = {alg: [] for alg in algoritmi}
datasets_valide = []
for ds in datasets:
    temp_df = df[df['Dataset'] == ds]

    if all(alg in temp_df['Algoritm'].values for alg in algoritmi):
        datasets_valide.append(ds)

        for alg in algoritmi:
            valori_fitness = temp_df[temp_df['Algoritm'] == alg]['Fitness'].values
            valori_transformate = 1.0 - valori_fitness
            mediane[alg].append(np.mean(valori_transformate))


pivot_table = pd.DataFrame(mediane, index=datasets_valide)
pivot_table.index.name = 'Dataset'

def find_winner(row):
    valori = row[algoritmi]
    val_optima = valori.max()

    castigatori = valori[valori == val_optima].index.tolist()
    return " + ".join(castigatori)


pivot_table['Winner'] = pivot_table.apply(find_winner, axis=1)

print(f"Dataset-uri incluse in test ({len(datasets_valide)}): {','.join(datasets_valide)}")

print(f"{'='*60}")
print("TESTUL FRIEDMAN")    
print(f"{'='*60}")

pivot_table['Winner'] = pivot_table.apply(find_winner, axis=1)
if len(datasets_valide) > 0:
    stat_f, p_value_f = friedmanchisquare(mediane['DEHB'],
                                          mediane['SHADE-ILS-DEHB'],
                                          mediane['BO-SMAC'])
    semnificativ_f = "DA" if p_value_f < 0.05 else "NU"

    print(f"Dataset-uri incluse in test ({len(datasets_valide)}): {','.join(datasets_valide)}")
    print(f"Statistica testului:{stat_f:.4f}")
    print(f"P-value global: {p_value_f:5f}")
    print(f"Ipoteza: Exista o diferenta globala semnificatica intre peformanta DEHB si SHADE\n Rezultat: {semnificativ_f}")


def plot_all_datasets_grid(df_plot):
    sns.set_theme(style="whitegrid")

    # Creăm grila 2x5
    fig, axes = plt.subplots(nrows=2, ncols=5, figsize=(24, 11), dpi=300)
    axes = axes.flatten()

    algoritmi = ['DEHB', 'SHADE-ILS-DEHB', 'BO-SMAC']
    custom_palette = {"DEHB": "#2ca02c", "SHADE-ILS-DEHB": "#ff7f0e", "BO-SMAC": "#1f77b4"}

    lista_datasets = [
        'Breast Cancer', 'Auction Verification', 'TalkingData Fraud', 'Water Quality', 'Diabetes 130-US',
        'Medical Cost', 'Ames Housing', 'BMW Sales', 'California Housing', 'Diamonds'
    ]

    for i, dataset_name in enumerate(lista_datasets):
        ax = axes[i]

        df_ds = df_plot[(df_plot['Dataset'] == dataset_name) & (df_plot['Algoritm'].isin(algoritmi))].copy()

        if df_ds.empty:
            ax.text(0.5, 0.5, 'Lipsă date', ha='center', va='center', fontsize=12, color='gray')
            ax.set_title(dataset_name, fontsize=12, fontweight='bold', pad=10)
            continue

        df_ds = df_ds[df_ds['Fitness'] < 1e10]

        df_ds['Fitness'] = 1.0 - df_ds['Fitness']

        sns.boxplot(
            x='Algoritm', y='Fitness', data=df_ds, order=algoritmi,
            palette=custom_palette, hue='Algoritm', legend=False, showfliers=False,
            width=0.4, boxprops=dict(alpha=0.65), ax=ax
        )

        sns.stripplot(
            x='Algoritm', y='Fitness', data=df_ds, order=algoritmi,
            color="#222222", alpha=0.5, jitter=0.15, size=4, ax=ax
        )

        ax.set_title(dataset_name, fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel('')

        if i % 5 == 0:
            ax.set_ylabel('Performanță (Acuratețe / R²)', fontsize=10, fontweight='bold')
        else:
            ax.set_ylabel('')

        ax.tick_params(axis='x', rotation=25, labelsize=9)
        ax.ticklabel_format(style='plain', axis='y')
        ax.grid(axis='y', linestyle='--', alpha=0.5)

    fig.suptitle('Distribuția Performanței Algoritmilor (Acuratețe / R²) - 20 Rulări Independente',
                 fontsize=18, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig('rezultate_totale_benchmark.png', format='png', bbox_inches='tight', dpi=300)
    plt.show()


plot_all_datasets_grid(df)

print(f"{'='*60}")

print("TESTUL WILCOXON SIGNED-RANK")
print(f"{'='*60}")

perechi = [('DEHB', 'SHADE-ILS-DEHB'), ('SHADE-ILS-DEHB', 'BO-SMAC'), ('DEHB', 'BO-SMAC')]

for alg1, alg2 in perechi:
    stat_w, p_w = wilcoxon(mediane[alg1], mediane[alg2])
    print(f"{alg1} vs {alg2} | P-value: {p_w:.6f} | {'Semnificativ' if p_w < 0.05 else 'Insemnificativ'}")

print("\n" + "="*80)
print(f"{'REZULTATE COMPARATIVE PER DATASET (MEDIANA FITNESS)':^80}")
print("="*80)
print(pivot_table)
print("="*80)

# Centralizare număr de victorii
victorii = pivot_table['Winner'].value_counts()
print("\nSCOR FINAL (Număr de victorii):")
for alg, count in victorii.items():
    print(f" - {alg}: {count} dataset-uri câștigate")

