# -*- coding: utf-8 -*-
"""Dashboard do perfil meteorológico do Aeroporto de Navegantes (SBNF) em 2026.

Lê data/processed/tabela_limpa.csv (gerada por src/limpeza.py) e reproduz a
consolidação diária, o escore de risco de nevoeiro, o KMeans/PCA e o
Isolation Forest de src/analise.py.

Execução, na raiz do projeto:
    streamlit run dashboard/app.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
ARQUIVO_LIMPO = RAIZ_PROJETO / "data" / "processed" / "tabela_limpa.csv"

COR_NORMAL = '#4A90D9'
COR_FECHADO = '#E84040'
COR_LIMIAR = 'orange'
COR_CLUSTER = ['#2ECC71', '#E67E22', '#9B59B6', '#1ABC9C', '#F1C40F', '#34495E']

FECHAMENTOS = {
    '2026-05-06': {
        'periodo': 'início da manhã',
        'descricao': 'Restrições nos primeiros pousos e decolagens; normalização por volta das 09h00–09h30.',
    },
    '2026-07-17': {
        'periodo': 'fim da manhã/início da tarde',
        'descricao': 'Nevoeiro marítimo denso, com fechamento paralelo do canal da barra de Itajaí e reflexos na malha aérea.',
    },
    '2026-07-27': {
        'periodo': 'noite/madrugada',
        'descricao': 'Fechamento mais severo; houve tentativa de pouso e arremetida, com pouso seguro por volta das 23h30.',
    },
}
DATAS_FECHAMENTO = pd.to_datetime(list(FECHAMENTOS.keys()))

PESOS_PADRAO = {'umidade': 0.40, 'calmaria': 0.30, 'nebulosidade': 0.20, 'pressao': 0.10}

FEATURES_CLUSTER = ['umidade_max', 'vento_medio', 'nebulo_media',
                    'pressao_media', 'chuva_diaria', 'temp_media']

VARIAVEIS = {
    'temp_media': 'Temperatura média (°C)',
    'temp_max': 'Temperatura máxima (°C)',
    'temp_min': 'Temperatura mínima (°C)',
    'amplitude_termica': 'Amplitude térmica (°C)',
    'umidade_media': 'Umidade média (%)',
    'umidade_max': 'Umidade máxima (%)',
    'pressao_media': 'Pressão média (hPa)',
    'vento_medio': 'Vento médio (m/s)',
    'vento_max': 'Vento máximo (m/s)',
    'nebulo_media': 'Nebulosidade média (décimos)',
    'chuva_diaria': 'Chuva diária (mm)',
    'fog_risk_score': 'Escore de risco de nevoeiro (0–10)',
}

COLUNAS_HORARIAS = ['Temp. [Hora] (C)', 'Umi. (%)', 'Pressao (hPa)',
                    'Vel. Vento (m/s)', 'Dir. Vento (m/s)', 'Nebulosidade (Decimos)']

MESES = {1: 'jan', 2: 'fev', 3: 'mar', 4: 'abr', 5: 'mai', 6: 'jun',
         7: 'jul', 8: 'ago', 9: 'set', 10: 'out', 11: 'nov', 12: 'dez'}

st.set_page_config(page_title="Perfil Meteorológico SBNF 2026", page_icon="🌫️", layout="wide")
plt.rcParams['figure.facecolor'] = 'white'
sns.set_palette('Set2')


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------

@st.cache_data
def carrega_tabela(origem) -> pd.DataFrame:
    df = pd.read_csv(origem, delimiter=";", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df['Data'] = pd.to_datetime(df['Data'])
    return df


def normaliza_0_10(series):
    return 10 * (series - series.min()) / (series.max() - series.min() + 1e-9)


@st.cache_data
def consolida_diario(df: pd.DataFrame) -> pd.DataFrame:
    """Mesma agregação diária de src/analise.py."""
    diario = df.groupby('Data').agg(
        temp_media=('Temp. [Hora] (C)', 'mean'),
        temp_max=('Temp_Max', 'max'),
        temp_min=('Temp_Min', 'min'),
        umidade_media=('Umi. (%)', 'mean'),
        umidade_max=('Umi. (%)', 'max'),
        pressao_media=('Pressao (hPa)', 'mean'),
        pressao_min=('Pressao (hPa)', 'min'),
        vento_max=('Vel. Vento (m/s)', 'max'),
        vento_medio=('Vel. Vento (m/s)', 'mean'),
        nebulo_media=('Nebulosidade (Decimos)', 'mean'),
        nebulo_max=('Nebulosidade (Decimos)', 'max'),
        chuva_diaria=('Chuva_Diaria', 'max'),
    ).reset_index()

    diario['amplitude_termica'] = diario['temp_max'] - diario['temp_min']
    diario['queda_pressao'] = diario['pressao_media'].diff().fillna(0)
    diario['mes'] = diario['Data'].dt.month
    diario['fechado'] = diario['Data'].isin(DATAS_FECHAMENTO).astype(int)

    diario['score_umidade'] = normaliza_0_10(diario['umidade_max'])
    diario['score_calmaria'] = normaliza_0_10(10 - diario['vento_medio'])
    diario['score_nebulo'] = normaliza_0_10(diario['nebulo_media'])
    diario['score_pressao'] = normaliza_0_10(diario['pressao_media'])
    return diario


def aplica_escore(diario: pd.DataFrame, pesos: dict) -> pd.DataFrame:
    total = sum(pesos.values()) or 1
    diario = diario.copy()
    diario['fog_risk_score'] = (
        diario['score_umidade'] * pesos['umidade']
        + diario['score_calmaria'] * pesos['calmaria']
        + diario['score_nebulo'] * pesos['nebulosidade']
        + diario['score_pressao'] * pesos['pressao']
    ) / total
    return diario


@st.cache_data
def agrupa_e_detecta(diario: pd.DataFrame, k: int, contaminacao: float):
    """KMeans + PCA + Isolation Forest, como em src/analise.py."""
    base = diario[FEATURES_CLUSTER + ['Data', 'fechado']].dropna().copy()
    X = StandardScaler().fit_transform(base[FEATURES_CLUSTER])

    inercias = {n: KMeans(n_clusters=n, random_state=42, n_init=10).fit(X).inertia_
                for n in range(2, 8)}
    base['cluster'] = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)

    pca = PCA(n_components=2)
    coords = pca.fit_transform(X)
    base['pca1'], base['pca2'] = coords[:, 0], coords[:, 1]

    iso = IsolationForest(contamination=contaminacao, random_state=42)
    base['anomalia_flag'] = (iso.fit_predict(X) == -1).astype(int)
    return base, inercias, pca.explained_variance_ratio_


def marca_fechamentos(ax, diario, coluna=None):
    """Linhas verticais nas datas de fechamento que existem no recorte."""
    for data in DATAS_FECHAMENTO:
        if data in diario['Data'].values:
            ax.axvline(data, color=COR_FECHADO, linestyle=':', linewidth=1.3, alpha=0.9)


def formata_eixo_datas(ax):
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%d/%m'))
    ax.grid(alpha=0.3)


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------

st.sidebar.title("SBNF 2026")

arquivo_enviado = None
if ARQUIVO_LIMPO.exists():
    origem = ARQUIVO_LIMPO
    st.sidebar.caption(f"Dados: `data/processed/{ARQUIVO_LIMPO.name}`")
else:
    st.sidebar.warning("`data/processed/tabela_limpa.csv` não encontrado. Rode `python src/limpeza.py` ou envie o arquivo.")
    arquivo_enviado = st.sidebar.file_uploader("tabela_limpa.csv", type="csv")
    origem = arquivo_enviado

if origem is None:
    st.title("Perfil Meteorológico do Aeroporto de Navegantes")
    st.info("Envie a tabela limpa na barra lateral para começar.")
    st.stop()

df = carrega_tabela(origem)
diario_completo = consolida_diario(df)

data_min, data_max = diario_completo['Data'].min().date(), diario_completo['Data'].max().date()
periodo = st.sidebar.date_input("Período", value=(data_min, data_max),
                                min_value=data_min, max_value=data_max, format="DD/MM/YYYY")
if isinstance(periodo, tuple) and len(periodo) == 2:
    inicio, fim = pd.Timestamp(periodo[0]), pd.Timestamp(periodo[1])
else:
    inicio, fim = pd.Timestamp(data_min), pd.Timestamp(data_max)

with st.sidebar.expander("Pesos do escore de nevoeiro"):
    st.caption("Pesos exploratórios. Padrão igual ao de src/analise.py.")
    pesos = {
        'umidade': st.slider("Umidade máxima", 0.0, 1.0, PESOS_PADRAO['umidade'], 0.05),
        'calmaria': st.slider("Calmaria (vento baixo)", 0.0, 1.0, PESOS_PADRAO['calmaria'], 0.05),
        'nebulosidade': st.slider("Nebulosidade", 0.0, 1.0, PESOS_PADRAO['nebulosidade'], 0.05),
        'pressao': st.slider("Pressão", 0.0, 1.0, PESOS_PADRAO['pressao'], 0.05),
    }
    percentil = st.slider("Percentil do limiar de alerta", 50, 99, 90)

# O escore é normalizado sobre o ano todo; o filtro de período só recorta a exibição.
diario_completo = aplica_escore(diario_completo, pesos)
limiar = diario_completo['fog_risk_score'].quantile(percentil / 100)

filtro = diario_completo['Data'].between(inicio, fim)
diario = diario_completo[filtro].copy()
horario = df[df['Data'].between(inicio, fim)].copy()

# ---------------------------------------------------------------------------
# Cabeçalho
# ---------------------------------------------------------------------------

st.title("Perfil Meteorológico do Aeroporto de Navegantes (SBNF)")
st.caption(f"Observações de {inicio:%d/%m/%Y} a {fim:%d/%m/%Y}. Análise exploratória: "
           "o escore de risco não é um modelo preditivo validado.")

dias_calendario = (fim - inicio).days + 1
dias_com_obs = diario['temp_media'].notna().sum()
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Dias com observação", f"{dias_com_obs} de {dias_calendario}")
c2.metric("Temp. média", f"{diario['temp_media'].mean():.1f} °C")
c3.metric("Umidade média", f"{diario['umidade_media'].mean():.0f} %")
c4.metric("Chuva acumulada", f"{diario['chuva_diaria'].sum():.0f} mm")
c5.metric(f"Dias acima do P{percentil}", f"{(diario['fog_risk_score'] >= limiar).sum()}")
c6.metric("Fechamentos no recorte", f"{diario['fechado'].sum()} de {len(FECHAMENTOS)}")

abas = st.tabs(["Visão geral", "Variáveis", "Vento", "Nevoeiro e fechamentos",
                "Padrões e anomalias", "Qualidade dos dados"])

# ---------------------------------------------------------------------------
# Visão geral
# ---------------------------------------------------------------------------

with abas[0]:
    col_a, col_b = st.columns([3, 2])

    with col_a:
        st.subheader("Temperatura diária")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.fill_between(diario['Data'], diario['temp_min'], diario['temp_max'],
                        color=COR_NORMAL, alpha=0.15, label='Mín–Máx')
        ax.plot(diario['Data'], diario['temp_max'], color='crimson', linewidth=1, label='Máxima')
        ax.plot(diario['Data'], diario['temp_media'], color='#333333', linewidth=1.3, label='Média das leituras')
        ax.plot(diario['Data'], diario['temp_min'], color='navy', linewidth=1, label='Mínima')
        marca_fechamentos(ax, diario)
        ax.set_ylabel('°C')
        formata_eixo_datas(ax)
        ax.legend(fontsize=8, ncol=4, loc='lower center')
        st.pyplot(fig)

    with col_b:
        st.subheader("Chuva acumulada por mês")
        mensal = diario.groupby('mes')['chuva_diaria'].sum().reset_index()
        mensal['Mês'] = mensal['mes'].map(MESES)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(mensal['Mês'], mensal['chuva_diaria'], color='steelblue')
        for x, y in zip(mensal['Mês'], mensal['chuva_diaria']):
            ax.text(x, y, f"{y:.0f}", ha='center', va='bottom', fontsize=8)
        ax.set_ylabel('mm')
        ax.grid(axis='y', alpha=0.3)
        st.pyplot(fig)

    st.subheader("Resumo mensal")
    resumo = diario.groupby('mes').agg(
        dias=('Data', 'count'),
        temp_media=('temp_media', 'mean'),
        temp_max=('temp_max', 'max'),
        temp_min=('temp_min', 'min'),
        umidade_media=('umidade_media', 'mean'),
        vento_medio=('vento_medio', 'mean'),
        chuva_total=('chuva_diaria', 'sum'),
        dias_com_chuva=('chuva_diaria', lambda s: (s > 0).sum()),
        escore_medio=('fog_risk_score', 'mean'),
    ).round(1)
    resumo.index = resumo.index.map(MESES)
    resumo.index.name = 'Mês'
    resumo.columns = ['Dias', 'Temp. média (°C)', 'Temp. máx. (°C)', 'Temp. mín. (°C)', 'Umidade média (%)',
                      'Vento médio (m/s)', 'Chuva (mm)', 'Dias com chuva', 'Escore médio']
    st.dataframe(resumo, width='stretch')
    st.caption("Linhas pontilhadas vermelhas nos gráficos marcam as datas de fechamento.")

# ---------------------------------------------------------------------------
# Variáveis
# ---------------------------------------------------------------------------

with abas[1]:
    escolha = st.selectbox("Variável", list(VARIAVEIS), format_func=VARIAVEIS.get, index=5)
    rotulo = VARIAVEIS[escolha]

    st.subheader(f"{rotulo} ao longo do tempo")
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(diario['Data'], diario[escolha], color=COR_NORMAL, linewidth=1, alpha=0.6)
    ax.plot(diario['Data'], diario[escolha].rolling(7, min_periods=3).mean(),
            color='#333333', linewidth=1.8, label='Média móvel de 7 dias')
    fech = diario[diario['fechado'] == 1]
    ax.scatter(fech['Data'], fech[escolha], color=COR_FECHADO, s=70, marker='*', zorder=5, label='Fechamento')
    ax.set_ylabel(rotulo)
    formata_eixo_datas(ax)
    ax.legend(fontsize=8)
    st.pyplot(fig)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Distribuição por mês")
        fig, ax = plt.subplots(figsize=(6, 4))
        dados_box = diario.assign(Mês=diario['mes'].map(MESES))
        sns.boxplot(data=dados_box, x='Mês', y=escolha, color='#BBD3EE', ax=ax, fliersize=3)
        ax.set_ylabel(rotulo)
        ax.grid(axis='y', alpha=0.3)
        st.pyplot(fig)

    with col_b:
        st.subheader("Correlação entre leituras horárias")
        cols_corr = ['Temp. [Hora] (C)', 'Umi. (%)', 'Pressao (hPa)', 'Vel. Vento (m/s)', 'Nebulosidade (Decimos)']
        rotulos_corr = ['Temp.', 'Umidade', 'Pressão', 'Vento', 'Nebulosidade']
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(horario[cols_corr].corr(), annot=True, cmap='coolwarm', fmt='.2f',
                    vmin=-1, vmax=1, xticklabels=rotulos_corr, yticklabels=rotulos_corr, ax=ax)
        st.pyplot(fig)

    st.subheader("Temperatura × umidade por horário da leitura")
    fig, ax = plt.subplots(figsize=(10, 4))
    horario_plot = horario.dropna(subset=['Temp. [Hora] (C)', 'Umi. (%)']).copy()
    horario_plot['Horário (UTC)'] = (horario_plot['Hora (UTC)'] // 100).astype(int).map(lambda h: f"{h:02d}h")
    sns.scatterplot(data=horario_plot, x='Temp. [Hora] (C)', y='Umi. (%)',
                    hue='Horário (UTC)', palette='Set2', alpha=0.8, ax=ax)
    ax.set_xlabel('Temperatura (°C)')
    ax.set_ylabel('Umidade (%)')
    ax.grid(alpha=0.3)
    st.pyplot(fig)

# ---------------------------------------------------------------------------
# Vento
# ---------------------------------------------------------------------------

with abas[2]:
    vento = horario.dropna(subset=['Vel. Vento (m/s)', 'Dir. Vento (m/s)']).copy()
    # Na fonte a coluna se chama "Dir. Vento (m/s)", mas os valores são graus (0–360).
    vento = vento[vento['Vel. Vento (m/s)'] > 0]

    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.subheader("Rosa dos ventos")
        setores = 16
        largura = 2 * np.pi / setores
        vento['setor'] = ((vento['Dir. Vento (m/s)'] % 360) / (360 / setores) + 0.5).astype(int) % setores
        classes = [(0, 2, '< 2 m/s', '#C6DBEF'), (2, 4, '2–4 m/s', '#6BAED6'),
                   (4, 6, '4–6 m/s', '#2171B5'), (6, 99, '≥ 6 m/s', '#08306B')]
        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        base = np.zeros(setores)
        angulos = np.arange(setores) * largura
        for lo, hi, nome, cor in classes:
            m = vento['Vel. Vento (m/s)'].between(lo, hi, inclusive='left')
            contagem = vento[m]['setor'].value_counts().reindex(range(setores), fill_value=0).values
            freq = 100 * contagem / max(len(vento), 1)
            ax.bar(angulos, freq, width=largura * 0.95, bottom=base, color=cor, label=nome, edgecolor='white')
            base += freq
        ax.set_xticks(np.arange(0, 2 * np.pi, np.pi / 4))
        ax.set_xticklabels(['N', 'NE', 'L', 'SE', 'S', 'SO', 'O', 'NO'])
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=8)
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(decimals=0))
        ax.tick_params(axis='y', labelsize=7, labelcolor='grey')
        st.pyplot(fig)
        st.caption(f"{len(vento)} leituras com vento; calmarias (0 m/s) ficam fora da rosa.")

    with col_b:
        st.subheader("Velocidade por horário da leitura")
        fig, ax = plt.subplots(figsize=(6, 4))
        v = horario.dropna(subset=['Vel. Vento (m/s)']).copy()
        v['Horário (UTC)'] = (v['Hora (UTC)'] // 100).astype(int).map(lambda h: f"{h:02d}h")
        sns.boxplot(data=v, x='Horário (UTC)', y='Vel. Vento (m/s)', color='#BBD3EE', ax=ax, fliersize=3)
        ax.grid(axis='y', alpha=0.3)
        st.pyplot(fig)

        calmas = (horario['Vel. Vento (m/s)'] == 0).sum()
        total = horario['Vel. Vento (m/s)'].notna().sum()
        st.metric("Leituras em calmaria", f"{calmas} de {total}")

# ---------------------------------------------------------------------------
# Nevoeiro e fechamentos
# ---------------------------------------------------------------------------

with abas[3]:
    st.subheader("Escore exploratório de risco de nevoeiro")
    fig, ax = plt.subplots(figsize=(13, 4.5))
    cores = [COR_FECHADO if f else COR_NORMAL for f in diario['fechado']]
    ax.bar(diario['Data'], diario['fog_risk_score'], color=cores, alpha=0.75, width=1)
    ax.axhline(limiar, color=COR_LIMIAR, linestyle='--', linewidth=1.5)
    for data, evento in FECHAMENTOS.items():
        data_dt = pd.Timestamp(data)
        linha = diario[diario['Data'] == data_dt]
        if not linha.empty:
            ax.annotate(f"{data_dt:%d/%m}", xy=(data_dt, linha['fog_risk_score'].iloc[0]),
                        xytext=(0, 14), textcoords='offset points', ha='center',
                        fontsize=8, fontweight='bold', color=COR_FECHADO)
    ax.legend(handles=[mpatches.Patch(color=COR_NORMAL, label='Dia normal'),
                       mpatches.Patch(color=COR_FECHADO, label='Dia de fechamento'),
                       plt.Line2D([0], [0], color=COR_LIMIAR, linestyle='--',
                                  label=f'Percentil {percentil} = {limiar:.1f}')], fontsize=8)
    ax.set_ylabel('Escore (0–10)')
    ax.set_ylim(0, 11)
    formata_eixo_datas(ax)
    st.pyplot(fig)

    st.subheader("Datas de fechamento")
    linhas = []
    for data, evento in FECHAMENTOS.items():
        data_dt = pd.Timestamp(data)
        linha = diario_completo[diario_completo['Data'] == data_dt]
        tem_dados = not linha.empty and linha['temp_media'].notna().any()
        escore = linha['fog_risk_score'].iloc[0] if tem_dados else np.nan
        linhas.append({
            'Data': data_dt.strftime('%d/%m/%Y'),
            'Período': evento['periodo'],
            'Descrição': evento['descricao'],
            'Dados no dia': 'sim' if tem_dados else 'não',
            'Escore': round(escore, 1) if tem_dados else None,
            f'Acima do P{percentil}': ('sim' if escore >= limiar else 'não') if tem_dados else '—',
            'Umidade máx. (%)': linha['umidade_max'].iloc[0] if tem_dados else None,
            'Vento médio (m/s)': round(linha['vento_medio'].iloc[0], 1) if tem_dados else None,
        })
    st.dataframe(pd.DataFrame(linhas), width='stretch', hide_index=True)

    sem_dados = [l['Data'] for l in linhas if l['Dados no dia'] == 'não']
    if sem_dados:
        st.warning(f"Sem observações na base para: {', '.join(sem_dados)}. "
                   "Essas datas não entram nas comparações abaixo.")

    col_a, col_b = st.columns([1, 1])
    feats_radar = ['umidade_max', 'vento_medio', 'nebulo_media', 'chuva_diaria', 'amplitude_termica', 'pressao_media']
    rotulos_radar = ['Umidade máx.', 'Vento médio', 'Nebulosidade', 'Chuva', 'Amplitude\ntérmica', 'Pressão']

    with col_a:
        st.subheader("Fechamento × dia normal")
        if diario_completo['fechado'].sum() == 0:
            st.info("Nenhuma data de fechamento tem observações na base.")
        else:
            radar = diario_completo[feats_radar + ['fechado']].copy()
            for c in feats_radar:
                radar[c] = normaliza_0_10(radar[c]) / 10
            fech_med = radar[radar['fechado'] == 1][feats_radar].mean().values
            norm_med = radar[radar['fechado'] == 0][feats_radar].mean().values
            ang = np.linspace(0, 2 * np.pi, len(feats_radar), endpoint=False).tolist() + [0]
            fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
            for vals, cor, nome, alfa in [(fech_med, COR_FECHADO, 'Dias de fechamento', 0.25),
                                          (norm_med, COR_NORMAL, 'Dias normais', 0.2)]:
                v = vals.tolist() + [vals[0]]
                ax.plot(ang, v, 'o-', color=cor, linewidth=2, label=nome)
                ax.fill(ang, v, alpha=alfa, color=cor)
            ax.set_xticks(ang[:-1])
            ax.set_xticklabels(rotulos_radar, fontsize=9)
            ax.set_ylim(0, 1)
            ax.set_yticks([0.25, 0.5, 0.75])
            ax.set_yticklabels(['25%', '50%', '75%'], fontsize=7, color='grey')
            ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=8)
            st.pyplot(fig)
            st.caption("Valores normalizados de 0 a 1 sobre o ano todo.")

    with col_b:
        st.subheader("Médias comparadas")
        cols_comp = ['umidade_max', 'vento_medio', 'nebulo_media', 'chuva_diaria', 'pressao_media', 'fog_risk_score']
        comp = diario_completo.groupby('fechado')[cols_comp].mean().T.round(2)
        comp = comp.rename(columns={0: 'Dias normais', 1: 'Dias de fechamento'})
        comp.index = [VARIAVEIS.get(c, c) for c in comp.index]
        st.dataframe(comp, width='stretch')
        st.caption(f"Com {int(diario_completo['fechado'].sum())} dia(s) de fechamento na base, "
                   "a comparação é descritiva e não demonstra causalidade.")

    st.subheader("Dias de maior risco")
    top = diario.nlargest(15, 'fog_risk_score')[['Data', 'fog_risk_score', 'umidade_max', 'vento_medio',
                                                 'nebulo_media', 'pressao_media', 'chuva_diaria', 'fechado']]
    top = top.assign(Data=top['Data'].dt.strftime('%d/%m/%Y'), fechado=top['fechado'].map({1: 'sim', 0: ''}))
    st.dataframe(top.round(1).rename(columns={**VARIAVEIS, 'fechado': 'Fechamento'}),
                 width='stretch', hide_index=True)

# ---------------------------------------------------------------------------
# Padrões e anomalias
# ---------------------------------------------------------------------------

with abas[4]:
    col_k, col_c = st.columns(2)
    k = col_k.slider("Número de clusters (KMeans)", 2, 6, 4)
    contaminacao = col_c.slider("Proporção esperada de anomalias (Isolation Forest)", 0.01, 0.15, 0.05, 0.01)

    clusters, inercias, variancia = agrupa_e_detecta(diario_completo, k, contaminacao)
    clusters = clusters[clusters['Data'].between(inicio, fim)]

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Clusters no plano PCA")
        fig, ax = plt.subplots(figsize=(6, 5))
        for i in range(k):
            m = clusters['cluster'] == i
            ax.scatter(clusters.loc[m, 'pca1'], clusters.loc[m, 'pca2'], c=COR_CLUSTER[i],
                       alpha=0.6, s=35, label=f'Cluster {i}')
        mf = clusters['fechado'] == 1
        ax.scatter(clusters.loc[mf, 'pca1'], clusters.loc[mf, 'pca2'], c=COR_FECHADO, s=220,
                   marker='*', zorder=5, edgecolors='black', label='Fechamento')
        ax.set_xlabel(f'PC1 ({variancia[0] * 100:.1f}%)')
        ax.set_ylabel(f'PC2 ({variancia[1] * 100:.1f}%)')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        st.pyplot(fig)

    with col_b:
        st.subheader("Anomalias no plano PCA")
        fig, ax = plt.subplots(figsize=(6, 5))
        normais = clusters[clusters['anomalia_flag'] == 0]
        anomalos = clusters[clusters['anomalia_flag'] == 1]
        ax.scatter(normais['pca1'], normais['pca2'], c=COR_NORMAL, alpha=0.4, s=30, label='Normal')
        ax.scatter(anomalos['pca1'], anomalos['pca2'], c=COR_LIMIAR, alpha=0.9, s=60, marker='D',
                   label='Anomalia detectada')
        ax.scatter(clusters.loc[mf, 'pca1'], clusters.loc[mf, 'pca2'], c=COR_FECHADO, s=220,
                   marker='*', zorder=5, edgecolors='black', label='Fechamento')
        ax.set_xlabel(f'PC1 ({variancia[0] * 100:.1f}%)')
        ax.set_ylabel(f'PC2 ({variancia[1] * 100:.1f}%)')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        st.pyplot(fig)

    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.subheader("Perfil médio por cluster")
        perfil = clusters.groupby('cluster').agg(
            dias=('Data', 'count'), **{c: (c, 'mean') for c in FEATURES_CLUSTER},
            fechamentos=('fechado', 'sum')).round(2)
        st.dataframe(perfil.rename(columns=VARIAVEIS), width='stretch')
    with col_b:
        st.subheader("Método do cotovelo")
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot(list(inercias), list(inercias.values()), 'o-', color='steelblue')
        ax.axvline(k, color=COR_LIMIAR, linestyle='--')
        ax.set_xlabel('Clusters')
        ax.set_ylabel('Inércia')
        ax.grid(alpha=0.3)
        st.pyplot(fig)

    st.subheader("Dias anômalos")
    anom = clusters[clusters['anomalia_flag'] == 1].sort_values('umidade_max', ascending=False)
    anom = anom[['Data', 'cluster'] + FEATURES_CLUSTER + ['fechado']]
    anom = anom.assign(Data=anom['Data'].dt.strftime('%d/%m/%Y'), fechado=anom['fechado'].map({1: 'sim', 0: ''}))
    st.dataframe(anom.round(1).rename(columns={**VARIAVEIS, 'fechado': 'Fechamento'}),
                 width='stretch', hide_index=True)

# ---------------------------------------------------------------------------
# Qualidade dos dados
# ---------------------------------------------------------------------------

with abas[5]:
    st.subheader("Cobertura temporal")
    calendario = pd.DataFrame({'Data': pd.date_range(inicio, fim, freq='D')})
    obs_dia = horario.groupby('Data')['Temp. [Hora] (C)'].count().rename('leituras')
    calendario = calendario.merge(obs_dia, on='Data', how='left').fillna({'leituras': 0})
    calendario['mes'] = calendario['Data'].dt.month
    calendario['dia'] = calendario['Data'].dt.day

    mapa = calendario.pivot(index='mes', columns='dia', values='leituras')
    mapa.index = mapa.index.map(MESES)
    fig, ax = plt.subplots(figsize=(13, 0.5 * len(mapa) + 1.2))
    sns.heatmap(mapa, cmap='Blues', vmin=0, vmax=max(3, mapa.max().max()), linewidths=0.5,
                linecolor='white', cbar_kws={'label': 'Leituras de temperatura no dia'}, ax=ax)
    ax.set_xlabel('Dia do mês')
    ax.set_ylabel('')
    st.pyplot(fig)

    sem_leitura = calendario[calendario['leituras'] == 0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Dias no calendário", len(calendario))
    c2.metric("Dias sem nenhuma leitura", len(sem_leitura))
    c3.metric("Última data na base", f"{diario_completo['Data'].max():%d/%m/%Y}")

    st.subheader("Valores ausentes por variável (leituras horárias)")
    ausentes = pd.DataFrame({
        'Leituras': horario[COLUNAS_HORARIAS].notna().sum(),
        'Ausentes': horario[COLUNAS_HORARIAS].isna().sum(),
    })
    ausentes['% ausente'] = (100 * ausentes['Ausentes'] / len(horario)).round(1)
    st.dataframe(ausentes, width='stretch')
    st.caption("A coluna “Dir. Vento (m/s)” vem assim da fonte, mas contém direção em graus.")

    if not sem_leitura.empty:
        with st.expander(f"Ver os {len(sem_leitura)} dias sem leitura"):
            st.write(", ".join(sem_leitura['Data'].dt.strftime('%d/%m').tolist()))
