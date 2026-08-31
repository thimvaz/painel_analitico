"""
Dashboard de Análise de Notas — Colégio Criarte
Versão 2.1: Otimizada para desempenho, sem Swarmplot na UI.
"""
import io
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from data_logic import (
    AREAS_FUNDAMENTAL, AREAS_MEDIO, MEDIA_MINIMA_PADRAO,
    detectar_sistema, carregar_turma,
    montar_tabela_foco, preparar_dados_turmas,
    area_da_disciplina, listar_areas_com_disciplinas,
    calcular_medias_contextuais,
)
from viz_components import (
    plot_scatter_contexto,
    plot_scatter_multi_disciplina,
    plot_radar_turma,
    plot_radar_aluno,
    plot_kde_disciplinas,
    plot_kde_turmas,
    plot_boxplot_disciplinas,
    plot_correlacao,
)
from report_generator import (
    gerar_relatorio_aluno,
    gerar_relatorio_turma,
    gerar_relatorios_turma,
    gerar_relatorios_completos,
    COMPONENTES_DISPONIVEIS,
    TEMPLATES_ALUNO,
)

st.set_page_config(page_title="Análise de Notas — Criarte", layout="wide")

TEMAS_SEABORN = ['darkgrid', 'whitegrid', 'dark', 'white', 'ticks']

# Inicialização do estado
if 'turmas' not in st.session_state:
    st.session_state.turmas = {}
if 'config' not in st.session_state:
    st.session_state.config = {
        'media_minima': MEDIA_MINIMA_PADRAO,
        'titulo_global': 'Análise de Notas',
        'data_relatorio': datetime.now().strftime('%d/%m/%Y'),
        'tema': 'darkgrid',
    }
if 'selecao_disciplinas' not in st.session_state:
    st.session_state.selecao_disciplinas = {}  # {turma: [disciplinas]}

# ============================================================================
# Caches
# ============================================================================

@st.cache_data
def cached_preparar_dados_turmas(turmas_dict, turmas_selecionadas):
    """Cache para concatenação de DataFrames."""
    return preparar_dados_turmas(turmas_dict, turmas_selecionadas)

@st.cache_data
def cached_calcular_medias_contextuais(df, disciplinas, areas):
    """Cache para médias contextuais."""
    return calcular_medias_contextuais(df, disciplinas, areas)

# ============================================================================
# Sidebar — Carregar Turmas
# ============================================================================
with st.sidebar:
    st.image("logo.png", use_container_width=True)
    st.header("📂 1. Carregar Turmas")

    arquivos = st.file_uploader(
        "Arquivos das turmas (.csv ou .xlsx)",
        type=['csv', 'xlsx'],
        accept_multiple_files=True,
    )
    media_minima = st.number_input(
        "Média mínima de referência",
        min_value=0.0, max_value=10.0,
        value=MEDIA_MINIMA_PADRAO, step=0.5,
    )
    st.session_state.config['media_minima'] = media_minima

    data_rel = st.date_input(
        "Data do relatório",
        value=datetime.now().date(),
        format="DD/MM/YYYY",
    )
    st.session_state.config['data_relatorio'] = data_rel.strftime('%d/%m/%Y')

    if arquivos:
        for arq in arquivos:
            nome_base = arq.name.rsplit('.', 1)[0]
            with st.expander(f"⚙️ {nome_base}", expanded=False):
                nome_turma = st.text_input(
                    "Nome da turma", value=nome_base, key=f"nome_{arq.name}"
                )
                if arq.name.lower().endswith('.csv'):
                    df_preview = pd.read_csv(io.BytesIO(arq.getvalue()), encoding='utf-8-sig')
                else:
                    df_preview = pd.read_excel(io.BytesIO(arq.getvalue()))
                cols_disc = [c for c in df_preview.columns if c not in ('n', 'nome')]
                sistema = detectar_sistema(cols_disc)
                opcoes = {
                    'Ensino Fundamental': AREAS_FUNDAMENTAL,
                    'Ensino Médio': AREAS_MEDIO,
                }
                escolha = st.selectbox(
                    "Mapeamento de áreas",
                    options=list(opcoes.keys()),
                    index=0 if sistema == 'fundamental' else 1,
                    key=f"area_{arq.name}",
                )
                areas_arq = opcoes[escolha]
                try:
                    info = carregar_turma(
                        io.BytesIO(arq.getvalue()), arq.name, nome_turma, areas_arq
                    )
                    st.session_state.turmas[nome_turma] = info
                    # Inicializa seleção de disciplinas padrão (primeiras 3)
                    if nome_turma not in st.session_state.selecao_disciplinas:
                        st.session_state.selecao_disciplinas[nome_turma] = info['disciplinas'][:3]
                    st.caption(f"{len(info['df'])} alunos · {len(info['disciplinas'])} disciplinas")
                except Exception as e:
                    st.error(f"Erro ao carregar: {e}")

if not st.session_state.turmas:
    st.info("Carregue pelo menos uma turma na barra lateral para começar.")
    st.stop()

# ============================================================================
# Sidebar — Seleção e Configurações
# ============================================================================
with st.sidebar:
    st.header("📊 2. Seleção e Configurações")

    nomes_turmas = list(st.session_state.turmas.keys())
    turmas_selecionadas = st.multiselect(
        "Turmas para análise",
        options=nomes_turmas,
        default=nomes_turmas,
    )
    if not turmas_selecionadas:
        st.warning("Selecione ao menos uma turma.")
        st.stop()

    # Disciplinas: usar persistência por turma
    todas_disciplinas = sorted(set(
        d for t in turmas_selecionadas
        for d in st.session_state.turmas[t]['disciplinas']
    ))
    disciplinas_default = []
    for t in turmas_selecionadas:
        disciplinas_default.extend(st.session_state.selecao_disciplinas.get(t, []))
    disciplinas_default = list(dict.fromkeys(disciplinas_default))  # remove duplicadas, mantém ordem

    # Se nenhuma padrão (ex: turma nova sem seleção), usar primeiras 3
    if not disciplinas_default:
        disciplinas_default = todas_disciplinas[:3]

    disciplinas_selecionadas = st.multiselect(
        "Disciplinas para análise",
        options=todas_disciplinas,
        default=disciplinas_default,
        key="disciplinas_selecionadas",
    )
    # Atualiza seleção persistente
    for t in turmas_selecionadas:
        # Guarda apenas as que estão entre as selecionadas
        discs_da_turma = st.session_state.turmas[t]['disciplinas']
        selecionadas_da_turma = [d for d in disciplinas_selecionadas if d in discs_da_turma]
        st.session_state.selecao_disciplinas[t] = selecionadas_da_turma

    if not disciplinas_selecionadas:
        st.warning("Selecione ao menos uma disciplina.")
        st.stop()

    titulo = st.text_input("Título do relatório", value=st.session_state.config['titulo_global'])
    st.session_state.config['titulo_global'] = titulo

    # Tema
    st.divider()
    tema_escolhido = st.selectbox(
        "🎨 Tema dos gráficos",
        options=TEMAS_SEABORN,
        index=TEMAS_SEABORN.index(st.session_state.config.get('tema', 'darkgrid')),
    )
    st.session_state.config['tema'] = tema_escolhido

# ============================================================================
# Dados consolidados
# ============================================================================
df_all = cached_preparar_dados_turmas(st.session_state.turmas, turmas_selecionadas)
if df_all.empty:
    st.warning("Nenhum dado disponível.")
    st.stop()

areas_ref = st.session_state.turmas[turmas_selecionadas[0]]['areas']
tema = st.session_state.config['tema']
media_minima = st.session_state.config['media_minima']

# ============================================================================
# Cabeçalho principal
# ============================================================================
st.header(st.session_state.config['titulo_global'])
st.caption(f"Data: {st.session_state.config['data_relatorio']}")

# ============================================================================
# Abas principais
# ============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Distribuições",
    "📊 Comparação entre Turmas",
    "🔍 Análise Avançada",
    "👤 Relatório por Aluno",
    "📁 Exportar Relatórios",
])

# ----------------------------------------------------------------------------
# TAB 1: Distribuições
# ----------------------------------------------------------------------------
with tab1:
    st.subheader("Distribuição das notas")

    if disciplinas_selecionadas:
        st.write("**Boxplot geral**")
        with st.spinner("Gerando boxplot..."):
            fig = plot_boxplot_disciplinas(
                df_all, disciplinas_selecionadas, media_minima,
                hue_col='turma' if len(turmas_selecionadas) > 1 else None,
                tema=tema,
            )
            st.pyplot(fig)
            plt.close(fig)

        st.divider()
        st.write("**Histogramas individuais**")
        n_cols = st.slider("Número de colunas", 2, 4, 3, key="hist_cols_dist")
        cols_ui = st.columns(n_cols)
        for i, disc in enumerate(disciplinas_selecionadas):
            with cols_ui[i % n_cols]:
                fig, ax = plt.subplots(figsize=(4, 3))
                sns.set_theme(style=tema)
                sns.histplot(df_all[disc].dropna(), bins=10, kde=True, ax=ax)
                ax.axvline(media_minima, color='red', linestyle='--',
                           label=f'Mínima {media_minima}')
                ax.set_title(disc)
                ax.set_xlim(0, 10)
                ax.set_xlabel('Nota')
                ax.set_ylabel('Frequência')
                ax.legend(fontsize=7)
                st.pyplot(fig)
                plt.close(fig)

# ----------------------------------------------------------------------------
# TAB 2: Comparação entre Turmas
# ----------------------------------------------------------------------------
with tab2:
    st.subheader("Comparação entre Turmas")
    tipo_comp = st.radio(
        "Comparar por",
        ['Disciplina', 'Média Geral'],
        horizontal=True,
        key="tipo_comp",
    )

    if tipo_comp == 'Disciplina':
        disc_comp = st.selectbox("Disciplina", disciplinas_selecionadas, key="disc_comp")
        if disc_comp:
            dados_comp = []
            for turma in turmas_selecionadas:
                df_t = st.session_state.turmas[turma]['df']
                if disc_comp in df_t.columns:
                    temp = pd.DataFrame({
                        'nota': df_t[disc_comp].dropna(),
                        'turma': turma,
                    })
                    dados_comp.append(temp)
            if dados_comp:
                df_comp = pd.concat(dados_comp, ignore_index=True)
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.set_theme(style=tema)
                sns.boxplot(data=df_comp, x='turma', y='nota', palette='viridis', ax=ax)
                ax.axhline(media_minima, color='red', linestyle='--',
                           label=f'Mínima {media_minima}')
                ax.set_title(f'Distribuição de {disc_comp} por Turma')
                ax.set_ylabel('Nota')
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)
                st.dataframe(
                    df_comp.groupby('turma')['nota'].describe().round(2),
                    use_container_width=True,
                )
    else:
        dados_media = []
        for turma in turmas_selecionadas:
            df_t = st.session_state.turmas[turma]['df']
            disc_t = st.session_state.turmas[turma]['disciplinas']
            if disc_t:
                dados_media.append(pd.DataFrame({
                    'media_geral': df_t[disc_t].mean(axis=1, skipna=True).round(2),
                    'turma': turma,
                }))
        if dados_media:
            df_media = pd.concat(dados_media, ignore_index=True)
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.set_theme(style=tema)
            sns.boxplot(data=df_media, x='turma', y='media_geral', palette='viridis', ax=ax)
            ax.axhline(media_minima, color='red', linestyle='--',
                       label=f'Mínima {media_minima}')
            ax.set_title('Média Geral por Turma')
            ax.set_ylabel('Média Geral')
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe(
                df_media.groupby('turma')['media_geral'].describe().round(2),
                use_container_width=True,
            )

    st.divider()
    st.write("**Matriz de Correlação**")
    if len(disciplinas_selecionadas) > 1:
        fig = plot_correlacao(df_all, disciplinas_selecionadas, tema=tema)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Selecione mais de uma disciplina para ver a correlação.")

# ----------------------------------------------------------------------------
# TAB 3: Análise Avançada
# ----------------------------------------------------------------------------
with tab3:
    st.subheader("Análise Avançada")
    sub_scatter, sub_radar, sub_kde = st.tabs(["📍 Scatterplots", "🎯 Radar", "📈 KDE"])

    # ---- Scatterplots ----
    with sub_scatter:
        st.write("#### Configurações do Scatterplot")

        tipo_scatter = st.radio(
            "Tipo de Scatter",
            [
                "Nota vs Média da Área (sem ela)",
                "Nota vs Média Geral (sem ela)",
                "Multi-Disciplina (comparar até 4)",
            ],
            key="tipo_scatter",
        )

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            tamanho_ponto = st.selectbox(
                "Tamanho do ponto",
                ['fixo', 'media_geral', 'media_area'],
                format_func=lambda x: {'fixo': 'Fixo', 'media_geral': 'Média Geral', 'media_area': 'Média da Área'}[x],
                key="scatter_tamanho",
            )
        with col_s2:
            reta_ajuste = st.toggle("Reta de Ajuste (R² e IC 95%)", value=True, key="scatter_reta")

        turma_scatter = st.selectbox("Turma de referência", turmas_selecionadas, key="scatter_turma")
        df_scatter = st.session_state.turmas[turma_scatter]['df']
        discs_scatter = st.session_state.turmas[turma_scatter]['disciplinas']
        areas_scatter = st.session_state.turmas[turma_scatter]['areas']

        if tipo_scatter == "Nota vs Média da Área (sem ela)":
            disc_s = st.selectbox("Disciplina foco", discs_scatter, key="scatter_disc_area")
            if st.button("Gerar Scatterplot", key="btn_scatter_area"):
                with st.spinner("Gerando..."):
                    fig = plot_scatter_contexto(
                        df_scatter, disc_s, areas_scatter, discs_scatter,
                        modo='area', tamanho_ponto=tamanho_ponto,
                        reta_ajuste=reta_ajuste, media_minima=media_minima, tema=tema,
                    )
                    st.pyplot(fig)
                    plt.close(fig)

        elif tipo_scatter == "Nota vs Média Geral (sem ela)":
            disc_s = st.selectbox("Disciplina foco", discs_scatter, key="scatter_disc_geral")
            if st.button("Gerar Scatterplot", key="btn_scatter_geral"):
                with st.spinner("Gerando..."):
                    fig = plot_scatter_contexto(
                        df_scatter, disc_s, areas_scatter, discs_scatter,
                        modo='geral', tamanho_ponto=tamanho_ponto,
                        reta_ajuste=reta_ajuste, media_minima=media_minima, tema=tema,
                    )
                    st.pyplot(fig)
                    plt.close(fig)

        else:  # Multi-disciplina
            discs_multi = st.multiselect(
                "Disciplinas (máximo 4)",
                options=discs_scatter,
                default=discs_scatter[:2] if len(discs_scatter) >= 2 else discs_scatter,
                max_selections=4,
                key="scatter_multi_discs",
            )
            modo_multi = st.radio(
                "Eixo X (contexto)",
                ['geral', 'area'],
                format_func=lambda x: 'Média Geral (sem ela)' if x == 'geral' else 'Média da Área (sem ela)',
                horizontal=True,
                key="scatter_multi_modo",
            )
            if st.button("Gerar Scatterplot Multi-Disciplina", key="btn_scatter_multi"):
                if len(discs_multi) < 2:
                    st.warning("Selecione ao menos 2 disciplinas.")
                else:
                    with st.spinner("Gerando..."):
                        fig = plot_scatter_multi_disciplina(
                            df_all, discs_multi, areas_ref,
                            todas_disciplinas=todas_disciplinas,
                            modo=modo_multi,
                            tamanho_ponto=tamanho_ponto,
                            reta_ajuste=reta_ajuste,
                            media_minima=media_minima,
                            tema=tema,
                        )
                        st.pyplot(fig)
                        plt.close(fig)

    # ---- Radar ----
    with sub_radar:
        st.write("#### Configurações do Radar")

        modo_radar = st.radio("Modo", ['Por Turma', 'Por Aluno'], horizontal=True, key="radar_modo")

        if modo_radar == 'Por Turma':
            turma_radar = st.selectbox("Turma", turmas_selecionadas, key="radar_turma")
            df_radar = st.session_state.turmas[turma_radar]['df']
            areas_radar = st.session_state.turmas[turma_radar]['areas']
            if st.button("Gerar Radar", key="btn_radar_turma"):
                with st.spinner("Gerando..."):
                    fig = plot_radar_turma(df_radar, areas_radar, turma_radar, tema=tema)
                    st.pyplot(fig)
                    plt.close(fig)

        else:
            turma_radar_a = st.selectbox("Turma", turmas_selecionadas, key="radar_turma_aluno")
            df_radar_a = st.session_state.turmas[turma_radar_a]['df']
            areas_radar_a = st.session_state.turmas[turma_radar_a]['areas']
            discs_radar_a = st.session_state.turmas[turma_radar_a]['disciplinas']

            aluno_radar = st.selectbox("Aluno", df_radar_a['nome'].unique(), key="radar_aluno")
            modo_eixo = st.radio(
                "Eixos do radar",
                ['area', 'disciplina'],
                format_func=lambda x: 'Por Área' if x == 'area' else 'Por Disciplina',
                horizontal=True,
                key="radar_eixo",
            )
            discs_radar_sel = None
            if modo_eixo == 'disciplina':
                discs_radar_sel = st.multiselect(
                    "Disciplinas para o radar",
                    options=discs_radar_a,
                    default=discs_radar_a,
                    key="radar_discs",
                )
            if st.button("Gerar Radar", key="btn_radar_aluno"):
                with st.spinner("Gerando..."):
                    fig = plot_radar_aluno(
                        df_radar_a, aluno_radar, areas_radar_a,
                        modo_eixo=modo_eixo,
                        disciplinas_sel=discs_radar_sel,
                        tema=tema,
                    )
                    st.pyplot(fig)
                    plt.close(fig)

    # ---- KDE ----
    with sub_kde:
        st.write("#### Configurações KDE")

        cenario_kde = st.radio(
            "Cenário",
            [
                "Várias Disciplinas — mesma turma",
                "Mesma Disciplina — várias turmas",
            ],
            key="kde_cenario",
        )

        if cenario_kde == "Várias Disciplinas — mesma turma":
            turma_kde = st.selectbox("Turma", turmas_selecionadas, key="kde_turma_c1")
            df_kde = st.session_state.turmas[turma_kde]['df']
            discs_kde = st.session_state.turmas[turma_kde]['disciplinas']
            discs_kde_sel = st.multiselect(
                "Disciplinas (máximo 8)",
                options=discs_kde,
                default=discs_kde[:5] if len(discs_kde) >= 5 else discs_kde,
                max_selections=8,
                key="kde_discs_c1",
            )
            if st.button("Gerar KDE", key="btn_kde_c1"):
                if discs_kde_sel:
                    with st.spinner("Gerando..."):
                        fig = plot_kde_disciplinas(
                            df_kde, discs_kde_sel, turma_kde,
                            media_minima=media_minima, tema=tema,
                        )
                        st.pyplot(fig)
                        plt.close(fig)

        else:  # Mesma Disciplina — várias turmas
            disc_kde = st.selectbox("Disciplina", todas_disciplinas, key="kde_disc_c2")
            turmas_kde_sel = st.multiselect(
                "Turmas (máximo 8)",
                options=turmas_selecionadas,
                default=turmas_selecionadas,
                max_selections=8,
                key="kde_turmas_c2",
            )
            if st.button("Gerar KDE", key="btn_kde_c2"):
                if turmas_kde_sel:
                    with st.spinner("Gerando..."):
                        fig = plot_kde_turmas(
                            st.session_state.turmas, turmas_kde_sel,
                            modo='disciplina', alvo=disc_kde,
                            media_minima=media_minima, tema=tema,
                        )
                        st.pyplot(fig)
                        plt.close(fig)

# ----------------------------------------------------------------------------
# TAB 4: Relatório por Aluno
# ----------------------------------------------------------------------------
with tab4:
    st.subheader("Relatório por Aluno")

    turma_aluno = st.selectbox("Turma", turmas_selecionadas, key="aluno_turma")
    df_turma_a = st.session_state.turmas[turma_aluno]['df']
    disciplinas_turma = st.session_state.turmas[turma_aluno]['disciplinas']
    areas_turma = st.session_state.turmas[turma_aluno]['areas']
    aluno = st.selectbox("Aluno", df_turma_a['nome'].unique(), key="aluno_nome")

    if aluno:
        aluno_data = df_turma_a[df_turma_a['nome'] == aluno]
        notas_aluno = aluno_data[disciplinas_turma].iloc[0].round(2)
        medias_turma_col = df_turma_a[disciplinas_turma].mean().round(2)
        medianas_turma_col = df_turma_a[disciplinas_turma].median().round(2)
        dif_mediana = (notas_aluno - medianas_turma_col).round(2)

        st.write(f"### {aluno} — Turma {turma_aluno}")
        table_data = pd.DataFrame({
            'Disciplina': disciplinas_turma,
            'Aluno': notas_aluno.values,
            'Média Turma': medias_turma_col.values,
            'Mediana Turma': medianas_turma_col.values,
            'Dif. Mediana': dif_mediana.values,
        })
        st.dataframe(table_data, hide_index=True, use_container_width=True)

        st.write("### Radar por Áreas")
        with st.spinner("Gerando radar..."):
            fig = plot_radar_aluno(df_turma_a, aluno, areas_turma, modo_eixo='area', tema=tema)
            st.pyplot(fig)
            plt.close(fig)

        # Scatter por área opcional
        if st.checkbox("Mostrar Scatter por Área", value=False):
            st.write("### Média por Área vs Média Geral")
            st.caption("Cada subplot é uma área. Ponto vermelho = aluno selecionado.")
            with st.spinner("Gerando scatter por área..."):
                from viz_components import plot_scatter_area_aluno
                fig = plot_scatter_area_aluno(
                    df_turma_a, areas_turma, aluno,
                    media_minima=media_minima, reta_ajuste=True, tema=tema,
                )
                st.pyplot(fig)
                plt.close(fig)

        st.write("### Distribuição por Disciplina")
        n_cols = st.slider("Colunas por linha", 2, 4, 3, key="hist_cols_aluno")
        cols_ui = st.columns(n_cols)
        for i, disc in enumerate(disciplinas_turma):
            with cols_ui[i % n_cols]:
                fig, ax = plt.subplots(figsize=(4, 3))
                sns.set_theme(style=tema)
                sns.histplot(df_turma_a[disc].dropna(), bins=10, kde=True, ax=ax)
                nota_a = notas_aluno[disc]
                if pd.notna(nota_a):
                    ax.axvline(nota_a, color='red', linestyle='--', linewidth=2,
                               label=f'{aluno}: {nota_a:.2f}')
                ax.axvline(media_minima, color='orange', linestyle=':', label=f'Mín: {media_minima}')
                ax.set_title(disc)
                ax.set_xlim(0, 10)
                ax.set_xlabel('Nota')
                ax.set_ylabel('Frequência')
                ax.legend(fontsize=7)
                st.pyplot(fig)
                plt.close(fig)

# ----------------------------------------------------------------------------
# TAB 5: Exportar Relatórios
# ----------------------------------------------------------------------------
with tab5:
    st.subheader("Exportar Relatórios")

    st.write("#### 1. Configurar Relatório")

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        template_rel = st.selectbox(
            "Perfil do Relatório",
            options=['executivo', 'padrao', 'completo', 'personalizado'],
            format_func=lambda x: {
                'executivo': '📋 Executivo (tabela + radar)',
                'padrao': '📄 Padrão (tabela + histogramas + boxplot + radar)',
                'completo': '📚 Completo (tudo)',
                'personalizado': '🛠️ Personalizado',
            }[x],
            key="template_rel",
        )
    with col_e2:
        escopo_rel = st.selectbox(
            "Escopo",
            options=['aluno', 'turma', 'ambos'],
            format_func=lambda x: {
                'aluno': '👤 Relatório Individual (ZIP com PDFs)',
                'turma': '🏫 Relatório da Turma (PDF único)',
                'ambos': '📦 Ambos (ZIP: turma + alunos)',
            }[x],
            key="escopo_rel",
        )

    componentes_custom = None
    if template_rel == 'personalizado':
        st.write("**Selecione os componentes:**")
        componentes_custom = []
        chaves = [c[0] for c in COMPONENTES_DISPONIVEIS]
        labels = {c[0]: c[1] for c in COMPONENTES_DISPONIVEIS}
        cols_comps = st.columns(3)
        for i, chave in enumerate(chaves):
            with cols_comps[i % 3]:
                if st.checkbox(labels[chave], value=True, key=f"comp_{chave}"):
                    componentes_custom.append(chave)

    st.write("#### 2. Selecionar Turmas e Gerar")
    turmas_export = st.multiselect(
        "Turmas para exportar",
        options=turmas_selecionadas,
        default=turmas_selecionadas,
        key="turmas_export",
    )

    if st.button("📄 Gerar e Baixar", type="primary", key="btn_exportar"):
        if not turmas_export:
            st.warning("Selecione ao menos uma turma.")
        else:
            for turma in turmas_export:
                df_t = st.session_state.turmas[turma]['df']
                disciplinas_t = st.session_state.turmas[turma]['disciplinas']
                areas_t = st.session_state.turmas[turma]['areas']
                data_str = st.session_state.config['data_relatorio']

                with st.spinner(f"Gerando relatório da turma {turma}..."):
                    if escopo_rel == 'turma':
                        buf = gerar_relatorio_turma(
                            df_t, turma, disciplinas_t, areas_t,
                            media_minima, data_str, template_rel,
                            componentes_custom, tema,
                        )
                        if buf:
                            st.download_button(
                                f"⬇️ Baixar PDF — Turma {turma}",
                                data=buf,
                                file_name=f"relatorio_turma_{turma}.pdf",
                                mime="application/pdf",
                                key=f"dl_turma_{turma}",
                            )

                    elif escopo_rel == 'aluno':
                        buf = gerar_relatorios_turma(
                            df_t, turma, disciplinas_t, areas_t,
                            media_minima, data_str, template_rel,
                            componentes_custom, tema,
                        )
                        if buf:
                            st.download_button(
                                f"⬇️ Baixar ZIP — Alunos da Turma {turma}",
                                data=buf,
                                file_name=f"relatorios_alunos_{turma}.zip",
                                mime="application/zip",
                                key=f"dl_alunos_{turma}",
                            )

                    else:  # ambos
                        buf = gerar_relatorios_completos(
                            df_t, turma, disciplinas_t, areas_t,
                            media_minima, data_str, template_rel,
                            componentes_custom, tema,
                        )
                        if buf:
                            st.download_button(
                                f"⬇️ Baixar ZIP Completo — Turma {turma}",
                                data=buf,
                                file_name=f"relatorios_completos_{turma}.zip",
                                mime="application/zip",
                                key=f"dl_completo_{turma}",
                            )

    st.divider()
    st.write("#### Relatório Individual Rápido")
    col_ri1, col_ri2 = st.columns(2)
    with col_ri1:
        turma_ri = st.selectbox("Turma", turmas_selecionadas, key="ri_turma")
        df_ri = st.session_state.turmas[turma_ri]['df']
        areas_ri = st.session_state.turmas[turma_ri]['areas']
        discs_ri = st.session_state.turmas[turma_ri]['disciplinas']
    with col_ri2:
        aluno_ri = st.selectbox("Aluno", df_ri['nome'].unique(), key="ri_aluno")

    if st.button("📄 Gerar PDF deste Aluno", key="btn_ri"):
        with st.spinner(f"Gerando PDF de {aluno_ri}..."):
            buf = gerar_relatorio_aluno(
                df_ri, aluno_ri, discs_ri, areas_ri, turma_ri,
                media_minima,
                st.session_state.config['data_relatorio'],
                template_rel,
                componentes_custom,
                tema,
            )
            if buf:
                st.download_button(
                    "⬇️ Baixar PDF",
                    data=buf,
                    file_name=f"relatorio_{aluno_ri}.pdf",
                    mime="application/pdf",
                    key="dl_ri",
                )

# ============================================================================
# Rodapé
# ============================================================================
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #888;'>Feito Pelo Vaz</div>",
    unsafe_allow_html=True,
)
