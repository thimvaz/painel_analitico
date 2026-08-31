"""
Geração de relatórios PDF a partir dos dados e visualizações.
Cada componente visual é uma função isolada que escreve uma página no PdfPages.
Templates pré-definidos (Executivo, Padrão, Completo) + modo Personalizado.
"""
import io
import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from datetime import datetime

from viz_components import (
    plot_histograma_aluno,
    plot_boxplot_disciplinas,
    plot_scatter_contexto,
    plot_scatter_area_aluno,
    plot_radar_aluno,
    plot_radar_turma,
    plot_kde_disciplinas,
    plot_correlacao,
    plot_swarmplot,
)
from data_logic import calcular_media_geral_sem_disciplina

MEDIA_MINIMA_PADRAO = 5.0

# ---------------------------------------------------------------------------
# Cabeçalho
# ---------------------------------------------------------------------------

def _add_header(fig, cabecalho, data_str):
    fig.text(0.5, 0.98, cabecalho, ha='center', va='top', fontsize=12, weight='bold')
    fig.text(0.5, 0.95, f"Data: {data_str}", ha='center', va='top', fontsize=9, color='gray')

# ---------------------------------------------------------------------------
# Componentes individuais
# ---------------------------------------------------------------------------

def _comp_tabela_resumida(pdf, df_turma, aluno_nome, disciplinas, turma_nome, data_str, media_minima, incluir_boxplot=False, tema='darkgrid'):
    import seaborn as sns
    from viz_components import _aplicar_tema
    from matplotlib.gridspec import GridSpec
    _aplicar_tema(tema)

    aluno_row = df_turma[df_turma['nome'] == aluno_nome]
    if aluno_row.empty:
        return
    notas_aluno = aluno_row[disciplinas].iloc[0].round(2)
    medias_turma = df_turma[disciplinas].mean().round(2)
    medianas_turma = df_turma[disciplinas].median().round(2)
    dif_mediana = (notas_aluno - medianas_turma).round(2)
    percentil = []
    for disc in disciplinas:
        if pd.notna(notas_aluno[disc]):
            pct = (df_turma[disc].dropna() <= notas_aluno[disc]).mean() * 100
            percentil.append(round(pct, 1))
        else:
            percentil.append(np.nan)

    table_data = pd.DataFrame({
        'Disciplina': disciplinas,
        'Aluno': notas_aluno.values,
        'Média Turma': medias_turma.values,
        'Mediana Turma': medianas_turma.values,
        'Dif. Mediana': dif_mediana.values,
        'Percentil (%)': percentil,
    })

    cabe_junto = incluir_boxplot and len(disciplinas) <= 12

    if cabe_junto:
        fig = plt.figure(figsize=(8.27, 11.69))
        gs = GridSpec(2, 1, figure=fig, height_ratios=[1, 1.3], hspace=0.35)
        ax_tab = fig.add_subplot(gs[0])
        ax_box = fig.add_subplot(gs[1])

        ax_tab.axis('off')
        table = ax_tab.table(
            cellText=table_data.values,
            colLabels=table_data.columns,
            loc='center', cellLoc='center',
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        ax_tab.set_title(f'Resumo — {aluno_nome} / Turma {turma_nome}', fontsize=11, pad=4)

        melted = df_turma[disciplinas].melt(var_name='disciplina', value_name='nota').dropna()
        sns.boxplot(data=melted, x='disciplina', y='nota', palette='viridis', ax=ax_box)
        for i, disc in enumerate(disciplinas):
            nota_a = notas_aluno[disc]
            if pd.notna(nota_a):
                ax_box.scatter([i], [nota_a], color='red', s=50, zorder=5)
        ax_box.axhline(media_minima, color='red', linestyle='--', linewidth=1,
                       alpha=0.8, label=f'Mínima {media_minima}  ● Aluno')
        ax_box.set_title('Distribuição por Disciplina', fontsize=10)
        ax_box.set_xlabel('')
        ax_box.set_ylabel('Nota')
        ax_box.set_xticklabels(ax_box.get_xticklabels(), rotation=35, ha='right', fontsize=7)
        ax_box.legend(fontsize=7)

        _add_header(fig, f"{aluno_nome} — Turma {turma_nome}", data_str)
        plt.tight_layout(rect=[0, 0.03, 1, 0.92])
        pdf.savefig(fig)
        plt.close(fig)

    else:
        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.axis('off')
        table = ax.table(
            cellText=table_data.values,
            colLabels=table_data.columns,
            loc='center', cellLoc='center',
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        ax.set_title(f'Resumo — {aluno_nome} / Turma {turma_nome}', fontsize=13)
        _add_header(fig, f"{aluno_nome} — Turma {turma_nome}", data_str)
        plt.tight_layout(rect=[0, 0.03, 1, 0.92])
        pdf.savefig(fig)
        plt.close(fig)

        if incluir_boxplot:
            _comp_boxplot(pdf, df_turma, disciplinas, turma_nome, data_str, media_minima, tema)


def _comp_histogramas_v2(pdf, df_turma, aluno_nome, disciplinas, turma_nome, data_str, media_minima, tema):
    import seaborn as sns
    from viz_components import _aplicar_tema
    _aplicar_tema(tema)
    aluno_row = df_turma[df_turma['nome'] == aluno_nome]
    por_pagina = 6
    paginas = (len(disciplinas) + por_pagina - 1) // por_pagina
    for pag in range(paginas):
        discs_pag = disciplinas[pag * por_pagina: (pag + 1) * por_pagina]
        n_rows = (len(discs_pag) + 1) // 2
        fig, axes = plt.subplots(n_rows, 2, figsize=(8.27, 11.69))
        axes = axes.flatten() if len(discs_pag) > 1 else [axes]
        for i, disc in enumerate(discs_pag):
            ax = axes[i]
            dados = df_turma[disc].dropna()
            sns.histplot(dados, bins=10, kde=True, ax=ax, color='steelblue')
            if not aluno_row.empty:
                nota = aluno_row[disc].iloc[0]
                if pd.notna(nota):
                    ax.axvline(nota, color='red', linestyle='--', linewidth=2,
                               label=f'{aluno_nome}: {nota:.2f}')
            ax.axvline(media_minima, color='orange', linestyle=':', linewidth=1.5,
                       label=f'Mínima: {media_minima}')
            ax.set_title(disc, fontsize=9)
            ax.set_xlim(0, 10)
            ax.set_xlabel('Nota', fontsize=8)
            ax.set_ylabel('Frequência', fontsize=8)
            ax.legend(fontsize=7)
        for j in range(len(discs_pag), len(axes)):
            axes[j].axis('off')
        _add_header(fig, f"{aluno_nome} — Turma {turma_nome}", data_str)
        plt.tight_layout(rect=[0, 0.03, 1, 0.92])
        pdf.savefig(fig)
        plt.close(fig)


def _comp_boxplot(pdf, df_turma, disciplinas, turma_nome, data_str, media_minima, tema):
    fig = plot_boxplot_disciplinas(df_turma, disciplinas, media_minima, tema=tema, figsize=(8.27, 5))
    fig.set_size_inches(8.27, 11.69)
    _add_header(fig, f"Turma {turma_nome}", data_str)
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    pdf.savefig(fig)
    plt.close(fig)


def _comp_scatter_contextual(pdf, df_turma, aluno_nome, disciplinas, areas, turma_nome, data_str, media_minima, tema):
    import seaborn as sns
    from viz_components import _aplicar_tema
    _aplicar_tema(tema)
    aluno_row = df_turma[df_turma['nome'] == aluno_nome]
    por_pagina = 4
    paginas = (len(disciplinas) + por_pagina - 1) // por_pagina
    for pag in range(paginas):
        discs_pag = disciplinas[pag * por_pagina: (pag + 1) * por_pagina]
        n_rows = (len(discs_pag) + 1) // 2
        fig, axes = plt.subplots(n_rows, 2, figsize=(8.27, 11.69))
        axes = axes.flatten() if len(discs_pag) > 1 else [axes]
        for i, disc in enumerate(discs_pag):
            ax = axes[i]
            x_vals = calcular_media_geral_sem_disciplina(df_turma, disciplinas, disc).values
            y_vals = df_turma[disc].values
            ax.scatter(x_vals, y_vals, color='steelblue', alpha=0.6, s=30, label='Turma')
            if not aluno_row.empty:
                x_a = calcular_media_geral_sem_disciplina(aluno_row, disciplinas, disc).iloc[0]
                y_a = aluno_row[disc].iloc[0]
                if pd.notna(x_a) and pd.notna(y_a):
                    ax.scatter([x_a], [y_a], color='red', s=80, zorder=5, label=aluno_nome)
            ax.axhline(media_minima, color='red', linestyle='--', linewidth=0.8, alpha=0.6)
            ax.axvline(media_minima, color='red', linestyle='--', linewidth=0.8, alpha=0.6)
            ax.plot([0, 10], [0, 10], color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
            ax.set_xlim(-0.2, 10.2)
            ax.set_ylim(-0.2, 10.2)
            ax.set_title(disc, fontsize=9)
            ax.set_xlabel('Média Geral sem disciplina', fontsize=7)
            ax.set_ylabel(f'Nota {disc}', fontsize=7)
            ax.legend(fontsize=7)
        for j in range(len(discs_pag), len(axes)):
            axes[j].axis('off')
        _add_header(fig, f"{aluno_nome} — Turma {turma_nome}", data_str)
        plt.tight_layout(rect=[0, 0.03, 1, 0.92])
        pdf.savefig(fig)
        plt.close(fig)


def _comp_radar(pdf, df_turma, aluno_nome, areas, turma_nome, data_str, tema):
    fig = plot_radar_aluno(df_turma, aluno_nome, areas, modo_eixo='area', tema=tema)
    fig.set_size_inches(8.27, 8.27)
    _add_header(fig, f"{aluno_nome} — Turma {turma_nome}", data_str)
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    pdf.savefig(fig)
    plt.close(fig)


def _comp_kde(pdf, df_turma, disciplinas, turma_nome, data_str, media_minima, tema):
    fig = plot_kde_disciplinas(df_turma, disciplinas, turma_nome, media_minima, tema=tema)
    fig.set_size_inches(8.27, 5.5)
    _add_header(fig, f"Turma {turma_nome}", data_str)
    plt.tight_layout(rect=[0, 0.03, 1, 0.88])
    pdf.savefig(fig)
    plt.close(fig)


def _comp_correlacao(pdf, df_turma, disciplinas, turma_nome, data_str, tema):
    if len(disciplinas) < 2:
        return
    fig = plot_correlacao(df_turma, disciplinas, tema=tema)
    fig.set_size_inches(8.27, 8.27)
    _add_header(fig, f"Turma {turma_nome}", data_str)
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    pdf.savefig(fig)
    plt.close(fig)


def _detectar_sistema_areas(areas):
    chaves = set(areas.keys())
    medio = {'Ciências Humanas', 'Linguagens', 'Ciências da Natureza', 'Matemática'}
    fund  = {'Linguagens e Códigos', 'Ciências da Natureza e Matemática', 'Ciências Humanas'}
    if chaves >= medio:
        return 'medio'
    if chaves >= fund:
        return 'fundamental'
    return 'outro'


def _comp_correlacao_por_grupos(pdf, df_turma, disciplinas, areas, turma_nome, data_str, tema):
    sistema = _detectar_sistema_areas(areas)

    if sistema == 'medio':
        grupos = {
            'Ciências da Natureza + Matemática': (
                areas.get('Ciências da Natureza', []) + areas.get('Matemática', [])
            ),
            'Ciências Humanas + Linguagens': (
                areas.get('Ciências Humanas', []) + areas.get('Linguagens', [])
            ),
        }
        fig, axes = plt.subplots(1, 2, figsize=(8.27, 4.5))
        _add_header(fig, f"Correlação por Grupos — Turma {turma_nome}", data_str)
        import seaborn as sns
        from viz_components import _aplicar_tema
        _aplicar_tema(tema)
        for ax, (titulo_g, cols_g) in zip(axes, grupos.items()):
            cols_v = [c for c in cols_g if c in df_turma.columns]
            if len(cols_v) < 2:
                ax.text(0.5, 0.5, 'Dados insuficientes', ha='center', va='center')
                ax.set_title(titulo_g, fontsize=9)
                continue
            corr = df_turma[cols_v].corr().round(2)
            sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=ax,
                        fmt='.2f', annot_kws={'size': 7})
            ax.set_title(titulo_g, fontsize=9)
        plt.tight_layout(rect=[0, 0.03, 1, 0.90])
        pdf.savefig(fig)
        plt.close(fig)

    else:
        cols_v = [c for c in disciplinas if c in df_turma.columns]
        if len(cols_v) < 2:
            return
        fig = plot_correlacao(df_turma, cols_v,
                              titulo=f'Correlação — Turma {turma_nome}', tema=tema)
        fig.set_size_inches(8.27, 8.27)
        _add_header(fig, f"Turma {turma_nome}", data_str)
        plt.tight_layout(rect=[0, 0.03, 1, 0.92])
        pdf.savefig(fig)
        plt.close(fig)


def _comp_kde_por_area(pdf, df_turma, areas, turma_nome, data_str, media_minima, tema):
    import seaborn as sns
    from viz_components import _aplicar_tema
    _aplicar_tema(tema)

    areas_validas = {
        a: [c for c in cols if c in df_turma.columns]
        for a, cols in areas.items()
    }
    areas_validas = {a: cols for a, cols in areas_validas.items() if len(cols) >= 1}
    if not areas_validas:
        return

    n_areas = len(areas_validas)
    ncols = 2
    nrows = (n_areas + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(8.27, max(3.5 * nrows, 5)))
    axes = np.array(axes).flatten() if n_areas > 1 else [axes]

    for idx, (area, cols) in enumerate(areas_validas.items()):
        ax = axes[idx]
        palette = sns.color_palette('tab10', n_colors=len(cols))
        for i, disc in enumerate(cols):
            dados = df_turma[disc].dropna()
            if len(dados) < 2:
                continue
            sns.kdeplot(dados, ax=ax, color=palette[i], fill=False,
                        linewidth=1.5, label=disc, alpha=0.85)
        ax.axvline(media_minima, color='red', linestyle='--',
                   linewidth=1, alpha=0.7, label=f'Mín {media_minima}')
        ax.set_xlim(0, 10)
        ax.set_title(area, fontsize=9, weight='bold')
        ax.set_xlabel('Nota', fontsize=8)
        ax.set_ylabel('Densidade', fontsize=8)
        ax.legend(fontsize=7)

    for j in range(n_areas, len(axes)):
        axes[j].set_visible(False)

    _add_header(fig, f"Distribuição por Área — Turma {turma_nome}", data_str)
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    pdf.savefig(fig)
    plt.close(fig)


def _comp_scatter_area_aluno(pdf, df_turma, aluno_nome, areas, turma_nome, data_str, media_minima, tema):
    from viz_components import plot_scatter_area_aluno
    fig = plot_scatter_area_aluno(
        df_turma, areas, aluno_nome,
        media_minima=media_minima, reta_ajuste=True, tema=tema,
    )
    fig.set_size_inches(8.27, 11.69)
    _add_header(fig, f"{aluno_nome} — Turma {turma_nome}", data_str)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def _comp_scatter_contextual_turma(pdf, df_turma, disciplinas, turma_nome, data_str, media_minima, tema):
    import seaborn as sns
    from viz_components import _aplicar_tema
    from data_logic import calcular_media_geral_sem_disciplina as cmgs
    _aplicar_tema(tema)

    por_pagina = 4
    paginas = (len(disciplinas) + por_pagina - 1) // por_pagina
    for pag in range(paginas):
        discs_pag = disciplinas[pag * por_pagina: (pag + 1) * por_pagina]
        n_rows = (len(discs_pag) + 1) // 2
        fig, axes = plt.subplots(n_rows, 2, figsize=(8.27, 11.69))
        axes = np.array(axes).flatten() if len(discs_pag) > 1 else [axes]
        for i, disc in enumerate(discs_pag):
            ax = axes[i]
            x_vals = cmgs(df_turma, disciplinas, disc).values
            y_vals = df_turma[disc].values
            ax.scatter(x_vals, y_vals, color='steelblue', alpha=0.6, s=30)
            ax.axhline(media_minima, color='red', linestyle='--', linewidth=0.8, alpha=0.6)
            ax.axvline(media_minima, color='red', linestyle='--', linewidth=0.8, alpha=0.6)
            ax.plot([0, 10], [0, 10], color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
            ax.set_xlim(-0.2, 10.2)
            ax.set_ylim(-0.2, 10.2)
            ax.set_title(disc, fontsize=9)
            ax.set_xlabel('Média Geral sem disciplina', fontsize=7)
            ax.set_ylabel(f'Nota {disc}', fontsize=7)
        for j in range(len(discs_pag), len(axes)):
            axes[j].set_visible(False)
        _add_header(fig, f"Turma {turma_nome}", data_str)
        plt.tight_layout(rect=[0, 0.03, 1, 0.92])
        pdf.savefig(fig)
        plt.close(fig)


def _comp_swarmplot_turma(pdf, df_turma, disciplinas, turma_nome, data_str, media_minima, tema):
    from viz_components import plot_swarmplot
    fig = plot_swarmplot(df_turma, disciplinas, media_minima, hue_col=None, tema=tema)
    fig.set_size_inches(8.27, 5.5)
    _add_header(fig, f"Turma {turma_nome}", data_str)
    plt.tight_layout(rect=[0, 0.03, 1, 0.88])
    pdf.savefig(fig)
    plt.close(fig)


def _comp_swarmplot_aluno(pdf, df_turma, aluno_nome, disciplinas, turma_nome, data_str, media_minima, tema):
    import seaborn as sns
    from viz_components import _aplicar_tema
    _aplicar_tema(tema)

    aluno_row = df_turma[df_turma['nome'] == aluno_nome]
    por_pagina = 6
    paginas = (len(disciplinas) + por_pagina - 1) // por_pagina

    for pag in range(paginas):
        discs_pag = disciplinas[pag * por_pagina: (pag + 1) * por_pagina]
        n_rows = (len(discs_pag) + 1) // 2
        fig, axes = plt.subplots(n_rows, 2, figsize=(8.27, 11.69))
        axes = np.array(axes).flatten() if len(discs_pag) > 1 else [axes]

        for i, disc in enumerate(discs_pag):
            ax = axes[i]
            dados = df_turma[[disc]].copy()
            dados['disciplina'] = disc
            dados.columns = ['nota', 'disciplina']
            sns.swarmplot(data=dados, x='disciplina', y='nota', ax=ax, size=3, alpha=0.7, color='steelblue')

            if not aluno_row.empty:
                nota_a = aluno_row[disc].iloc[0]
                if pd.notna(nota_a):
                    ax.scatter([0], [nota_a], color='red', s=100, zorder=6,
                               edgecolors='white', linewidths=1, label=aluno_nome)

            ax.axhline(media_minima, color='red', linestyle='--', linewidth=0.8, alpha=0.6)
            ax.set_title(disc, fontsize=9)
            ax.set_xlim(-0.5, 0.5)
            ax.set_ylim(-0.3, 10.3)
            ax.set_xlabel('')
            ax.set_ylabel('Nota', fontsize=8)
            if not aluno_row.empty and pd.notna(aluno_row[disc].iloc[0]):
                ax.legend(fontsize=7)
            ax.set_xticks([])

        for j in range(len(discs_pag), len(axes)):
            axes[j].set_visible(False)

        _add_header(fig, f"{aluno_nome} — Turma {turma_nome}", data_str)
        plt.tight_layout(rect=[0, 0.03, 1, 0.92])
        pdf.savefig(fig)
        plt.close(fig)

# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

COMPONENTES_DISPONIVEIS = [
    ('tabela_resumida', 'Tabela Resumida'),
    ('histogramas', 'Histogramas por Disciplina'),
    ('boxplot', 'Boxplot Geral'),
    ('scatter_contextual', 'Scatterplot Contextual'),
    ('scatter_area', 'Scatter por Área'),
    ('swarmplot', 'Swarmplot'),
    ('radar', 'Radar por Áreas'),
    ('kde', 'KDE Comparativo'),
    ('kde_area', 'KDE por Área'),
    ('correlacao', 'Matriz de Correlação'),
    ('correlacao_grupos', 'Correlação por Grupos de Área'),
]

TEMPLATES_ALUNO = {
    'executivo': ['tabela_resumida', 'radar'],
    'padrao':    ['tabela_resumida_com_boxplot', 'radar', 'scatter_area', 'swarmplot', 'kde_area'],
    'completo':  ['tabela_resumida_com_boxplot', 'histogramas', 'scatter_contextual', 'scatter_area',
                  'radar', 'swarmplot', 'kde_area', 'correlacao_grupos'],
}

TEMPLATES_TURMA = {
    'executivo': ['tabela_resumida', 'radar'],
    'padrao':    ['tabela_resumida_com_boxplot', 'radar', 'scatter_contextual', 'swarmplot', 'kde_area'],
    'completo':  ['tabela_resumida_com_boxplot', 'histogramas', 'scatter_contextual', 'swarmplot',
                  'kde_area', 'radar', 'correlacao_grupos'],
}

# ---------------------------------------------------------------------------
# Gerador principal por aluno
# ---------------------------------------------------------------------------

def gerar_relatorio_aluno(
    df_turma, aluno_nome, disciplinas, areas, turma_nome,
    media_minima=MEDIA_MINIMA_PADRAO,
    data=None,
    template='padrao',
    componentes_custom=None,
    tema='darkgrid',
):
    aluno_data = df_turma[df_turma['nome'] == aluno_nome]
    if aluno_data.empty:
        return None
    data_str = data if data else datetime.now().strftime('%d/%m/%Y')

    if template == 'personalizado' and componentes_custom:
        comps = componentes_custom
    else:
        comps = TEMPLATES_ALUNO.get(template, TEMPLATES_ALUNO['padrao'])

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        if 'tabela_resumida_com_boxplot' in comps:
            _comp_tabela_resumida(pdf, df_turma, aluno_nome, disciplinas, turma_nome,
                                  data_str, media_minima, incluir_boxplot=True, tema=tema)
        elif 'tabela_resumida' in comps:
            _comp_tabela_resumida(pdf, df_turma, aluno_nome, disciplinas, turma_nome,
                                  data_str, media_minima, incluir_boxplot=False, tema=tema)
        if 'radar' in comps:
            _comp_radar(pdf, df_turma, aluno_nome, areas, turma_nome, data_str, tema)
        if 'scatter_area' in comps:
            _comp_scatter_area_aluno(pdf, df_turma, aluno_nome, areas, turma_nome,
                                     data_str, media_minima, tema)
        if 'kde_area' in comps:
            _comp_kde_por_area(pdf, df_turma, areas, turma_nome, data_str, media_minima, tema)
        if 'histogramas' in comps:
            _comp_histogramas_v2(pdf, df_turma, aluno_nome, disciplinas, turma_nome,
                                 data_str, media_minima, tema)
        if 'boxplot' in comps:
            _comp_boxplot(pdf, df_turma, disciplinas, turma_nome, data_str, media_minima, tema)
        if 'scatter_contextual' in comps:
            _comp_scatter_contextual(pdf, df_turma, aluno_nome, disciplinas, areas,
                                     turma_nome, data_str, media_minima, tema)
        if 'swarmplot' in comps:
            _comp_swarmplot_aluno(pdf, df_turma, aluno_nome, disciplinas, turma_nome,
                                  data_str, media_minima, tema)
        if 'kde' in comps:
            _comp_kde(pdf, df_turma, disciplinas, turma_nome, data_str, media_minima, tema)
        if 'correlacao_grupos' in comps:
            _comp_correlacao_por_grupos(pdf, df_turma, disciplinas, areas,
                                        turma_nome, data_str, tema)
        if 'correlacao' in comps:
            _comp_correlacao(pdf, df_turma, disciplinas, turma_nome, data_str, tema)

    buf.seek(0)
    return buf

# ---------------------------------------------------------------------------
# Tabela de estatísticas da turma
# ---------------------------------------------------------------------------

def _gerar_tabela_turma(pdf, df_turma, disciplinas, turma_nome, data_str,
                        media_minima, incluir_boxplot=False, tema='darkgrid'):
    import seaborn as sns
    from viz_components import _aplicar_tema
    from matplotlib.gridspec import GridSpec
    _aplicar_tema(tema)

    stats = df_turma[disciplinas].describe().T.round(2)
    cabe_junto = incluir_boxplot and len(disciplinas) <= 12

    if cabe_junto:
        fig = plt.figure(figsize=(8.27, 11.69))
        gs = GridSpec(2, 1, figure=fig, height_ratios=[1, 1.2], hspace=0.4)
        ax_tab = fig.add_subplot(gs[0])
        ax_box = fig.add_subplot(gs[1])

        ax_tab.axis('off')
        table = ax_tab.table(
            cellText=stats.values, colLabels=stats.columns,
            rowLabels=stats.index, loc='center', cellLoc='center',
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        ax_tab.set_title(f'Estatísticas Descritivas — Turma {turma_nome}', fontsize=11, pad=4)

        melted = df_turma[disciplinas].melt(var_name='disciplina', value_name='nota').dropna()
        sns.boxplot(data=melted, x='disciplina', y='nota', palette='viridis', ax=ax_box)
        ax_box.axhline(media_minima, color='red', linestyle='--', linewidth=1,
                       alpha=0.8, label=f'Mínima {media_minima}')
        ax_box.set_title('Distribuição por Disciplina', fontsize=10)
        ax_box.set_xlabel('')
        ax_box.set_ylabel('Nota')
        ax_box.set_xticklabels(ax_box.get_xticklabels(), rotation=35, ha='right', fontsize=7)
        ax_box.legend(fontsize=7)

        _add_header(fig, f"Turma {turma_nome}", data_str)
        plt.tight_layout(rect=[0, 0.03, 1, 0.92])
        pdf.savefig(fig)
        plt.close(fig)
    else:
        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.axis('off')
        table = ax.table(
            cellText=stats.values, colLabels=stats.columns,
            rowLabels=stats.index, loc='center', cellLoc='center',
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        ax.set_title(f'Estatísticas Descritivas — Turma {turma_nome}', fontsize=13)
        _add_header(fig, f"Turma {turma_nome}", data_str)
        plt.tight_layout(rect=[0, 0.03, 1, 0.92])
        pdf.savefig(fig)
        plt.close(fig)
        if incluir_boxplot:
            _comp_boxplot(pdf, df_turma, disciplinas, turma_nome, data_str, media_minima, tema)


# ---------------------------------------------------------------------------
# Gerador por turma
# ---------------------------------------------------------------------------

def gerar_relatorio_turma(
    df_turma, turma_nome, disciplinas, areas,
    media_minima=MEDIA_MINIMA_PADRAO,
    data=None,
    template='padrao',
    componentes_custom=None,
    tema='darkgrid',
):
    data_str = data if data else datetime.now().strftime('%d/%m/%Y')

    if template == 'personalizado' and componentes_custom:
        comps = componentes_custom
    else:
        comps = TEMPLATES_TURMA.get(template, TEMPLATES_TURMA['padrao'])

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        _gerar_tabela_turma(pdf, df_turma, disciplinas, turma_nome, data_str, media_minima,
                            incluir_boxplot=('tabela_resumida_com_boxplot' in comps), tema=tema)

        if 'radar' in comps:
            fig = plot_radar_turma(df_turma, areas, turma_nome, tema=tema)
            fig.set_size_inches(8.27, 8.27)
            _add_header(fig, f"Turma {turma_nome}", data_str)
            plt.tight_layout(rect=[0, 0.03, 1, 0.92])
            pdf.savefig(fig)
            plt.close(fig)

        if 'kde_area' in comps:
            _comp_kde_por_area(pdf, df_turma, areas, turma_nome, data_str, media_minima, tema)

        if 'scatter_contextual' in comps:
            _comp_scatter_contextual_turma(pdf, df_turma, disciplinas, turma_nome, data_str, media_minima, tema)

        if 'swarmplot' in comps:
            _comp_swarmplot_turma(pdf, df_turma, disciplinas, turma_nome, data_str, media_minima, tema)

        if 'histogramas' in comps:
            import seaborn as sns
            from viz_components import _aplicar_tema
            _aplicar_tema(tema)
            por_pagina = 4
            paginas = (len(disciplinas) + por_pagina - 1) // por_pagina
            for pag in range(paginas):
                discs_pag = disciplinas[pag * por_pagina: (pag + 1) * por_pagina]
                n_rows = (len(discs_pag) + 1) // 2
                fig, axes = plt.subplots(n_rows, 2, figsize=(8.27, 11.69))
                axes = np.array(axes).flatten() if len(discs_pag) > 1 else [axes]
                for i, disc in enumerate(discs_pag):
                    ax = axes[i]
                    sns.histplot(df_turma[disc].dropna(), bins=10, kde=True, ax=ax, color='steelblue')
                    ax.axvline(media_minima, color='red', linestyle='--', label=f'Mínima {media_minima}')
                    ax.set_title(disc, fontsize=9)
                    ax.set_xlim(0, 10)
                    ax.set_xlabel('Nota', fontsize=8)
                    ax.set_ylabel('Frequência', fontsize=8)
                    ax.legend(fontsize=7)
                for j in range(len(discs_pag), len(axes)):
                    axes[j].set_visible(False)
                _add_header(fig, f"Turma {turma_nome}", data_str)
                plt.tight_layout(rect=[0, 0.03, 1, 0.92])
                pdf.savefig(fig)
                plt.close(fig)

        if 'boxplot' in comps:
            _comp_boxplot(pdf, df_turma, disciplinas, turma_nome, data_str, media_minima, tema)

        if 'kde' in comps:
            _comp_kde(pdf, df_turma, disciplinas, turma_nome, data_str, media_minima, tema)

        if 'correlacao_grupos' in comps:
            _comp_correlacao_por_grupos(pdf, df_turma, disciplinas, areas,
                                        turma_nome, data_str, tema)

        if 'correlacao' in comps:
            _comp_correlacao(pdf, df_turma, disciplinas, turma_nome, data_str, tema)

    buf.seek(0)
    return buf

# ---------------------------------------------------------------------------
# ZIPs
# ---------------------------------------------------------------------------

def gerar_relatorios_turma(
    df_turma, turma_nome, disciplinas, areas,
    media_minima=MEDIA_MINIMA_PADRAO,
    data=None,
    template='padrao',
    componentes_custom=None,
    tema='darkgrid',
):
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, 'w') as zipf:
        for aluno in df_turma['nome'].unique():
            pdf_buf = gerar_relatorio_aluno(
                df_turma, aluno, disciplinas, areas, turma_nome,
                media_minima, data, template, componentes_custom, tema,
            )
            if pdf_buf:
                zipf.writestr(f"{aluno}.pdf", pdf_buf.getvalue())
    zip_buf.seek(0)
    return zip_buf


def gerar_relatorios_completos(
    df_turma, turma_nome, disciplinas, areas,
    media_minima=MEDIA_MINIMA_PADRAO,
    data=None,
    template='padrao',
    componentes_custom=None,
    tema='darkgrid',
):
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, 'w') as zipf:
        pdf_turma = gerar_relatorio_turma(
            df_turma, turma_nome, disciplinas, areas,
            media_minima, data, template, componentes_custom, tema,
        )
        if pdf_turma:
            zipf.writestr(f"relatorio_turma_{turma_nome}.pdf", pdf_turma.getvalue())
        for aluno in df_turma['nome'].unique():
            pdf_buf = gerar_relatorio_aluno(
                df_turma, aluno, disciplinas, areas, turma_nome,
                media_minima, data, template, componentes_custom, tema,
            )
            if pdf_buf:
                zipf.writestr(f"{aluno}.pdf", pdf_buf.getvalue())
    zip_buf.seek(0)
    return zip_buf
