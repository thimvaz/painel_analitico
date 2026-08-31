"""
Componentes de visualização reutilizáveis.
Usados tanto pelo painel Streamlit quanto pelo gerador de relatórios PDF.
Cada função retorna uma Figure do matplotlib — o chamador decide como exibir ou salvar.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns
from scipy import stats
from data_logic import (
    area_da_disciplina,
    calcular_media_area_sem_disciplina,
    calcular_media_geral_sem_disciplina,
    calcular_media_area_turma,
)

MEDIA_MINIMA_PADRAO = 5.0
MARKERS = ['o', 's', 'X', '^']

# ---------------------------------------------------------------------------
# Utilitário interno
# ---------------------------------------------------------------------------

def _aplicar_tema(tema='darkgrid'):
    sns.set_theme(style=tema)


def _cor_area(area, areas_list):
    palette = sns.color_palette('tab10', n_colors=max(len(areas_list), 1))
    idx = areas_list.index(area) if area in areas_list else 0
    return palette[idx]


def _adicionar_reta_ajuste(ax, x, y, cor='crimson', alpha_ic=0.15):
    mask = ~(np.isnan(x) | np.isnan(y))
    xv, yv = np.array(x)[mask], np.array(y)[mask]
    if len(xv) < 3:
        return None
    slope, intercept, r, pvalue, _ = stats.linregress(xv, yv)
    x_line = np.linspace(xv.min(), xv.max(), 200)
    y_line = slope * x_line + intercept

    n = len(xv)
    x_mean = xv.mean()
    se = np.sqrt(np.sum((yv - (slope * xv + intercept)) ** 2) / (n - 2))
    t_crit = stats.t.ppf(0.975, df=n - 2)
    ci = t_crit * se * np.sqrt(1/n + (x_line - x_mean)**2 / np.sum((xv - x_mean)**2))

    ax.plot(x_line, y_line, color=cor, linewidth=1.8, label='Ajuste linear')
    ax.fill_between(x_line, y_line - ci, y_line + ci, color=cor, alpha=alpha_ic, label='IC 95%')

    sig = "***" if pvalue < 0.001 else "**" if pvalue < 0.01 else "*" if pvalue < 0.05 else "n.s."
    anotacao = f"R²={r**2:.3f}  p={pvalue:.3e} {sig}"
    ax.annotate(anotacao, xy=(0.97, 0.04), xycoords='axes fraction',
                ha='right', va='bottom', fontsize=8,
                bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7))
    return anotacao

# ---------------------------------------------------------------------------
# 1. Scatter: Nota vs Contexto (área-sem ou geral-sem)
# ---------------------------------------------------------------------------

def plot_scatter_contexto(
    df, disciplina, areas, disciplinas,
    modo='area',
    tamanho_ponto='fixo',
    reta_ajuste=True,
    media_minima=MEDIA_MINIMA_PADRAO,
    tema='darkgrid',
    figsize=(7, 5),
):
    _aplicar_tema(tema)

    y_vals = df[disciplina].values
    if modo == 'area':
        x_vals = calcular_media_area_sem_disciplina(df, areas, disciplina).values
        xlabel = f'Média da Área sem {disciplina}'
    else:
        x_vals = calcular_media_geral_sem_disciplina(df, disciplinas, disciplina).values
        xlabel = f'Média Geral sem {disciplina}'

    if tamanho_ponto == 'media_geral':
        s_raw = df['media_geral'].fillna(5).values
    elif tamanho_ponto == 'media_area':
        area = area_da_disciplina(areas, disciplina)
        if area:
            cols = [c for c in areas[area] if c in df.columns]
            s_raw = df[cols].mean(axis=1).fillna(5).values
        else:
            s_raw = np.full(len(df), 5.0)
    else:
        s_raw = np.full(len(df), 5.0)
    sizes = ((s_raw / 10) ** 2) * 300 + 30

    areas_list = list(areas.keys())
    area_aluno = area_da_disciplina(areas, disciplina)
    cores = [_cor_area(area_aluno if area_aluno else '', areas_list) for _ in range(len(df))]

    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(x_vals, y_vals, c=cores, s=sizes, alpha=0.75, edgecolors='white', linewidths=0.5)

    ax.axhline(media_minima, color='red', linestyle='--', linewidth=1, alpha=0.7, label=f'Mínima {media_minima}')
    ax.axvline(media_minima, color='red', linestyle='--', linewidth=1, alpha=0.7)
    ax.plot([0, 10], [0, 10], color='gray', linestyle=':', linewidth=1, alpha=0.5, label='y = x')

    if reta_ajuste:
        _adicionar_reta_ajuste(ax, x_vals, y_vals)

    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(-0.2, 10.2)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(f'Nota em {disciplina}', fontsize=10)
    ax.set_title(f'{disciplina}: nota vs {xlabel}', fontsize=11)
    ax.legend(fontsize=8)

    if tamanho_ponto != 'fixo':
        label_tam = 'Média Geral' if tamanho_ponto == 'media_geral' else 'Média da Área'
        for val, lbl in [(3, '3'), (6, '6'), (9, '9')]:
            s = ((val / 10) ** 2) * 300 + 30
            ax.scatter([], [], c='gray', alpha=0.5, s=s, label=f'{label_tam}: {lbl}')
        ax.legend(fontsize=7, loc='upper left')

    plt.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# 2. Scatter Multi-Disciplina
# ---------------------------------------------------------------------------

def plot_scatter_multi_disciplina(
    df_all,
    disciplinas,
    areas,
    todas_disciplinas,
    modo='geral',
    tamanho_ponto='fixo',
    reta_ajuste=True,
    media_minima=MEDIA_MINIMA_PADRAO,
    tema='darkgrid',
    figsize=(8, 6),
):
    _aplicar_tema(tema)
    disciplinas = disciplinas[:4]
    palette = sns.color_palette('tab10', n_colors=len(disciplinas))

    fig, ax = plt.subplots(figsize=figsize)

    for idx, disc in enumerate(disciplinas):
        cor = palette[idx]
        marker = MARKERS[idx]

        y_vals = df_all[disc].values if disc in df_all.columns else np.full(len(df_all), np.nan)

        if modo == 'area':
            x_vals = calcular_media_area_sem_disciplina(df_all, areas, disc).values
            xlabel = 'Média da Área (sem a disciplina)'
        else:
            x_vals = calcular_media_geral_sem_disciplina(df_all, todas_disciplinas, disc).values
            xlabel = 'Média Geral (sem a disciplina)'

        if tamanho_ponto == 'media_geral':
            s_raw = df_all['media_geral'].fillna(5).values
        else:
            s_raw = np.full(len(df_all), 5.0)
        sizes = ((s_raw / 10) ** 2) * 300 + 30

        mask = ~(np.isnan(x_vals) | np.isnan(y_vals))
        ax.scatter(
            x_vals[mask], y_vals[mask],
            c=[cor], s=sizes[mask],
            marker=marker, alpha=0.75,
            edgecolors='white', linewidths=0.5,
            label=disc,
        )

        if reta_ajuste and mask.sum() >= 3:
            _adicionar_reta_ajuste(ax, x_vals, y_vals, cor=cor)

    ax.axhline(media_minima, color='red', linestyle='--', linewidth=1, alpha=0.6, label=f'Mínima {media_minima}')
    ax.axvline(media_minima, color='red', linestyle='--', linewidth=1, alpha=0.6)
    ax.plot([0, 10], [0, 10], color='gray', linestyle=':', linewidth=1, alpha=0.5)
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(-0.2, 10.2)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel('Nota na Disciplina', fontsize=10)
    ax.set_title('Comparação multi-disciplina', fontsize=11)
    ax.legend(fontsize=9, title='Disciplina')
    plt.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# 3. Radar por Turma
# ---------------------------------------------------------------------------

def plot_radar_turma(df, areas, turma_nome, tema='darkgrid', figsize=(6, 6)):
    _aplicar_tema(tema)

    medias = calcular_media_area_turma(df, areas)
    categorias = list(medias.keys())
    valores = [medias[a] for a in categorias]

    if not categorias:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, 'Sem dados de área', ha='center', va='center')
        return fig

    N = len(categorias)
    angulos = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angulos += angulos[:1]
    valores_plot = valores + valores[:1]

    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angulos[:-1])
    ax.set_xticklabels(categorias, fontsize=9)
    ax.set_ylim(0, 10)
    ax.set_yticks([2, 4, 6, 8, 10])
    ax.set_yticklabels(['2', '4', '6', '8', '10'], fontsize=7)

    cor = sns.color_palette('tab10')[0]
    ax.plot(angulos, valores_plot, color=cor, linewidth=2)
    ax.fill(angulos, valores_plot, color=cor, alpha=0.25)

    mm = MEDIA_MINIMA_PADRAO
    ax.plot(angulos, [mm] * len(angulos), color='red', linestyle='--',
            linewidth=1, alpha=0.7, label=f'Mínima {mm}')

    ax.set_title(f'Radar — Turma {turma_nome}', fontsize=12, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=8)
    plt.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# 4. Radar por Aluno
# ---------------------------------------------------------------------------

def plot_radar_aluno(
    df_turma, aluno_nome, areas,
    modo_eixo='area',
    disciplinas_sel=None,
    tema='darkgrid',
    figsize=(6, 6),
):
    _aplicar_tema(tema)

    aluno_row = df_turma[df_turma['nome'] == aluno_nome]
    if aluno_row.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, f'Aluno "{aluno_nome}" não encontrado', ha='center', va='center')
        return fig

    if modo_eixo == 'area':
        categorias = []
        valores_aluno = []
        valores_media = []
        for area, cols in areas.items():
            cols_v = [c for c in cols if c in df_turma.columns]
            if not cols_v:
                continue
            categorias.append(area)
            valores_aluno.append(float(aluno_row[cols_v].mean(axis=1).iloc[0]))
            valores_media.append(float(df_turma[cols_v].mean(axis=1).mean()))
    else:
        disciplinas_sel = disciplinas_sel or []
        categorias = [d for d in disciplinas_sel if d in df_turma.columns]
        if not categorias:
            fig, ax = plt.subplots(figsize=figsize)
            ax.text(0.5, 0.5, 'Nenhuma disciplina selecionada', ha='center', va='center')
            return fig
        valores_aluno = [float(aluno_row[d].iloc[0]) if pd.notna(aluno_row[d].iloc[0]) else 0 for d in categorias]
        valores_media = [float(df_turma[d].mean()) for d in categorias]

    if not categorias:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, 'Sem dados suficientes', ha='center', va='center')
        return fig

    N = len(categorias)
    angulos = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angulos += angulos[:1]
    v_aluno = valores_aluno + valores_aluno[:1]
    v_media = valores_media + valores_media[:1]

    palette = sns.color_palette('tab10')
    cor_aluno = palette[0]
    cor_media = palette[1]

    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angulos[:-1])
    ax.set_xticklabels(categorias, fontsize=8 if modo_eixo == 'area' else 7)
    ax.set_ylim(0, 10)
    ax.set_yticks([2, 4, 6, 8, 10])
    ax.set_yticklabels(['2', '4', '6', '8', '10'], fontsize=7)

    ax.plot(angulos, v_aluno, color=cor_aluno, linewidth=2, label=aluno_nome)
    ax.fill(angulos, v_aluno, color=cor_aluno, alpha=0.2)

    ax.plot(angulos, v_media, color=cor_media, linewidth=1.5,
            linestyle='--', label='Média da Turma')
    ax.fill(angulos, v_media, color=cor_media, alpha=0.1)

    mm = MEDIA_MINIMA_PADRAO
    ax.plot(angulos, [mm] * len(angulos), color='red', linestyle=':',
            linewidth=1, alpha=0.7, label=f'Mínima {mm}')

    ax.set_title(f'Radar — {aluno_nome}', fontsize=12, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=8)
    plt.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# 5. KDE: Várias Disciplinas — Mesma Turma (Cenário 1)
# ---------------------------------------------------------------------------

def plot_kde_disciplinas(
    df, disciplinas, turma_nome,
    media_minima=MEDIA_MINIMA_PADRAO,
    alpha=0.7,
    tema='darkgrid',
    figsize=(8, 5),
):
    _aplicar_tema(tema)
    disciplinas = disciplinas[:8]
    palette = sns.color_palette('tab10', n_colors=len(disciplinas))

    fig, ax = plt.subplots(figsize=figsize)
    for i, disc in enumerate(disciplinas):
        dados = df[disc].dropna()
        if len(dados) < 2:
            continue
        sns.kdeplot(dados, ax=ax, color=palette[i], alpha=alpha,
                    fill=False, label=disc, linewidth=1.5)

    ax.axvline(media_minima, color='red', linestyle='--', linewidth=1.5,
               alpha=0.8, label=f'Mínima {media_minima}')
    ax.set_xlim(0, 10)
    ax.set_xlabel('Nota', fontsize=10)
    ax.set_ylabel('Densidade', fontsize=10)
    ax.set_title(f'Distribuição por Disciplina — {turma_nome}', fontsize=11)
    ax.legend(fontsize=8, title='Disciplina')
    plt.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# 6. KDE: Mesma Disciplina/Média — Várias Turmas (Cenários 2)
# ---------------------------------------------------------------------------

def plot_kde_turmas(
    turmas_dict, turmas_selecionadas,
    modo='disciplina',
    alvo=None,
    media_minima=MEDIA_MINIMA_PADRAO,
    alpha=0.7,
    tema='darkgrid',
    figsize=(8, 5),
):
    _aplicar_tema(tema)
    turmas_selecionadas = turmas_selecionadas[:8]
    palette = sns.color_palette('tab10', n_colors=len(turmas_selecionadas))

    fig, ax = plt.subplots(figsize=figsize)
    for i, turma in enumerate(turmas_selecionadas):
        info = turmas_dict.get(turma)
        if info is None:
            continue
        df = info['df']

        if modo == 'disciplina':
            if alvo not in df.columns:
                continue
            dados = df[alvo].dropna()
            xlabel = f'Nota em {alvo}'
            titulo = f'Distribuição de {alvo} por Turma'
        else:  # media_geral
            dados = df['media_geral'].dropna()
            xlabel = 'Média Geral'
            titulo = 'Distribuição da Média Geral por Turma'

        if len(dados) < 2:
            continue
        sns.kdeplot(dados, ax=ax, color=palette[i], alpha=alpha,
                    fill=False, label=turma, linewidth=1.5)

    ax.axvline(media_minima, color='red', linestyle='--', linewidth=1.5,
               alpha=0.8, label=f'Mínima {media_minima}')
    ax.set_xlim(0, 10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel('Densidade', fontsize=10)
    ax.set_title(titulo, fontsize=11)
    ax.legend(fontsize=8, title='Turma')
    plt.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# 7. Histograma com linha do aluno
# ---------------------------------------------------------------------------

def plot_histograma_aluno(
    df_turma, aluno_nome, disciplina,
    media_minima=MEDIA_MINIMA_PADRAO,
    tema='darkgrid',
    figsize=(5, 3.5),
):
    _aplicar_tema(tema)
    aluno_row = df_turma[df_turma['nome'] == aluno_nome]
    fig, ax = plt.subplots(figsize=figsize)
    dados = df_turma[disciplina].dropna()
    sns.histplot(dados, bins=10, kde=True, ax=ax, color='steelblue')
    if not aluno_row.empty:
        nota = aluno_row[disciplina].iloc[0]
        if pd.notna(nota):
            ax.axvline(nota, color='red', linestyle='--', linewidth=2,
                       label=f'{aluno_nome}: {nota:.2f}')
    ax.axvline(media_minima, color='orange', linestyle=':', linewidth=1.5,
               label=f'Mínima: {media_minima}')
    ax.set_title(disciplina, fontsize=10)
    ax.set_xlim(0, 10)
    ax.set_xlabel('Nota')
    ax.set_ylabel('Frequência')
    ax.legend(fontsize=7)
    plt.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# 8. Boxplot geral
# ---------------------------------------------------------------------------

def plot_boxplot_disciplinas(
    df, disciplinas,
    media_minima=MEDIA_MINIMA_PADRAO,
    hue_col=None,
    tema='darkgrid',
    figsize=(10, 5),
):
    _aplicar_tema(tema)
    fig, ax = plt.subplots(figsize=figsize)
    melted = df[disciplinas + ([hue_col] if hue_col and hue_col in df.columns else [])].melt(
        id_vars=[hue_col] if hue_col and hue_col in df.columns else [],
        value_vars=disciplinas,
        var_name='disciplina',
        value_name='nota',
    ).dropna(subset=['nota'])
    sns.boxplot(data=melted, x='disciplina', y='nota',
                hue=hue_col if hue_col else None,
                palette='viridis', ax=ax)
    ax.axhline(media_minima, color='red', linestyle='--', linewidth=1.2,
               alpha=0.8, label=f'Mínima {media_minima}')
    ax.set_title('Distribuição de Notas por Disciplina', fontsize=11)
    ax.set_xlabel('Disciplina')
    ax.set_ylabel('Nota')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
    ax.legend(fontsize=8)
    plt.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# 9. Heatmap de correlação
# ---------------------------------------------------------------------------

def plot_correlacao(
    df, disciplinas,
    titulo='Matriz de Correlação',
    tema='darkgrid',
    figsize=(8, 6),
):
    _aplicar_tema(tema)
    cols_v = [c for c in disciplinas if c in df.columns]
    if len(cols_v) < 2:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, 'Disciplinas insuficientes', ha='center', va='center')
        return fig
    corr = df[cols_v].corr().round(2)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=ax,
                fmt='.2f', annot_kws={'size': 8})
    ax.set_title(titulo, fontsize=11)
    plt.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# 10. Scatter por Área — turma inteira com aluno em destaque
# ---------------------------------------------------------------------------

def plot_scatter_area_aluno(
    df_turma, areas, aluno_nome,
    media_minima=MEDIA_MINIMA_PADRAO,
    reta_ajuste=True,
    tema='darkgrid',
):
    _aplicar_tema(tema)

    areas_validas = {
        area: [c for c in cols if c in df_turma.columns]
        for area, cols in areas.items()
    }
    areas_validas = {a: cols for a, cols in areas_validas.items() if cols}

    n_areas = len(areas_validas)
    if n_areas == 0:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, 'Sem áreas disponíveis', ha='center', va='center')
        return fig

    ncols = min(2, n_areas)
    nrows = (n_areas + ncols - 1) // ncols
    palette = sns.color_palette('tab10', n_colors=n_areas)
    x_all = df_turma['media_geral'].values

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows))
    axes = np.array(axes).flatten() if n_areas > 1 else [axes]

    aluno_row = df_turma[df_turma['nome'] == aluno_nome]

    for idx, (area, cols) in enumerate(areas_validas.items()):
        ax = axes[idx]
        cor = palette[idx]
        y_all = df_turma[cols].mean(axis=1, skipna=True).values

        mask = ~(np.isnan(x_all) | np.isnan(y_all))
        ax.scatter(x_all[mask], y_all[mask], color=cor, alpha=0.55,
                   s=40, edgecolors='white', linewidths=0.4, label='Turma')

        if reta_ajuste and mask.sum() >= 3:
            xv, yv = x_all[mask], y_all[mask]
            slope, intercept, r, pvalue, _ = stats.linregress(xv, yv)
            x_line = np.linspace(xv.min(), xv.max(), 200)
            ax.plot(x_line, slope * x_line + intercept,
                    color='dimgray', linewidth=1.4, linestyle='--')
            sig = "***" if pvalue < 0.001 else "**" if pvalue < 0.01 else "*" if pvalue < 0.05 else "n.s."
            ax.annotate(f"R²={r**2:.3f} {sig}", xy=(0.97, 0.04),
                        xycoords='axes fraction', ha='right', va='bottom', fontsize=7,
                        bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))

        if not aluno_row.empty:
            x_a = aluno_row['media_geral'].iloc[0]
            y_a = aluno_row[cols].mean(axis=1, skipna=True).iloc[0]
            if pd.notna(x_a) and pd.notna(y_a):
                ax.scatter([x_a], [y_a], color='red', s=120, zorder=6,
                           edgecolors='white', linewidths=1, label=aluno_nome)
                ax.annotate(aluno_nome, xy=(x_a, y_a),
                            xytext=(4, 4), textcoords='offset points',
                            fontsize=7, color='red')

        ax.axhline(media_minima, color='red', linestyle=':', linewidth=0.9, alpha=0.6)
        ax.axvline(media_minima, color='red', linestyle=':', linewidth=0.9, alpha=0.6)
        ax.set_xlim(-0.3, 10.3)
        ax.set_ylim(-0.3, 10.3)
        ax.set_title(area, fontsize=10, weight='bold')
        ax.set_xlabel('Média Geral', fontsize=8)
        ax.set_ylabel(f'Média — {area}', fontsize=8)
        ax.legend(fontsize=7)

    for j in range(n_areas, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f'Média por Área vs Média Geral — {aluno_nome}', fontsize=12, y=1.01)
    plt.tight_layout()
    return fig
    
# ---------------------------------------------------------------------------
# Swarmplot (usado apenas em relatórios PDF)
# ---------------------------------------------------------------------------

def plot_swarmplot(
    df, disciplinas,
    media_minima=MEDIA_MINIMA_PADRAO,
    hue_col=None,
    tema='darkgrid',
    figsize=(10, 5),
):
    """
    Swarmplot puro com todas as disciplinas selecionadas no eixo X.
    Opcional: colorir por turma via hue_col.
    """
    _aplicar_tema(tema)
    cols_meta = [hue_col] if hue_col and hue_col in df.columns else []
    cols_validas = [c for c in disciplinas if c in df.columns]
    melted = df[cols_validas + cols_meta].melt(
        id_vars=cols_meta,
        value_vars=cols_validas,
        var_name='disciplina',
        value_name='nota',
    ).dropna(subset=['nota'])

    fig, ax = plt.subplots(figsize=figsize)
    sns.swarmplot(
        data=melted, x='disciplina', y='nota',
        hue=hue_col if hue_col else None,
        palette='tab10', ax=ax,
        size=3, alpha=0.8,
        warn_thresh=0.5,
    )
    ax.axhline(media_minima, color='red', linestyle='--', linewidth=1.2,
               alpha=0.8, label=f'Mínima {media_minima}')
    ax.set_title('Distribuição de Notas por Disciplina (Swarmplot)', fontsize=11)
    ax.set_xlabel('Disciplina')
    ax.set_ylabel('Nota')
    ax.set_ylim(-0.3, 10.3)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
    ax.legend(fontsize=8)
    plt.tight_layout()
    return fig    
