"""
Lógica de dados para o dashboard de análise de notas.
Suporte a múltiplas turmas, áreas, e geração de tabelas para visualização.
"""
import pandas as pd
import numpy as np

COLS_META = ["n", "nome", "turma"]

AREAS_FUNDAMENTAL = {
    "Linguagens e Códigos": ["ART", "EL", "L. ING.", "LEIEINT", "PT"],
    "Ciências da Natureza": ["CIE", "CFB-CA", "CFB-CB", "CFB-CC"],
    "Matemática": ["MatPrinc"],
    "Ciências Humanas": ["GEO", "HIS"],
}

AREAS_MEDIO = {
    "Ciências Humanas": ["FIL", "GEO", "HIS", "SOC"],
    "Linguagens": ["AL", "ART", "L. ING.", "LIT."],
    "Ciências da Natureza": ["B-A", "B-B", "F-A", "F-B", "Q-A", "Q-B"],
    "Matemática": ["M-A", "M-B"],
}

MEDIA_MINIMA_PADRAO = 5.0

# ---------------------------------------------------------------------------
# Mapeamento dinâmico de áreas
# ---------------------------------------------------------------------------

def mapear_areas_dinamicamente(colunas_disciplina, areas_ref):
    """
    Mapeia as colunas de disciplinas para as áreas com base em detecção automática.
    Procura por padrões conhecidos (ex: CFB-*, CIE, PT) e agrupa inteligentemente.
    """
    set_cols = set(colunas_disciplina)
    resultado = {}

    for area, cols_esperadas in areas_ref.items():
        discs_encontradas = [c for c in cols_esperadas if c in set_cols]

        if area == "Ciências da Natureza" and not discs_encontradas:
            cfb_discs = sorted([c for c in set_cols if c.startswith("CFB-")])
            if cfb_discs:
                discs_encontradas = cfb_discs

        if discs_encontradas:
            resultado[area] = discs_encontradas

    return resultado

# ---------------------------------------------------------------------------
# Detecção e carregamento
# ---------------------------------------------------------------------------

def detectar_sistema(colunas_disciplina):
    set_cols = set(colunas_disciplina)
    disc_fund = {d for cols in AREAS_FUNDAMENTAL.values() for d in cols}
    disc_medio = {d for cols in AREAS_MEDIO.values() for d in cols}
    score_fund = len(set_cols & disc_fund)
    score_medio = len(set_cols & disc_medio)
    if score_fund == 0 and score_medio == 0:
        return "desconhecido"
    return "fundamental" if score_fund >= score_medio else "medio"


def carregar_turma(conteudo, nome_arquivo, nome_turma, areas):
    if nome_arquivo.lower().endswith('.csv'):
        df = pd.read_csv(conteudo, encoding='utf-8-sig')
    else:
        df = pd.read_excel(conteudo)
    disciplinas = [c for c in df.columns if c not in ("n", "nome")]
    for col in disciplinas:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=disciplinas, how='all')
    disciplinas = [c for c in disciplinas if c in df.columns and not df[c].isna().all()]

    areas_efetivas = mapear_areas_dinamicamente(disciplinas, areas)

    df['media_geral'] = df[disciplinas].mean(axis=1, skipna=True).round(2)
    df['turma'] = nome_turma
    return {
        'turma': nome_turma,
        'df': df,
        'disciplinas': disciplinas,
        'areas': areas_efetivas,
    }

# ---------------------------------------------------------------------------
# Utilitários de área
# ---------------------------------------------------------------------------

def area_da_disciplina(areas, disciplina):
    for area, cols in areas.items():
        if disciplina in cols:
            return area
    return None


def disciplinas_da_area(areas, area):
    return areas.get(area, [])


def listar_areas_com_disciplinas(turmas_dict, turmas_selecionadas):
    areas_por_turma = [
        st_info['areas']
        for nome, st_info in turmas_dict.items()
        if nome in turmas_selecionadas
    ]
    if not areas_por_turma:
        return {}
    todas_areas = set(k for a in areas_por_turma for k in a.keys())
    resultado = {}
    for area in todas_areas:
        discs = sorted(set(
            d
            for a in areas_por_turma
            for d in a.get(area, [])
        ))
        if discs:
            resultado[area] = discs
    return resultado

# ---------------------------------------------------------------------------
# Leave-one-out: médias contextuais
# ---------------------------------------------------------------------------

def calcular_media_area_sem_disciplina(df, areas, disciplina):
    area = area_da_disciplina(areas, disciplina)
    if area is None:
        return pd.Series([np.nan] * len(df), index=df.index)
    cols_area = [c for c in areas[area] if c in df.columns and c != disciplina]
    if not cols_area:
        return pd.Series([np.nan] * len(df), index=df.index)
    return df[cols_area].mean(axis=1, skipna=True).round(4)


def calcular_media_geral_sem_disciplina(df, disciplinas, disciplina):
    outras = [c for c in disciplinas if c != disciplina and c in df.columns]
    if not outras:
        return pd.Series([np.nan] * len(df), index=df.index)
    return df[outras].mean(axis=1, skipna=True).round(4)


def calcular_medias_contextuais(df, disciplinas, areas):
    resultado = {}
    for disc in disciplinas:
        resultado[disc] = {
            'media_area_sem': calcular_media_area_sem_disciplina(df, areas, disc),
            'media_geral_sem': calcular_media_geral_sem_disciplina(df, disciplinas, disc),
            'area': area_da_disciplina(areas, disc),
        }
    return resultado


def calcular_media_por_area(df, areas):
    resultado = {}
    for area, cols in areas.items():
        cols_validas = [c for c in cols if c in df.columns]
        if cols_validas:
            resultado[area] = df[cols_validas].mean(axis=1, skipna=True).round(2)
    return pd.DataFrame(resultado, index=df.index)


def calcular_media_area_turma(df, areas):
    resultado = {}
    for area, cols in areas.items():
        cols_validas = [c for c in cols if c in df.columns]
        if cols_validas:
            # Média das médias por aluno (mais justa quando número de disciplinas por área varia)
            media_alunos = df[cols_validas].mean(axis=1, skipna=True)
            resultado[area] = float(media_alunos.mean())
    return resultado

# ---------------------------------------------------------------------------
# Tabelas e agregações
# ---------------------------------------------------------------------------

def montar_tabela_foco(turmas, turmas_selecionadas, disciplina_foco, media_minima=MEDIA_MINIMA_PADRAO):
    linhas = []
    for nome_turma in turmas_selecionadas:
        info = turmas.get(nome_turma)
        if info is None or disciplina_foco not in info['disciplinas']:
            continue
        df = info['df']
        areas = info['areas']
        area = area_da_disciplina(areas, disciplina_foco)
        if area is not None:
            cols_area_com = areas[area]
            cols_area_sem = [c for c in cols_area_com if c != disciplina_foco]
        else:
            cols_area_com = [disciplina_foco]
            cols_area_sem = []
        media_area_com = df[cols_area_com].mean(axis=1, skipna=True)
        media_area_sem = (
            df[cols_area_sem].mean(axis=1, skipna=True)
            if cols_area_sem
            else pd.Series([pd.NA] * len(df), index=df.index)
        )
        nota_foco = df[disciplina_foco]
        percentil = nota_foco.rank(pct=True, na_option='keep') * 100
        bloco = pd.DataFrame({
            'turma': nome_turma,
            'nome': df['nome'],
            'nota_foco': nota_foco.round(2),
            'media_geral': df['media_geral'].round(2),
            'area': area if area else '(sem área)',
            'media_area_com': media_area_com.round(2),
            'media_area_sem': media_area_sem.round(2) if cols_area_sem else pd.NA,
            'percentil_na_turma': percentil.round(1),
        })
        linhas.append(bloco)
    if not linhas:
        return pd.DataFrame()
    tabela = pd.concat(linhas, ignore_index=True)
    tabela['abaixo_media_minima'] = tabela['nota_foco'] < media_minima
    return tabela


def preparar_dados_turmas(turmas_dict, turmas_selecionadas):
    dfs = [info['df'] for nome, info in turmas_dict.items() if nome in turmas_selecionadas]
    if not dfs:
        return pd.DataFrame()
    df_all = pd.concat(dfs, ignore_index=True)
    return df_all


def preparar_dados_area(turmas_dict, turmas_selecionadas, area):
    linhas = []
    for nome_turma in turmas_selecionadas:
        info = turmas_dict.get(nome_turma)
        if info is None:
            continue
        cols_area = info['areas'].get(area, [])
        cols_validas = [c for c in cols_area if c in info['df'].columns]
        if not cols_validas:
            continue
        sub = info['df'][['nome', 'turma'] + cols_validas].copy()
        linhas.append(sub)
    if not linhas:
        return pd.DataFrame()
    return pd.concat(linhas, ignore_index=True)
