"""
build_length.py: Robustness of transfer utility to trace length (App. D, "Robustness to Length"), over 12 teachers x
3 datasets with FOTU averaged over the two students. Computes Spearman of FOTU with length-residualized FOTU, partial
Spearman correlations among FOTU, accuracy and length, and token-mass vs sentence-step segmentation on GPQA.
Writes CSVs to $OUT/results/length/ and $OUT/tex/robust_len_*.tex.
"""

import logging
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from analysis.scripts import common as C
from analysis.scripts.build_robustness_tables import DS, HDR, rho_cell, stars

logger = logging.getLogger(__name__)
OUT = os.path.join(C.RESULTS, 'length')
TEX = C.TEX
TOKEN_PREFIX = os.path.join(C.ROOT, 'appendix', 'token_prefix')   # token-vs-step FOTU per student (analysis/lib/supplementary_runs.py)


def resid(y, x):
    """OLS residual of y on [1, x]."""
    X = np.column_stack([np.ones(len(x)), x])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def partial_spearman(a, b, c, n_perm=C.N_PERM, seed=C.SEED):
    """Partial Spearman rho(a, b | c) = Pearson of rank residuals; permutation p (permute a's residual)."""
    ra, rb = resid(rankdata(a), rankdata(c)), resid(rankdata(b), rankdata(c))
    r = float(np.corrcoef(ra, rb)[0, 1])
    rng = np.random.default_rng(seed)
    P = rng.permuted(np.tile(ra, (n_perm, 1)), axis=1)
    Pz = (P - P.mean(1, keepdims=True)) / P.std(1, keepdims=True)
    rbz = (rb - rb.mean()) / rb.std()
    null = (Pz * rbz).mean(1)
    return r, float((np.abs(null) >= abs(r) - 1e-12).mean())


def cell_table() -> pd.DataFrame:
    """36 (dataset, teacher) cells: student-averaged FOTU, accuracy and token length; FOTU is checked against the metrics file."""
    tf = pd.read_csv(os.path.join(C.RESULTS, 'leakage', 'teacher_fotus_canonical.csv'))
    f = tf.groupby(['dataset', 'teacher']).fotu.mean().rename('fotu').reset_index().rename(columns={'teacher': 'model'})
    paper = pd.read_csv(os.path.join(C.ROOT, 'scores', 'main', 'tables', 'dataset_model_metrics.csv'))
    cf = pd.read_csv(os.path.join(C.ROOT, 'scores', 'recomputed_cache', 'tables', 'dataset_model_metrics.csv'))
    key = lambda s: s.str.lower().str.replace(r'^(deepseek-ai|openai|qwen|google|mistralai|nvidia|moonshotai)_', '', regex=True)
    for x in (f, paper, cf):
        x['k'] = key(x.model)
    d = f.merge(paper[['dataset', 'k', 'accuracy', 'eff_token_length']], on=['dataset', 'k'])
    d = d.merge(cf[['dataset', 'k', 'pu_avg_correctness']].rename(columns={'pu_avg_correctness': 'fotu_recomputed_cache'}),
                on=['dataset', 'k'], how='left').drop(columns='k')
    assert len(d) == 36, len(d)
    gap = (d.fotu - d.fotu_recomputed_cache).abs().max()
    logger.info(f"validation: all 36 cells vs the recomputed cache (no Phi-3.5-mini rows), max |dFOTU| = {gap:.2e}")
    assert gap < 1e-6, gap
    return d


def main():
    C.setup_logging('build_length')
    os.makedirs(OUT, exist_ok=True)
    d = cell_table()
    d.to_csv(os.path.join(OUT, 'cells.csv'), index=False)

    # 1. residualized ranking
    res = []
    for scope, g in [('pooled', d)] + [(ds, d[d.dataset == ds]) for ds, _ in DS]:
        for kind in ('raw', 'rank'):
            if kind == 'raw':
                r = resid(g.fotu.values, g.eff_token_length.values)
            else:
                r = resid(rankdata(g.fotu), rankdata(g.eff_token_length))
            rho, p = C.perm_spearman(g.fotu.values, r)
            res.append(dict(scope=scope, ols=kind, n=len(g), rho_fotu_vs_resid=rho, perm_p=p))
        rl, pl = C.perm_spearman(g.fotu.values, g.eff_token_length.values)
        res.append(dict(scope=scope, ols='raw_fotu_vs_length', n=len(g), rho_fotu_vs_resid=rl, perm_p=pl))
    res = pd.DataFrame(res)
    res.to_csv(os.path.join(OUT, 'residualized_ranking.csv'), index=False)

    # 2. partial correlations (n=36)
    F, A, L = d.fotu.values, d.accuracy.values, d.eff_token_length.values
    pc = []
    for lab, a, b, c, cl in [('FOTU ~ Accuracy', F, A, L, 'Length'), ('FOTU ~ Length', F, L, A, 'Accuracy'),
                             ('Accuracy ~ Length', A, L, F, 'FOTU')]:
        raw, praw = C.perm_spearman(a, b)
        part, ppart = partial_spearman(a, b, c)
        pc.append(dict(pair=lab, control=cl, rho_raw=raw, p_raw=praw, rho_partial=part, p_partial=ppart))
    pc = pd.DataFrame(pc)
    pc.to_csv(os.path.join(OUT, 'partial_correlations.csv'), index=False)

    # 3. token vs step segmentation (GPQA)
    tp = pd.read_csv(os.path.join(TOKEN_PREFIX, 'token_vs_step_Phi-3-mini-128k-instruct.csv'))
    tl = pd.read_csv(os.path.join(TOKEN_PREFIX, 'token_vs_step_Llama-3.2-1B-Instruct.csv'))
    seg = []
    for lab, t in [('Phi-3-Mini', tp), ('Llama-3.2-1B', tl)]:
        r, p = C.perm_spearman(t.token_fotu, t.step_fotu)
        seg.append(dict(comparison=f'{lab}: token vs step FOTU', rho=r, perm_p=p))
    m = tp.merge(tl, on='teacher', suffixes=('_phi', '_llama'))
    r, p = C.perm_spearman(m.token_fotu_phi, m.token_fotu_llama)
    seg.append(dict(comparison='Phi vs Llama, token FOTU', rho=r, perm_p=p))
    seg = pd.DataFrame(seg)
    seg.to_csv(os.path.join(OUT, 'segmentation.csv'), index=False)

    # LaTeX
    def row(scope, kind):
        x = res[(res.scope == scope) & (res.ols == kind)].iloc[0]
        return rho_cell(x.rho_fotu_vs_resid, x.perm_p)
    cols = [ds for ds, _ in DS] + ['pooled']
    t1 = ("\\begin{table}[H]\n\\centering\n\\caption{Generated caption. Spearman $\\rho$ between teacher FOTU and "
          "length-residualized FOTU (residual of an OLS fit of FOTU on mean trace token length), per dataset ($n=12$ teachers) "
          "and pooled over (dataset, teacher) cells ($n=36$); first row: raw FOTU vs.\\ length for reference. Two-sided "
          "permutation test, $10^5$ shuffles; $^{*}p<.05$, $^{**}p<.01$, $^{***}p<.001$.}\n\\label{tab:robust_len_resid}\n"
          "\\begin{footnotesize}\n\\begin{tabular}{lcccc}\n\\toprule\n & MATH & GPQA & LSAT & Pooled ($n=36$) \\\\\n\\midrule\n"
          "$\\rho$(FOTU, length) & " + " & ".join(row(c, 'raw_fotu_vs_length') for c in cols) + " \\\\\n"
          "$\\rho$(FOTU, FOTU$\\mid$length), value OLS & " + " & ".join(row(c, 'raw') for c in cols) + " \\\\\n"
          "$\\rho$(FOTU, FOTU$\\mid$length), rank OLS & " + " & ".join(row(c, 'rank') for c in cols) + " \\\\\n"
          "\\bottomrule\n\\end{tabular}\n\\end{footnotesize}\n\\end{table}\n")
    t2 = ("\\begin{table}[H]\n\\centering\n\\caption{Generated caption. Raw and partial Spearman correlations over "
          "(dataset, teacher) cells ($n=36$); partial = Pearson correlation of rank residuals after regressing both ranks on "
          "the control's rank. Two-sided permutation test, $10^5$ shuffles.}\n\\label{tab:robust_len_partial}\n"
          "\\begin{footnotesize}\n\\begin{tabular}{llcc}\n\\toprule\nPair & Control & Raw $\\rho$ & Partial $\\rho$ \\\\\n\\midrule\n"
          + "\n".join(f"{x.pair} & {x.control} & {rho_cell(x.rho_raw, x.p_raw)} & {rho_cell(x.rho_partial, x.p_partial)} \\\\"
                      for x in pc.itertuples())
          + "\n\\bottomrule\n\\end{tabular}\n\\end{footnotesize}\n\\end{table}\n")
    t3 = ("\\begin{table}[H]\n\\centering\n\\caption{Generated caption. GPQA (448 problems, 12 teachers): FOTU with "
          "prefixes cut at token-mass percentiles vs.\\ sentence-step percentiles. Two-sided permutation test, $10^5$ shuffles.}\n"
          "\\label{tab:robust_len_segment}\n\\begin{footnotesize}\n\\begin{tabular}{lc}\n\\toprule\nComparison & $\\rho$ \\\\\n\\midrule\n"
          + "\n".join(f"{x.comparison} & {rho_cell(x.rho, x.perm_p)} \\\\" for x in seg.itertuples())
          + "\n\\bottomrule\n\\end{tabular}\n\\end{footnotesize}\n\\end{table}\n")
    for name, body, src in [('robust_len_resid.tex', t1, 'length/residualized_ranking.csv'),
                            ('robust_len_partial.tex', t2, 'length/partial_correlations.csv'),
                            ('robust_len_segment.tex', t3, '$DATA/appendix/token_prefix/token_vs_step_*.csv')]:
        path = os.path.join(TEX, name)
        hdr = HDR.replace('build_robustness_tables.py', 'build_length.py').format(src=src)
        tex = C.keep_caption(path, hdr + body)   # reuse an existing final caption if there is one
        open(path, 'w').write(tex)
    pd.set_option('display.width', 200)
    logger.info("\n%s\n%s\n%s", res.round(3).to_string(index=False), pc.round(3).to_string(index=False), seg.round(3).to_string(index=False))
    logger.info("Done.")


if __name__ == '__main__':
    main()
