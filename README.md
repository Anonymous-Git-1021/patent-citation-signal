# Replication code: What does a patent citation signal?

Code and audit labels for a study of how patent citations to industry-coauthored
papers should be read. The analysis separates three parts of the patent-citation
premium:

1. **Participant composition**: stable differences between researchers (author fixed effects).
2. **Same-firm use**: citations from patents of a co-authoring firm's corporate family.
3. **Residual association**: what remains after accounting for the first two.

The design is associational. The shares are a descriptive accounting across
model specifications.

## Research questions

A patent citation to an industry-coauthored paper can reflect who took part in
the research, how the participating firm used it, and how far it spread beyond
that firm. A single citation count mixes the three. The code addresses:

- **RQ1.** Is the association of industry co-authorship with patent citations
  larger than its association with scientific citations?
- **RQ2.** How much of the patent-citation premium corresponds to stable
  researcher characteristics and to same-firm citations, and what remains?
- **RQ3.** How do the associations vary across fields and with the share of
  industry authors?

## Framework

```mermaid
flowchart LR
    T["Industry co-authorship"] --> P["Patent-citation premium"]
    T --> S["Scientific citations<br/>(comparison outcome)"]
    P --> C["Participant composition<br/>removed by author fixed effects"]
    P --> F["Same-firm use<br/>removed by excluding same-firm citations"]
    P --> R["Residual association<br/>consistent with wider diffusion"]
    B["Boundary conditions<br/>field, industry-author share"] -.-> P
```

## Key definitions

| Term | Definition |
|---|---|
| Industry co-authorship | At least one author affiliation classified as a company in OpenAlex |
| Patent citation | Front-page U.S. patent citation to the paper (Reliance on Science, confidence score 10) |
| Same-firm citation | Citing patent's applicant or owner belongs to the corporate family of a co-authoring firm (name-match score of 2 or more) |
| Residual association | Coefficient remaining with author effects and same-firm citations excluded; it may include indirect returns to the firm |

## Empirical strategy

**Paper level.** Poisson pseudo-maximum likelihood with publication-year and
subfield effects:

$$E[y_i \mid x_i] = \exp(\beta T_i + \gamma' z_i + \delta_{t(i)} + \theta_{g(i)})$$

**Author level.** Conditional Poisson with researcher effects $\alpha_a$:

$$E[y_{ia} \mid x_{ia}] = \alpha_a \exp(\beta T_{ia} + \gamma' z_{ia} + \delta_t)$$

Here $T$ is industry co-authorship, $z$ the controls (countries, authors,
references, open access), and $\exp(\beta)$ the citation multiple.

**Decomposition.** Four specifications cross two choices:

| | All patent citations | Excluding same-firm |
|---|---|---|
| Pooled (year and subfield effects) | B1 | B2 |
| Author and year effects | B3 | B4 |

The change from B1 to B4 is split between the researcher and same-firm stages.
Because the split depends on the order of adjustment, the Shapley value averages
both orders.

## Headline estimates

| Quantity | Estimate |
|---|---|
| Paper-level multiple, patent citations | 2.44 |
| Paper-level multiple, scientific citations | 1.12 |
| Decomposition sample, pooled to fully adjusted patent multiple | 2.10 to 1.23 |
| Researcher stage / same-firm stage (Shapley) | 70% / 30% |
| Residual coefficient (95% CI) | 0.210 (0.021, 0.415) |

These values serve as reference points when checking a replication.

## Analysis samples

| Sample | Size | Used for |
|---|---|---|
| Paper sample | 58,620 papers | Paper-level PPML, field and time-window analyses |
| Full author panel | 14,120 authors | Fixed-effects and Mundlak models, timing analyses |
| Assignee-matched subsample | 1,019 authors | Patent-science asymmetry, involvement changes |
| Decomposition sample | 705 authors | Decomposition of the patent-citation premium |

## Data

Source data are **not redistributed**. Obtain them from each provider under its terms.

| Source | Content | How it enters the code |
|---|---|---|
| OpenAlex | Papers, authors, affiliations, scientific citations | API, key supplied through `OA_KEY` |
| Reliance on Science | Patent-to-paper citation links | Downloaded CSV files (`notebooks/01`) |
| Lens | Patent applicant and owner names | Manual export; file patterns are set in the loading scripts |

Database contents change over time, so a new download may give slightly
different counts.

## Repository structure

```text
.
├── README.md
├── LICENSE                          MIT license
├── requirements.txt                 Pinned package versions
│
├── notebooks/
│   ├── 01_data_collection.ipynb     Sampling and source-data retrieval
│   ├── 02_basic_analysis.ipynb      Panel construction, descriptives, matching
│   ├── 03_matching_and_checks.ipynb Same-firm name matching and checks
│   ├── 04_audit_labeling.ipynb      Two-rater audit workflow
│   └── 06_author_fe.ipynb           Author fixed-effects exploration
│
├── audit/
│   ├── audit_v3_key.csv             Sampled pairs: stratum and identifiers
│   ├── audit_rater1_first_pass.csv  Independent labels, rater 1
│   ├── audit_rater2_first_pass.csv  Independent labels, rater 2
│   ├── audit_disagree_resolved_filled.csv  Resolved disagreements and deferrals
│   └── audit_v3_labels.csv          Combined labels read by the analysis
│
│   # Paper-level analysis
├── analysis_v3.py                   Windows, Cox, meta-analysis, dose response,
│                                    sensitivity, permutation, audit correction
├── table1.py                        Citation statistics by group and window
├── table2.py                        Descriptive statistics
├── table2b.py                       Descriptive statistics, consistency checks
├── asym_paper.py                    Paper-level patent-science difference
├── asym_paper2.py                   Same, shared vs. outcome-specific controls
│
│   # Author panel construction
├── analysis_author_fe_v2.py         Full panel, fixed effects, event study
├── analysis_author_selfcite.py      Citation pairs for the author panel
├── select_authors.py                Random author subsample and Lens ID files
├── analysis_author_rs.py            Assignee matching for the subsample
├── common_review.py                 Shared loaders and model helpers
│
│   # Decomposition
├── decomp_rs.py                     Four-specification decomposition, bootstrap
├── shapley_rs.py                    Shapley shares
├── ame_rs.py                        Average marginal effects
├── decomp_sid.py                    Adding subfield effects
├── ipw_rs.py                        Reweighting and extensive margin
├── topicfe_rs.py                    Author-by-subfield effects, leave-one-field-out
│
│   # Patent-science asymmetry
├── asym_check.py                    Full panel, common control coefficients
├── asym_check_full.py               Full panel, outcome-specific controls
├── asym_rs.py                       Subsample point estimates
├── asym2_rs.py                      Subsample groups and bootstrap
├── boot_asym_diff.py                Bootstrap of the change after exclusion
├── h4_rs.py                         Additional pooled vs. fixed-effects comparison
│
│   # Extensions and sensitivity
├── a1_type.py                       Type of industry involvement
├── a2_biomed.py                     Biomedical vs. other fields
├── a3_did.py                        Staggered Poisson difference-in-differences
├── m15_switch.py                    Involvement changes, full panel
├── m15_sub_n_pat.py                 Involvement changes, subsample, all citations
├── m15_sub_n_ext.py                 Involvement changes, excluding same-firm
├── m16_dml.py                       Double machine learning
├── m18_oster_1019.py                Unobserved-selection sensitivity
│
│   # Figures
├── export_figure_data.py            Writes figure inputs to fig_data/
├── fig11_firm_exclusion.py          Firm-exclusion estimates
├── make_figures_bw.py               Main black-and-white figure build
├── figs_appendix_bw.py              Appendix figures
├── figA2_forest.py                  Standalone field forest plot
├── fig01_concept.py                 Standalone drawing, values typed in
├── fig02_sample_flow.py             Standalone drawing, values typed in
├── fig2_decomposition.py            Standalone drawing, values typed in
└── fig08_boundary.py                Standalone drawing, values typed in
```

## Tables and scripts

| Output | Script |
|---|---|
| Table 4 (decomposition) | `decomp_rs.py`, `shapley_rs.py`, `ame_rs.py` |
| Table 5, full-panel fixed effects and Mundlak | `asym_check.py` |
| Table 5, 1,019-author rows | `asym_rs.py`, `asym2_rs.py`, `boot_asym_diff.py` |
| Table 6 (involvement changes) | `m15_switch.py`, `m15_sub_n_pat.py`, `m15_sub_n_ext.py` |
| Table 8 (field, team composition, windows) | `analysis_v3.py`, `export_figure_data.py` |
| Tables A2, A5, A7 | `analysis_v3.py` |
| Table A4 | `decomp_sid.py` |
| Table A6 | `notebooks/02_basic_analysis.ipynb` |
| Tables A8, A9 | `ipw_rs.py` |
| Tables A10, A11 | `topicfe_rs.py` |
| Tables A12, A13 | `a1_type.py`, `a2_biomed.py` |
| Table A14 | `a3_did.py` |
| Table A15 | `m18_oster_1019.py` |

## Setup

```bash
pip install -r requirements.txt jupyter
mkdir -p results_asym_check results_author_selfcite results_review fig_data
cp audit/*.csv .
export OA_KEY="your-openalex-key"
export OA_MAILTO="you@example.com"
```

Run all commands from the repository root.

## Execution order

**1. Data and paper-level files.** Run notebooks `01`, `02` and `03` in order.
They create the analysis files used below, including `panel_with_ids.parquet`,
`d_selfcite.parquet` and `pa_selfcite.parquet`. Lens exports are needed before
notebook `03`.

**2. Paper-level analysis.**

```bash
python analysis_v3.py
```

**3. Author panel.** A manual Lens export is needed after `select_authors.py`.

```bash
python analysis_author_fe_v2.py
python analysis_author_selfcite.py
python select_authors.py
# import the generated IDs into Lens and save the exports to this folder
python analysis_author_rs.py
```

**4. Decomposition and asymmetry.**

```bash
BOOT=500 python decomp_rs.py
python shapley_rs.py          # uses the decomp_rs.py output
python ame_rs.py
python decomp_sid.py
python ipw_rs.py
python topicfe_rs.py
python asym_check.py
python asym_rs.py
python asym2_rs.py
python boot_asym_diff.py --data results_author_selfcite/X_rs.parquet
```

**5. Extensions and sensitivity.**

```bash
for f in a1_type a2_biomed a3_did m15_switch m15_sub_n_pat m15_sub_n_ext m16_dml m18_oster_1019; do
  python "$f.py"
done
```

**6. Figures.** Run after all steps above.

```bash
python export_figure_data.py
python fig11_firm_exclusion.py
python make_figures_bw.py     # writes to figures_bw/
python figs_appendix_bw.py
```

## Settings

| Variable | Meaning |
|---|---|
| `STAGES` | Stages to run in `analysis_v3.py` and the author-panel scripts |
| `BOOT` | Bootstrap replications; defaults differ by script |
| `NJOBS` | Parallel workers |
| `N_PERM` | Permutations in `analysis_v3.py` (default 300) |

Random seeds are fixed in the scripts (mostly 42).

## Audit of same-firm classification

Two raters independently labeled 500 citation pairs, stratified by match grade.
The files in `audit/` give agreement of 0.980 and Cohen's kappa of 0.957 on the
494 pairs with both first-pass labels. Confirmed same-firm shares by stratum are
49/50 (strict), 141/150 (medium only), 1/150 (unmatched, near) and 1/150
(unmatched, far). Organization names are omitted because of data-provider terms.

## Notes

- Code comments and console messages are mainly in Korean.
- Intermediate and source data are excluded, so the scripts cannot run from a
  clone alone.
- The execution order was derived from the inputs and outputs in the code; it
  has not been tested end to end from a clean download.

## License

Code is released under the MIT License. Third-party data remain subject to the
terms of their providers.
