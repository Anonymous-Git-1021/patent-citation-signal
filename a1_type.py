from common_review import *
rows = []
for sample, d, ys in [("705", load705(), ["n_pat", "n_ext"]), ("full", loadfull(), ["n_pat", "cited_by"])]:
    d["coauthor_only"] = ((d.has_company == 1) & (d.auth_company == 0)).astype(int)
    d["own_firm"] = (d.auth_company == 1).astype(int)
    print(f"\n[{sample}] auth_company x has_company"); print(pd.crosstab(d.auth_company, d.has_company))
    bad = int(((d.auth_company == 1) & (d.has_company == 0)).sum())
    assert bad == 0, f"auth_company=1 & has_company=0: {bad}행. 정의 확인 필요"
    for y in ys:
        for fe in ["author + year", "author + year + sid"]:
            info = dict(sample=sample, outcome=y, fe=fe)
            m = fit(y, "coauthor_only + own_firm", fe, d)
            rows += [row(m, "coauthor_only", **info), row(m, "own_firm", **info)]
            m = fit(y, "has_company + auth_company", fe, d)  # auth_company = own - coauthor_only
            r = row(m, "auth_company", **info); r["term"] = "difference(own-coauthor)"; rows.append(r)
R = pd.DataFrame(rows); R.to_csv("results_review/a1_type.csv", index=False)
print(R.round(3).to_string(index=False))
