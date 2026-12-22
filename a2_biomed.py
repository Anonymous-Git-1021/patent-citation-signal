from common_review import *
BIO = ["Medicine", "Biochemistry, Genetics and Molecular Biology", "Immunology and Microbiology",
       "Neuroscience", "Pharmacology, Toxicology and Pharmaceutics", "Health Professions",
       "Nursing", "Dentistry", "Veterinary"]
d = load705()
d["biomed"] = d.field.isin(BIO).astype(int)
d["T_bio"] = d.has_company * d.biomed
d["T_non"] = d.has_company * (1 - d.biomed)
print(d.groupby(["biomed", "field"]).size().to_string())
rows = []
for y in ["n_pat", "n_ext"]:
    for fe, main in [("author + year", " + biomed"), ("author + year + sid", "")]:
        info = dict(outcome=y, fe=fe)
        m = fit(y, "T_non + T_bio" + main, fe, d)
        rows += [row(m, "T_non", **info), row(m, "T_bio", **info)]
        m = fit(y, "has_company + T_bio" + main, fe, d)  # T_bio = biomed - non
        r = row(m, "T_bio", **info); r["term"] = "difference(bio-non)"; rows.append(r)
R = pd.DataFrame(rows); R.to_csv("results_review/a2_biomed.csv", index=False)
print(R.round(3).to_string(index=False))
