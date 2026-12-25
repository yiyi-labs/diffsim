"""Check the revised paper using only exported results and split metadata. No training or raw profiles."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pymupdf
import tables as paper_tables

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
ROOT = PAPER.parent
SUP = HERE / "results/supplement"
FIG = HERE / "figures"
EVIDENCE = ROOT / "artifacts/spnode/evidence"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))



def check_chart_sources(dist,forecast,curves):
    folder=HERE/'results/source'
    chart=pd.read_csv(folder/'fig3_records.csv').set_index('pid')
    pd.testing.assert_frame_equal(chart,dist,check_names=False,atol=1e-10,rtol=0)
    e=pd.read_csv(folder/'fig3_error.csv')
    for model in paper_tables.MODELS:
        np.testing.assert_allclose(e[model], (forecast['f_'+model+'_pm']+forecast['r_'+model+'_pm'])/2-forecast.pm,atol=1e-10)
    raw=pd.read_csv(folder/'record_sse.csv')
    assert len(raw)==10*(49*60+46*4)
    raw['group']=raw.fold.str[0]
    fold=read(ROOT/'artifacts/folds/splits.json')
    for k,d in raw.groupby("fold"):
        assert set(d.pid)==set(fold[k]['validation']) and not set(d.pid)&set(fold[k]['train'])
    key=['group','model','condition','end_min']
    assert not raw.duplicated(key+['pid','seed']).any()
    assert (raw.groupby(key+['seed']).size().to_numpy()==np.where(
        raw.groupby(key+['seed']).size().index.get_level_values('condition')=='continuous',46,49)).all()
    roll=raw.groupby(key+['seed'])[['n','sse_C2']].sum()
    roll['RMSE_C']=np.sqrt(roll.sse_C2/roll.n)
    pooled=roll.groupby(key).RMSE_C.mean()
    arc=curves.set_index(['group','model','scene','minute']).pm
    assert len(arc)==360
    drift=np.max(abs(arc.to_numpy()-pooled.loc[arc.index].to_numpy()))
    assert drift<1e-8
    cols=key[1:]
    allpoints=pd.concat([pd.read_csv(folder/'fig4_first_hour.csv'),pd.read_csv(folder/'fig5_history.csv')])
    assert len(allpoints)==192 and (allpoints.low_C<=allpoints.RMSE_C).all() and (allpoints.high_C>=allpoints.RMSE_C).all()
    check=allpoints.set_index(cols).RMSE_C.sort_index()
    np.testing.assert_allclose(check,pooled.groupby(cols).mean().sort_index(),atol=1e-10)
    matched=allpoints[allpoints.condition=='matched'].pivot(index='end_min',columns='model',values='RMSE_C')
    assert (matched.idxmin(axis=1)=='SP-NODE').all()
    z=allpoints[allpoints.condition=='continuous']
    assert set(z.records)=={46} and len(z)==12
    assert sorted(z.begin_min.unique())==[0,5,15,30]
    for r,expected in [(5,[5.30,5.51,5.15]),(60,[1.16,2.69,3.06])]:
        np.testing.assert_allclose(z[z.end_min==r].set_index('model').loc[list(paper_tables.MODELS),'RMSE_C'],expected,atol=.005)
    pairs=pd.read_csv(folder/'paired_intervals.csv').set_index(['condition','end_min']).sort_index()
    delta=check.unstack('model').sort_index()
    for ref in paper_tables.MODELS[1:]:
        np.testing.assert_allclose(delta['SP-NODE']-delta[ref],pairs[ref+'_diff_C'],atol=1e-10)
    np.testing.assert_allclose(pairs.loc[('continuous',60),['LPTN_low_C','LPTN_high_C','SINDy_low_C','SINDy_high_C']],[-2.11,-.97,-3.33,-.72],atol=.005)
    # Independent reconstruction of the paired bootstrap for the 46 long profiles.
    draw=np.random.default_rng(48013).integers(46,size=(5000,46))
    for r,cell in raw[raw.condition=='continuous'].groupby('end_min'):
        estimates={}
        for model,chunk in cell.groupby('model'):
            vals=[]
            for _,grp in chunk.groupby(['group','seed']):
                q=grp.sort_values('pid')
                assert q.n.nunique()==1 and len(q)==46
                vals.append(np.sqrt(q.sse_C2.to_numpy()[draw].mean(axis=1)/q.n.iloc[0]))
            estimates[model]=np.mean(vals,axis=0)
            pt=z[(z.model==model)&(z.end_min==r)].iloc[0]
            np.testing.assert_allclose(np.quantile(estimates[model],[.025,.975]),[pt.low_C,pt.high_C],atol=1e-10)
        for alt in paper_tables.MODELS[1:]:
            np.testing.assert_allclose(np.quantile(estimates['SP-NODE']-estimates[alt],[.025,.975]),
                                      pairs.loc[('continuous',r),[alt+'_low_C',alt+'_high_C']],atol=1e-10)
    for n,(label,values) in enumerate(paper_tables.data().items(),3):
        cells=pd.read_csv(folder/f'table{n}_{label}.csv',index_col=0)
        np.testing.assert_allclose(cells.to_numpy(float),np.asarray(values,float),atol=1e-10)
    return dict(paired_profiles=len(chart), source_rows=len(raw), minute_checks=len(arc),
                minute_max_gap_C=float(drift), first_hour_n=46, first_hour_bootstrap_intervals=20,
                figures_with_three_models=[3,4,5])


def verify():
    audit = read(SUP / "audit.json")
    for file, sha in audit["source"].items():
        assert digest(HERE / file) == sha
    protocol = (HERE / "protocol.md").read_text(encoding="utf8")
    for rel in ["core/lptn.py", "spnode/tes.cpp", "artifacts/folds/splits.json"]:
        assert digest(ROOT / rel) in protocol
    splits = read(ROOT / "artifacts/folds/splits.json")
    rows = pd.read_csv(SUP / "profiles.csv")
    ids = set(rows.pid)
    assert len(ids) == 49 and set(rows.model) == {"SP-NODE", "SINDy", "LPTN"}
    for group in "fr":
        held = []
        for i in range(3):
            fold = group + str(i)
            train = set(splits[fold]["train"])
            valid = set(splits[fold]["validation"])
            assert train.isdisjoint(valid) and train | valid == ids
            assert set(rows[rows.fold == fold].pid) == valid
            held.extend(valid)
        assert sorted(held) == sorted(ids)
    assert set(rows[rows.model == "SP-NODE"].seed) == {11, 22, 33}
    assert set(rows[rows.model != "SP-NODE"].seed) == {0}
    key = ["group", "scene", "arm", "model"]
    byseed = rows.groupby(key + ["seed"])
    assert (byseed.size() == 49).all() and (byseed.pid.nunique() == 49).all()
    sums = byseed[["n", "sq", "four_sq", "hot", "severe"]].sum().reset_index()
    assert (sums.n == np.where(sums.scene == "start", 95498, 88200)).all()
    assert (sums[sums.scene == "reset"].hot == 2329).all()
    sums["pm"] = np.sqrt(sums.sq / sums.n)
    sums["four"] = np.sqrt(sums.four_sq / (4 * sums.n))
    sums["rate"] = sums.severe / sums.hot
    metrics = ["pm", "four", "rate"]
    scores = sums.groupby(key)[metrics].mean().sort_index()
    assert len(scores) == 54
    published = pd.read_csv(SUP / "accuracy.csv").set_index(key)[metrics].sort_index()
    pd.testing.assert_frame_equal(scores, published, atol=1e-10, rtol=0)
    ref = pd.read_csv(ROOT / "artifacts/comparison/summary.csv")
    ref["arm"] = ref.arm.map({"oracle": "O", "TES": "T"})
    ref = ref.dropna(subset=["arm"]).set_index(key)[metrics].sort_index()
    assert len(ref) == 36
    gaps = (scores.loc[ref.index] - ref).abs().max()
    assert gaps.max() < 1e-6
    agree = pd.read_csv(SUP / "agreement.csv")
    assert len(agree) == 60 and agree[["O", "W", "T"]].max().max() < 1e-6
    hist = pd.read_csv(SUP / "timing_histogram.csv")
    speed = pd.read_csv(SUP / "speed.csv")
    assert len(speed) == 9
    for row in speed.itertuples():
        chunk = hist[(hist.model == row.model) & (hist.arm == row.arm)]
        times = np.repeat(chunk.ns.to_numpy(), chunk["count"].to_numpy()) / 1000
        assert len(times) == row.n == 95498 * 2 * 3 * (3 if row.model == "SP-NODE" else 1)
        np.testing.assert_allclose(np.quantile(times, [.5, .95, .99, 1]),
                                   [row.median_us, row.p95_us, row.p99_us, row.max_us], atol=1e-9)
    obs = pd.read_csv(HERE / "results/sensitivity/observability.csv")
    assert len(obs) == 4410 and (obs["rank"] == 3).all()
    mins = pd.read_csv(HERE / "results/sensitivity/minutes.csv").set_index("seconds")
    assert mins.index.tolist() == list(range(60, 1801, 60))
    medians = obs.groupby(["group", "seed", "seconds"])[["m", "fraction"]].median().groupby("seconds").mean()
    pd.testing.assert_frame_equal(mins.loc[medians.index], medians, atol=1e-11, rtol=0)
    assert (mins.m.diff().dropna() < 0).all() and (mins.fraction.diff().dropna() > 0).all()
    curves = pd.read_csv(SUP / "curves.csv")
    pm = curves[curves.model == "SP-NODE"].groupby(["minute","scene"]).pm.mean().unstack()
    np.testing.assert_allclose(pm.loc[[1,30],["reset","matched"]], [[8.16,1.49],[2.05,.97]], atol=.005)
    course = HERE / "results/course"
    selection = pd.read_csv(course / "selection.csv").set_index("pid")
    assert set(selection.index) == ids and selection.iloc[:,0].idxmax() == 11
    forecast = pd.read_csv(course / "forecast.csv")
    assert forecast.pid.unique().tolist() == [11]
    under = {model: float((forecast.pm-(forecast[f"f_{model}_pm"]+forecast[f"r_{model}_pm"])/2).max())
             for model in paper_tables.MODELS}
    np.testing.assert_allclose(list(under.values()), [1.65,4.45,2.60], atol=.005)
    o = rows[(rows.scene=="start") & (rows.arm=="O")].copy()
    o["rmse"] = np.sqrt(o.sq/o.n)
    dist = o.groupby(["pid","model"]).rmse.mean().unstack()[list(paper_tables.MODELS)]
    assert len(dist)==49 and (dist.eq(dist.min(axis=1),axis=0).sum(axis=1)==1).all()
    wins = dist.idxmin(axis=1).value_counts().reindex(dist.columns,fill_value=0).to_dict()
    assert wins == {"SP-NODE":45,"LPTN":0,"SINDy":4}
    np.testing.assert_allclose(dist.median(), [.92,1.98,1.83],atol=.005)
    cond = pd.read_csv(course / "conductance.csv").sort_values("bin").groupby("g")[["pt","yt"]]
    ratios = (cond.last()/cond.first()).mean()
    np.testing.assert_allclose(ratios,[9.04,1.00],atol=.005)
    plot_checks = check_chart_sources(dist,forecast,curves)
    links = pd.read_csv(HERE / "results/course/links.csv").groupby("fold").one_way.sum()
    assert sorted(links) == [3, 3, 3, 3, 3, 4]
    decision = pd.read_csv(EVIDENCE / "verdict.csv")
    passed = decision[decision.ref == "v1"].groupby("group").status.apply(lambda x: int((x == "通过").sum()))
    assert passed.to_dict() == {"f": 4, "r": 4}
    checked = paper_tables.main()
    assert read(FIG / "system.svg-audit.json")["verdict"].startswith("PASS")
    assert read(FIG / "system.svg-audit.json")["minimum_found_pt"] >= 7
    src = (PAPER / "main.tex").read_text(encoding="utf8")
    assets = [PAPER / f for f in re.findall(r"\\includegraphics\[.*?\]\{(.*?)\}", src)]
    assert [p.stem for p in assets]==["thermal","system","fig_forecast","first_hour","history"]
    for item in assets:
        assert item.exists() and read(item.with_suffix(".collision.json"))["verdict"] == "PASS"
        with pymupdf.open(item) as chart:
            w=236.25 if item.stem in ("thermal","first_hour") else 495
            assert abs(chart[0].rect.width-w)<.01
            assert not chart[0].get_images()
            if item.stem in ("thermal","system"):
                info=read(item.with_suffix(".svg-audit.json"))
                assert info["verdict"].startswith("PASS") and info["minimum_found_pt"]>=7
            else:
                assert all(m in chart[0].get_text() for m in paper_tables.MODELS)
        if item.stem in ("fig_forecast", "history"):
            assert read(item.with_suffix(".alignment.json"))["verdict"] == "PASS"
    citations = Counter(k for c in re.findall(r"\\cite\{(.*?)\}", src) for k in c.split(","))
    refs = re.findall(r"\\bibitem\{(.*?)\}", src)
    assert len(set(refs)) == len(refs) == 19 and set(refs) == set(citations)
    expected_links = set(re.findall(r"\\href\{(https://[^}]+)\}", src))
    assert len(expected_links) == len(refs)
    assert "https://doi.org/10.1038/s41598-026-42028-7" in expected_links
    assert src.count(r"\begin{figure") == 5 and src.count(r"\begin{table") == 8
    comparisons = []
    for env in re.findall(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}",src,flags=re.S):
        label = re.search(r"\\label\{tab:(.*?)\}",env)[1]
        if label in ("net","replay","anchor"):
            assert "LPTN" not in env and "SINDy" not in env
        else:
            assert all(m in env for m in paper_tables.MODELS),label
            comparisons.append(label)
    assert comparisons == ["paradigm","main","kalman","risk","speed"]
    assert not re.search(r"\bf\s*/\s*r\b|\\pair\{|\bTES\b|\bTEU\b", src)
    pairs = paper_tables.intervals()
    pd.testing.assert_frame_equal(pairs,pd.read_csv(HERE/"results/main_intervals.csv"),atol=1e-9,rtol=0)
    body = src.split(r"\label{tab:main}")[1].split(r"\bottomrule")[0]
    marks = [line for line in body.splitlines() if line.count("&")==6 and "." in line]
    assert len(marks)==len(paper_tables.MAIN_ROWS)
    for line, (scene,metric) in zip(marks,paper_tables.MAIN_ROWS):
        frame = pairs[(pairs.scene==scene)&(pairs.metric==metric)]
        assert len(frame)==2
        for other,cell in zip(paper_tables.MODELS[1:],line.split("&")[-2:]):
            ambiguous = ((frame[other+"_lo"]<=0)&(frame[other+"_hi"]>=0)).any()
            assert ambiguous == (r"\dagger" in cell)
    log = (HERE/"results/compile.log").read_text(encoding="utf8")
    assert not re.search(r"Overfull|Missing character|LaTeX Warning|undefined references",log)
    with pymupdf.open(PAPER / "main.pdf") as doc:
        text = [p.get_text() for p in doc]
        assert len(text) == 8 and text[-1].startswith("参考文献")
        assert all("??" not in t and "\ufffd" not in t for t in text)
        assert "结论" in text[-2] and "算出测不到的温度" in text[0]
        assert all(word not in ''.join(text[:-1]) for word in ['Intel','GCC','内存','Python','抽检','字节','编译'])
        assert all(word in text[6] for word in ['0.485','0.033','0.112','24.23'])
        internal = [item for page in doc for item in page.get_links()
                    if item["kind"] in (pymupdf.LINK_GOTO,pymupdf.LINK_NAMED)]
        assert all(0 <= item["page"] < len(doc) for item in internal)
        cite_targets = [item for item in internal if item.get("nameddest","").startswith("cite.")]
        assert all(item["page"] == len(doc)-1 for item in cite_targets)
        assert Counter(item["nameddest"][5:] for item in cite_targets) == citations
        assert {item["uri"] for item in doc[-1].get_links() if item.get("uri")} == expected_links
        fonts = {font[0] for page in doc for font in page.get_fonts(full=True)}
        assert all(doc.extract_font(xref)[3] for xref in fonts)
        assert all(len(t) > 700 for t in text)
        for page in doc:
            page.get_pixmap(matrix=pymupdf.Matrix(1, 1), alpha=False)
        pdfinfo = dict(pages=len(doc), text_pages=len(doc)-1, embedded_font_objects=len(fonts),
                       references=len(refs), citation_links=len(cite_targets), source_links=len(expected_links),
                       internal_links=len(internal), figures=5, tables=8, numeric_entries=checked)
    files = [PAPER / "main.pdf", PAPER / "main.tex", *assets, *HERE.glob("*.py"),
             *(p.with_suffix(ext) for p in assets for ext in [".svg",".png",".tiff",".collision.json"]),
             FIG/"system.svg-audit.json", HERE/"results/main_intervals.csv", HERE/"results/compile.log",
             HERE/"fonts.conf", HERE/"results/figure_checks.txt", HERE/"results/tectonic.log",
             FIG/"history.alignment.json", FIG/"fig_forecast.alignment.json", EVIDENCE/"field_summary.csv",
             FIG/"thermal.svg-audit.json", HERE/"results/source_data.log", HERE/"results/source/README.md",
             ROOT/"artifacts/comparison/paired.csv", ROOT/"artifacts/comparison/profiles.csv",
             *HERE.glob("*.cpp"), *HERE.glob("*.md"), *HERE.glob("results/*/*.csv"),
             ROOT / "artifacts/comparison/summary.csv", ROOT / "artifacts/folds/splits.json",
             EVIDENCE / "history_summary.csv", EVIDENCE / "TH_summary.csv", EVIDENCE / "TH_paired.csv",
             EVIDENCE / "verdict.csv"]
    return dict(manuscript=pdfinfo, plot_checks=plot_checks, development_records=len(ids),
                training_validation_overlaps=0, supplement_rows=len(scores), common_rows=len(ref),
                max_summary_gaps=gaps.to_dict(), agreement_trajectories=len(agree),
                max_abs_C=agree[["O", "W", "T"]].max().to_dict(), timings_checked=int(speed.n.sum()),
                response_matrices_summarized=len(mins)*245*6, common_sensitivity_rows=len(obs),
                open_loop_lowest_rmse_counts=wins, example_max_under_C=under,
                normalized_conductance_ratios=ratios.to_dict(), cross_model_tables=comparisons,
                paired_intervals=2*len(pairs), intervals_verified_against_archive=2*int((pairs.metric!="late").sum()),
                one_way_pairs=links.to_dict(), criteria_passed_of_10=passed.to_dict(),
                sha256={f.relative_to(ROOT).as_posix(): digest(f) for f in sorted(files)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="Optional path to save a new verification record")
    args = parser.parse_args()
    result = verify()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in result.items() if k != "sha256"}, indent=2))
