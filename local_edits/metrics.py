"""Paired responses, source-stratified AUROC intervals and window ablations."""
import json

import numpy as np

from .benchmark import (AREAS, CONDITIONS, GENERATORS, METHODS, NEGATIVES, PROTOCOL,
                        TASKS, sources, write_csv)

BLUR = CONDITIONS.index("blur_s2")
COVERAGE = ("Mean over windows", "Most overlap possible", "Reference", "Blur",
            "SDXL", "FLUX Fill", "Both generators minus reference")


def weights_by_source(areas, repeats):
    """Row zero is the observed sample. Subsequent rows resample whole photographs."""
    rng = np.random.default_rng(PROTOCOL["inference_statistics"]["bootstrap_seed"])
    weights = np.ones((repeats + 1, len(areas)), dtype=np.int32)
    for group in sorted(set(areas)):
        ii = np.flatnonzero(areas == group)
        weights[1:, ii] = rng.multinomial(len(ii), np.full(len(ii), 1 / len(ii)), size=repeats)
    return weights


def rank_auc(positive, negative, weights):
    """Compare every positive to every negative, counting a tie as half a win."""
    n, tasks = positive.shape
    if negative.shape != (n,) or weights.shape[1] != n:
        raise ValueError("Source dimensions differ.")
    order = np.argsort(negative, kind="stable")
    low = np.searchsorted(negative[order], positive, side="left")
    high = np.searchsorted(negative[order], positive, side="right")
    auc = np.empty(len(weights))
    for start in range(0, len(weights), 64):
        block = weights[start:start + 64]
        cumulative = np.zeros((len(block), n + 1), dtype=np.int32)
        np.cumsum(block[:, order], axis=1, out=cumulative[:, 1:])
        ranks = cumulative[:, low] + cumulative[:, high]
        wins = np.einsum("bi,bij->b", block, ranks, dtype=np.float64)
        auc[start:start + len(block)] = wins / (2 * tasks * block.sum(1)**2)
    return auc


def estimate(values, name):
    low, high = np.quantile(values[1:], [0.025, 0.975]) if len(values) > 1 else ("", "")
    return {name: float(values[0]), "ci_low": low, "ci_high": high}


def paired(positive, baseline, weights):
    # Ties do not count as increases, including when the detector quantizes scores.
    per_source = (positive > baseline[:, None]).mean(axis=1)
    return weights @ per_source / len(positive)


def source_records(folder):
    manifest = sources()
    missing = [s.name for s in manifest if not (folder / (s.name + ".json")).is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} sources, starting with {missing[0]}. "
                         "Complete all shards before analyzing the experiment.")
    scores, coverage = [], []
    for source in manifest:
        row = json.loads((folder / (source.name + ".json")).read_text())
        if ((row["source"], row["area"], row["split"]) != (source.name, source.area_bin, source.split)
                or set(row["images"]) != set(CONDITIONS)):
            raise ValueError(f"Mismatched score record for {source.name}.")
        images = [row["images"][name] for name in CONDITIONS]
        scores.append([[r["scores"][m] for m in METHODS] + r["mean"] for r in images])
        c = np.array([r["coverage"] for r in images])
        coverage.append([row["mean_overlap"], row["max_overlap"], c[12], c[BLUR],
                         c[:6].mean(), c[6:12].mean(), c[:12].mean() - c[12]])
    return manifest, np.asarray(scores), np.asarray(coverage)


def by_area(areas):
    yield "all", np.ones(len(areas), dtype=bool)
    for a in AREAS:
        yield a, areas == a


def increases(scores, areas, cohort):
    rows = []
    variants = [(t, g) for g in GENERATORS for t in TASKS] + [(n, "none") for n in NEGATIVES]
    for area, subset in by_area(areas):
        sub = scores[subset]
        delta = sub - sub[:, 12:13]
        for j, method in enumerate(METHODS):
            for k, (condition, gen) in enumerate(variants):
                if condition == "reference":
                    continue
                x = delta[:, k, j]
                rows.append(dict(cohort=cohort, area=area, sources=len(sub), method=method,
                                 generator=gen, condition=condition, increased=(x > 0).sum(),
                                 tied=(x == 0).sum(), fraction_increased=(x > 0).mean()))
    return rows


def aurocs(scores, weights):
    # A condition means one generator and one prompt, or one control strength.
    return np.array([[rank_auc(scores[:, 6*g:6*g + 6], scores[:, neg], weights)
                      for neg in range(12, 24)] for g in range(2)])


def pooling(scores, weights, existing):
    rows = []
    for idx, model in enumerate(("SDXL", "FLUX Fill")):
        outputs = {}
        for label, j in (("mean", len(METHODS) + idx), ("maximum", 3 + idx)):
            x = scores[:, :, j]
            auc = existing[j] if label == "maximum" else aurocs(x, weights).mean(axis=0)
            pairs = paired(x[:, :12], x[:, BLUR], weights)
            outputs[label] = np.stack([auc[0], auc[BLUR - 12], auc.mean(0), pairs])
        outputs["maximum minus mean"] = outputs["maximum"] - outputs["mean"]
        labels = ("reference AUROC", "blur AUROC", "mean AUROC", "AI above blur fraction")
        for name, values in outputs.items():
            for key, v in zip(labels, values):
                rows.append(dict(sources=len(scores), autoencoder=model, aggregation=name,
                                 metric=key, **estimate(v, "value")))
    return rows


def summarize(manifest, scores, coverage, out, repeats):
    if (scores.shape != (3570, 24, 9) or coverage.shape != (3570, 7)
            or not np.isfinite(scores).all() or not np.isfinite(coverage).all()):
        raise ValueError("Incomplete scores or coverage.")
    if repeats < 0:
        raise ValueError("The number of bootstrap replicates cannot be negative.")
    areas = np.array([s.area_bin for s in manifest])
    splits = np.array([s.split for s in manifest])
    evaluation, new = splits != "development", splits == "new"
    response = increases(scores, areas, "Full")
    response.extend(increases(scores[evaluation], areas[evaluation], "Evaluation"))
    write_csv(out / "score_increases.csv", response)

    pairs, ranks, differences, overlaps = [], [], [], []
    for cohort, selection in (("Evaluation", evaluation), ("New", new)):
        for area, mask in by_area(areas[selection]):
            x = scores[selection][mask]
            w = weights_by_source(areas[selection][mask], repeats)
            print(f"{cohort}, {area}: {len(x)} sources", flush=True)
            auc_cache, above_blur = {}, {}
            for j, method in enumerate(METHODS):
                v = x[:, :, j]
                by_gen = aurocs(v, w)
                all_gen = by_gen.mean(axis=0)
                auc_cache[j] = all_gen
                above_blur[method] = 100 * paired(v[:, :12], v[:, BLUR], w)
                info = dict(cohort=cohort, area=area, sources=len(x), method=method)
                for key, result in zip(NEGATIVES, all_gen):
                    ranks.append(dict(**info, generator="all", negative=key, **estimate(result, "auroc")))
                for label, a in zip(("all", *GENERATORS), (all_gen, *by_gen)):
                    for n in (10, 12):
                        ranks.append(dict(**info, generator=label, negative=f"macro_all{n}",
                                          **estimate(a[:n].mean(0), "auroc")))
            if area == "all":
                for j, baseline in enumerate(METHODS[:-1]):
                    gain = auc_cache[len(METHODS)-1] - auc_cache[j]
                    for key, arr in (("reference", gain[0]), ("blur_s2", gain[BLUR-12]),
                                     ("macro_all10", gain[:10].mean(0)), ("macro_all12", gain.mean(0))):
                        differences.append(dict(cohort=cohort, method=METHODS[-1], baseline=baseline,
                                                negative=key, **estimate(arr, "auroc_gain")))
                if cohort == "Evaluation":
                    for baseline in METHODS[:4]:
                        above_blur[f"{METHODS[-1]} minus {baseline}"] = above_blur[METHODS[-1]] - above_blur[baseline]
                    for method, arr in above_blur.items():
                        pairs.append(dict(cohort=cohort, sources=len(x), method=method, generator="Both",
                                          measure="AI above blur_s2", **estimate(arr, "percent")))
                else:
                    write_csv(out / "pooling_ablation.csv", pooling(x, w, auc_cache))
            if cohort == "New":
                measures = 100 * (w @ coverage[new][mask]) / len(x)
                for name, values in zip(COVERAGE, measures.T):
                    overlaps.append(dict(area=area, sources=len(x), comparison=name,
                                         **estimate(values, "percent")))
    write_csv(out / "paired_diagnostics.csv", pairs)
    write_csv(out / "auroc_intervals.csv", ranks)
    write_csv(out / "auroc_differences.csv", differences)
    write_csv(out / "window_coverage.csv", overlaps)


def analyze(scores_dir, out, repeats):
    summarize(*source_records(scores_dir), out, repeats)
