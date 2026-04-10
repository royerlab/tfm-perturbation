"""Generate 4x5 boxplot figure for pseudobulk benchmark results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import swiftascmaps  # noqa: F401 — registers swift.midnights cmap

# ── Config ────────────────────────────────────────────────────────────────────

RESULTS_BASE = Path("/hpc/projects/icd.fast.ops/multpert/gexp_pred_results")

# Where to load per-fold JSON metrics from
MODEL_SOURCES = {
    "Mean Baseline": {
        "dir": RESULTS_BASE / "mean-bootstrap-presage-perturbseq",
        "prefix": "mean_baseline_",
        "json_glob": "meanbaselinemodel_test_metrics.json",
    },
    "Bootstrap": {
        "dir": RESULTS_BASE / "mean-bootstrap-presage-perturbseq",
        "prefix": "bootstrap_error_",
        "json_glob": "bootstraperrormodel_test_metrics.json",
    },
    "CatBoost": {
        "dir": RESULTS_BASE / "catboost_topmodalities",
        "prefix": "catboost_topmod_",
        "json_glob": "catboost_multiview_test_metrics.json",
    },
    "PRESAGE": {
        "dir": RESULTS_BASE / "presage_reproducible_perturbseq",
        "prefix": "presage_",
        "json_glob": "presage_test_metrics.json",
    },
    "TabICL": {
        "dir": RESULTS_BASE / "tabicl-presage-perturb-seq",
        "prefix": "tabicl_multiview_",
        "json_glob": "tabicl_multiview_test_metrics.json",
    },
}

DATASETS = [
    "nadig_hepg2",
    "nadig_jurkat",
    "replogle_k562_essential_unfiltered",
    "replogle_k562_gw",
    "replogle_rpe1_essential_unfiltered",
]

DATASET_DISPLAY = {
    "nadig_hepg2": "Nadig HepG2",
    "nadig_jurkat": "Nadig Jurkat",
    "replogle_k562_essential_unfiltered": "Replogle K562\nEssential",
    "replogle_k562_gw": "Replogle K562\nGenome-Wide",
    "replogle_rpe1_essential_unfiltered": "Replogle RPE1\nEssential",
}

METRICS = [
    ("paper_relative_mse_top20_de", "Relative MSE (top-20 DE)", True),  # lower is better
    ("paper_cosine_top20_de", "Cosine Similarity (top-20 DE)", False),
    ("paper_phenocopy_auroc", "Phenocopy AUROC", False),
    ("paper_phenocopy_recall_at_10", "Phenocopy Recall@10", False),
]

MODEL_ORDER = [
    "Mean Baseline",
    "Bootstrap",
    "CatBoost",
    "scLAMBDA",
    "scGPT",
    "PRESAGE",
    "TabICL",
]

# ── Colors from swift.midnights ───────────────────────────────────────────────

_cm = plt.get_cmap("swift.midnights")

MODEL_COLORS = {
    # Controls: lightest end of the palette
    "Mean Baseline": _cm(0.97),
    "Bootstrap": _cm(0.82),
    # Baselines: mid-range band with clear spacing
    "CatBoost": _cm(0.65),
    "scLAMBDA": _cm(0.55),
    "scGPT": _cm(0.45),
    "PRESAGE": _cm(0.35),
    # TabICL: deepest — stands out
    "TabICL": _cm(0.05),
}

# ── scGPT / scLAMBDA hardcoded per-fold data ─────────────────────────────────
# (these models were run via cross_modal_perturbation project; results recorded
#  in the comparison notebook)

SCGPT_SCLAMBDA_RECORDS = [
    {'dataset': 'nadig_hepg2', 'model_label': 'scGPT', 'fold': 0, 'paper_cosine_top20_de': -0.06000040051351348, 'paper_relative_mse_top20_de': 0.9672134550869573, 'paper_phenocopy_recall_at_10': 0.027817745803357313, 'paper_phenocopy_auroc': 0.5007695280272019},
    {'dataset': 'nadig_hepg2', 'model_label': 'scGPT', 'fold': 1, 'paper_cosine_top20_de': -0.10214792609801282, 'paper_relative_mse_top20_de': 0.9718834354164347, 'paper_phenocopy_recall_at_10': 0.02568, 'paper_phenocopy_auroc': 0.49680285545331426},
    {'dataset': 'nadig_hepg2', 'model_label': 'scGPT', 'fold': 2, 'paper_cosine_top20_de': -0.06419655476038703, 'paper_relative_mse_top20_de': 0.9592783666660395, 'paper_phenocopy_recall_at_10': 0.02108843537414966, 'paper_phenocopy_auroc': 0.4975556050600753},
    {'dataset': 'nadig_hepg2', 'model_label': 'scGPT', 'fold': 3, 'paper_cosine_top20_de': -0.06940100341024965, 'paper_relative_mse_top20_de': 0.9753614099282283, 'paper_phenocopy_recall_at_10': 0.020272108843537414, 'paper_phenocopy_auroc': 0.49192133965478466},
    {'dataset': 'nadig_hepg2', 'model_label': 'scGPT', 'fold': 4, 'paper_cosine_top20_de': -0.09841497776218399, 'paper_relative_mse_top20_de': 0.9731073028113766, 'paper_phenocopy_recall_at_10': 0.026122448979591836, 'paper_phenocopy_auroc': 0.49874770262741046},
    {'dataset': 'nadig_jurkat', 'model_label': 'scGPT', 'fold': 0, 'paper_cosine_top20_de': 0.02032982116341591, 'paper_relative_mse_top20_de': 0.9512832694413082, 'paper_phenocopy_recall_at_10': 0.019083969465648853, 'paper_phenocopy_auroc': 0.49086005694818765},
    {'dataset': 'nadig_jurkat', 'model_label': 'scGPT', 'fold': 1, 'paper_cosine_top20_de': 0.07854556822590982, 'paper_relative_mse_top20_de': 0.9378268389771362, 'paper_phenocopy_recall_at_10': 0.021653543307086614, 'paper_phenocopy_auroc': 0.478654652455775},
    {'dataset': 'nadig_jurkat', 'model_label': 'scGPT', 'fold': 2, 'paper_cosine_top20_de': 0.02411629098218855, 'paper_relative_mse_top20_de': 0.9483620866698416, 'paper_phenocopy_recall_at_10': 0.026771653543307088, 'paper_phenocopy_auroc': 0.5136655437133697},
    {'dataset': 'nadig_jurkat', 'model_label': 'scGPT', 'fold': 3, 'paper_cosine_top20_de': 0.01680218990085485, 'paper_relative_mse_top20_de': 0.9495068854363052, 'paper_phenocopy_recall_at_10': 0.02169291338582677, 'paper_phenocopy_auroc': 0.49662508866994504},
    {'dataset': 'nadig_jurkat', 'model_label': 'scGPT', 'fold': 4, 'paper_cosine_top20_de': 0.06030997974037539, 'paper_relative_mse_top20_de': 0.9406098116556773, 'paper_phenocopy_recall_at_10': 0.02169291338582677, 'paper_phenocopy_auroc': 0.4984889476814879},
    {'dataset': 'replogle_k562_essential_unfiltered', 'model_label': 'scGPT', 'fold': 0, 'paper_cosine_top20_de': 0.054379498541984836, 'paper_relative_mse_top20_de': 0.940780905621618, 'paper_phenocopy_recall_at_10': 0.03230769230769231, 'paper_phenocopy_auroc': 0.4836693148613684},
    {'dataset': 'replogle_k562_essential_unfiltered', 'model_label': 'scGPT', 'fold': 1, 'paper_cosine_top20_de': 0.058671610700261414, 'paper_relative_mse_top20_de': 0.9398037006099291, 'paper_phenocopy_recall_at_10': 0.038461538461538464, 'paper_phenocopy_auroc': 0.4963479832802804},
    {'dataset': 'replogle_k562_essential_unfiltered', 'model_label': 'scGPT', 'fold': 2, 'paper_cosine_top20_de': -0.01607127484561474, 'paper_relative_mse_top20_de': 0.9598832416085003, 'paper_phenocopy_recall_at_10': 0.02923076923076923, 'paper_phenocopy_auroc': 0.4786982424474818},
    {'dataset': 'replogle_k562_essential_unfiltered', 'model_label': 'scGPT', 'fold': 3, 'paper_cosine_top20_de': 0.023789277453178907, 'paper_relative_mse_top20_de': 0.9471458076135291, 'paper_phenocopy_recall_at_10': 0.02461538461538462, 'paper_phenocopy_auroc': 0.5007929069222082},
    {'dataset': 'replogle_k562_essential_unfiltered', 'model_label': 'scGPT', 'fold': 4, 'paper_cosine_top20_de': 0.04477789103810802, 'paper_relative_mse_top20_de': 0.9518710131791455, 'paper_phenocopy_recall_at_10': 0.024615384615384615, 'paper_phenocopy_auroc': 0.49065651992655435},
    {'dataset': 'replogle_k562_gw', 'model_label': 'scGPT', 'fold': 0, 'paper_cosine_top20_de': 0.05519889003770826, 'paper_relative_mse_top20_de': 0.9886891279393432, 'paper_phenocopy_recall_at_10': 0.005584756043484978, 'paper_phenocopy_auroc': 0.5007424680685316},
    {'dataset': 'replogle_k562_gw', 'model_label': 'scGPT', 'fold': 1, 'paper_cosine_top20_de': 0.0503139625102564, 'paper_relative_mse_top20_de': 0.9913938024506456, 'paper_phenocopy_recall_at_10': 0.006423982869379015, 'paper_phenocopy_auroc': 0.5068263996266703},
    {'dataset': 'replogle_k562_gw', 'model_label': 'scGPT', 'fold': 2, 'paper_cosine_top20_de': 0.0675555929082529, 'paper_relative_mse_top20_de': 0.9893697430614741, 'paper_phenocopy_recall_at_10': 0.005277044854881266, 'paper_phenocopy_auroc': 0.49771804511278195},
    {'dataset': 'replogle_k562_gw', 'model_label': 'scGPT', 'fold': 3, 'paper_cosine_top20_de': 0.06498508445816854, 'paper_relative_mse_top20_de': 0.9910127085413009, 'paper_phenocopy_recall_at_10': 0.006211180124223602, 'paper_phenocopy_auroc': 0.5072474416298084},
    {'dataset': 'replogle_k562_gw', 'model_label': 'scGPT', 'fold': 4, 'paper_cosine_top20_de': 0.06715754414218698, 'paper_relative_mse_top20_de': 0.9899296704283068, 'paper_phenocopy_recall_at_10': 0.006, 'paper_phenocopy_auroc': 0.5016637073281525},
    {'dataset': 'replogle_rpe1_essential_unfiltered', 'model_label': 'scGPT', 'fold': 0, 'paper_cosine_top20_de': -0.5178277253423675, 'paper_relative_mse_top20_de': 0.9697938453478622, 'paper_phenocopy_recall_at_10': 0.03577235772357724, 'paper_phenocopy_auroc': 0.5047771456838474},
    {'dataset': 'replogle_rpe1_essential_unfiltered', 'model_label': 'scGPT', 'fold': 1, 'paper_cosine_top20_de': -0.47478398424430847, 'paper_relative_mse_top20_de': 0.9683098710131993, 'paper_phenocopy_recall_at_10': 0.04471544715447155, 'paper_phenocopy_auroc': 0.5091627606069613},
    {'dataset': 'replogle_rpe1_essential_unfiltered', 'model_label': 'scGPT', 'fold': 2, 'paper_cosine_top20_de': -0.5044100891820181, 'paper_relative_mse_top20_de': 0.9712810277693975, 'paper_phenocopy_recall_at_10': 0.024390243902439025, 'paper_phenocopy_auroc': 0.48684975327073385},
    {'dataset': 'replogle_rpe1_essential_unfiltered', 'model_label': 'scGPT', 'fold': 3, 'paper_cosine_top20_de': -0.5372124099379558, 'paper_relative_mse_top20_de': 0.9758682474555073, 'paper_phenocopy_recall_at_10': 0.04878048780487805, 'paper_phenocopy_auroc': 0.5094247879015498},
    {'dataset': 'replogle_rpe1_essential_unfiltered', 'model_label': 'scGPT', 'fold': 4, 'paper_cosine_top20_de': -0.4874613218116432, 'paper_relative_mse_top20_de': 0.9639454044025803, 'paper_phenocopy_recall_at_10': 0.02032520325203252, 'paper_phenocopy_auroc': 0.5024866746009244},
    {'dataset': 'nadig_hepg2', 'model_label': 'scLAMBDA', 'fold': 0, 'paper_cosine_top20_de': 0.17725236399291664, 'paper_relative_mse_top20_de': 0.6862454016834459, 'paper_phenocopy_recall_at_10': 0.16280542986425338, 'paper_phenocopy_auroc': 0.7069143771048816},
    {'dataset': 'nadig_hepg2', 'model_label': 'scLAMBDA', 'fold': 1, 'paper_cosine_top20_de': 0.1891660411985804, 'paper_relative_mse_top20_de': 0.6730555445684618, 'paper_phenocopy_recall_at_10': 0.169, 'paper_phenocopy_auroc': 0.6983032720977853},
    {'dataset': 'nadig_hepg2', 'model_label': 'scLAMBDA', 'fold': 2, 'paper_cosine_top20_de': 0.17792524775254825, 'paper_relative_mse_top20_de': 0.6710619529363137, 'paper_phenocopy_recall_at_10': 0.15510204081632653, 'paper_phenocopy_auroc': 0.6902048024804558},
    {'dataset': 'nadig_hepg2', 'model_label': 'scLAMBDA', 'fold': 3, 'paper_cosine_top20_de': 0.19779997756946037, 'paper_relative_mse_top20_de': 0.6874527561814506, 'paper_phenocopy_recall_at_10': 0.18027210884353742, 'paper_phenocopy_auroc': 0.7053103822774483},
    {'dataset': 'nadig_hepg2', 'model_label': 'scLAMBDA', 'fold': 4, 'paper_cosine_top20_de': 0.18770296069116627, 'paper_relative_mse_top20_de': 0.6744506263017825, 'paper_phenocopy_recall_at_10': 0.16326530612244897, 'paper_phenocopy_auroc': 0.6900547456704267},
    {'dataset': 'nadig_jurkat', 'model_label': 'scLAMBDA', 'fold': 0, 'paper_cosine_top20_de': 0.1578770889174437, 'paper_relative_mse_top20_de': 0.7538236020556988, 'paper_phenocopy_recall_at_10': 0.15816326530612244, 'paper_phenocopy_auroc': 0.6842027039397753},
    {'dataset': 'nadig_jurkat', 'model_label': 'scLAMBDA', 'fold': 1, 'paper_cosine_top20_de': 0.20802988488671076, 'paper_relative_mse_top20_de': 0.7423375938539453, 'paper_phenocopy_recall_at_10': 0.17362204724409449, 'paper_phenocopy_auroc': 0.698073765261963},
    {'dataset': 'nadig_jurkat', 'model_label': 'scLAMBDA', 'fold': 2, 'paper_cosine_top20_de': 0.18447165478766768, 'paper_relative_mse_top20_de': 0.7464987694765133, 'paper_phenocopy_recall_at_10': 0.16692913385826772, 'paper_phenocopy_auroc': 0.7077685365429792},
    {'dataset': 'nadig_jurkat', 'model_label': 'scLAMBDA', 'fold': 3, 'paper_cosine_top20_de': 0.15696073508455424, 'paper_relative_mse_top20_de': 0.7717068499997627, 'paper_phenocopy_recall_at_10': 0.17559055118110237, 'paper_phenocopy_auroc': 0.7019571175279028},
    {'dataset': 'nadig_jurkat', 'model_label': 'scLAMBDA', 'fold': 4, 'paper_cosine_top20_de': 0.21772752696685762, 'paper_relative_mse_top20_de': 0.7574440994816037, 'paper_phenocopy_recall_at_10': 0.17322834645669292, 'paper_phenocopy_auroc': 0.6978534178103067},
    {'dataset': 'replogle_k562_essential_unfiltered', 'model_label': 'scLAMBDA', 'fold': 0, 'paper_cosine_top20_de': 0.2502613993766498, 'paper_relative_mse_top20_de': 0.732666963316785, 'paper_phenocopy_recall_at_10': 0.21846153846153846, 'paper_phenocopy_auroc': 0.749543006207699},
    {'dataset': 'replogle_k562_essential_unfiltered', 'model_label': 'scLAMBDA', 'fold': 1, 'paper_cosine_top20_de': 0.22555988756113855, 'paper_relative_mse_top20_de': 0.7504283662662765, 'paper_phenocopy_recall_at_10': 0.21076923076923078, 'paper_phenocopy_auroc': 0.7475849834696698},
    {'dataset': 'replogle_k562_essential_unfiltered', 'model_label': 'scLAMBDA', 'fold': 2, 'paper_cosine_top20_de': 0.22126750704505665, 'paper_relative_mse_top20_de': 0.7517453854854479, 'paper_phenocopy_recall_at_10': 0.22, 'paper_phenocopy_auroc': 0.7400279459461698},
    {'dataset': 'replogle_k562_essential_unfiltered', 'model_label': 'scLAMBDA', 'fold': 3, 'paper_cosine_top20_de': 0.24700625453174702, 'paper_relative_mse_top20_de': 0.725449095729103, 'paper_phenocopy_recall_at_10': 0.196923076923077, 'paper_phenocopy_auroc': 0.7504178116449536},
    {'dataset': 'replogle_k562_essential_unfiltered', 'model_label': 'scLAMBDA', 'fold': 4, 'paper_cosine_top20_de': 0.23982085972770613, 'paper_relative_mse_top20_de': 0.7362063428891143, 'paper_phenocopy_recall_at_10': 0.21384615384615385, 'paper_phenocopy_auroc': 0.7477413484445832},
    {'dataset': 'replogle_k562_gw', 'model_label': 'scLAMBDA', 'fold': 0, 'paper_cosine_top20_de': 0.21161458027919416, 'paper_relative_mse_top20_de': 0.9171893485671478, 'paper_phenocopy_recall_at_10': 0.047239855820105825, 'paper_phenocopy_auroc': 0.5644700285171825},
    {'dataset': 'replogle_k562_gw', 'model_label': 'scLAMBDA', 'fold': 1, 'paper_cosine_top20_de': 0.19398770050461624, 'paper_relative_mse_top20_de': 0.922948858694629, 'paper_phenocopy_recall_at_10': 0.04273504273504273, 'paper_phenocopy_auroc': 0.5591735153459969},
    {'dataset': 'replogle_k562_gw', 'model_label': 'scLAMBDA', 'fold': 2, 'paper_cosine_top20_de': 0.21212764903750736, 'paper_relative_mse_top20_de': 0.9181283135765994, 'paper_phenocopy_recall_at_10': 0.04784735812133072, 'paper_phenocopy_auroc': 0.5703614973755831},
    {'dataset': 'replogle_k562_gw', 'model_label': 'scLAMBDA', 'fold': 3, 'paper_cosine_top20_de': 0.18823419048889427, 'paper_relative_mse_top20_de': 0.9254423791649023, 'paper_phenocopy_recall_at_10': 0.04189944134078212, 'paper_phenocopy_auroc': 0.5713067524925622},
    {'dataset': 'replogle_k562_gw', 'model_label': 'scLAMBDA', 'fold': 4, 'paper_cosine_top20_de': 0.20216662938413025, 'paper_relative_mse_top20_de': 0.9241654893618523, 'paper_phenocopy_recall_at_10': 0.04478764478764479, 'paper_phenocopy_auroc': 0.5672449455299178},
    {'dataset': 'replogle_rpe1_essential_unfiltered', 'model_label': 'scLAMBDA', 'fold': 0, 'paper_cosine_top20_de': 0.07283773289416445, 'paper_relative_mse_top20_de': 0.6636403247261003, 'paper_phenocopy_recall_at_10': 0.18455284552845527, 'paper_phenocopy_auroc': 0.6779124810610009},
    {'dataset': 'replogle_rpe1_essential_unfiltered', 'model_label': 'scLAMBDA', 'fold': 1, 'paper_cosine_top20_de': 0.17843754393693988, 'paper_relative_mse_top20_de': 0.6076832432499017, 'paper_phenocopy_recall_at_10': 0.2154471544715447, 'paper_phenocopy_auroc': 0.6985698693620457},
    {'dataset': 'replogle_rpe1_essential_unfiltered', 'model_label': 'scLAMBDA', 'fold': 2, 'paper_cosine_top20_de': 0.21697508929181862, 'paper_relative_mse_top20_de': 0.5917684700782553, 'paper_phenocopy_recall_at_10': 0.21544715447154472, 'paper_phenocopy_auroc': 0.7238770424574319},
    {'dataset': 'replogle_rpe1_essential_unfiltered', 'model_label': 'scLAMBDA', 'fold': 3, 'paper_cosine_top20_de': 0.09698009605367247, 'paper_relative_mse_top20_de': 0.6580399714785001, 'paper_phenocopy_recall_at_10': 0.19918699186991872, 'paper_phenocopy_auroc': 0.6916820458145135},
    {'dataset': 'replogle_rpe1_essential_unfiltered', 'model_label': 'scLAMBDA', 'fold': 4, 'paper_cosine_top20_de': 0.16788361610523534, 'paper_relative_mse_top20_de': 0.6313063261513483, 'paper_phenocopy_recall_at_10': 0.22357723577235773, 'paper_phenocopy_auroc': 0.7038770998920666},
]


# ── Data loading ──────────────────────────────────────────────────────────────

DATASET_ALIASES = {
    "k562_essential": "replogle_k562_essential_unfiltered",
    "k562_gw": "replogle_k562_gw",
    "rpe1_essential": "replogle_rpe1_essential_unfiltered",
}


def load_metrics_from_json(results_dir: Path, prefix: str, json_name: str,
                           dataset: str) -> list[dict[str, float]]:
    """Load per-fold metrics from local JSON result files."""
    folds = []
    # Iterate run directories matching this dataset
    for run_dir in sorted(results_dir.iterdir()):
        name = run_dir.name
        if not name.startswith(prefix):
            continue
        # Match dataset: prefix + dataset_key
        run_dataset = name.split(",")[0].replace(prefix, "")
        # Handle suffix variations (e.g. "_perturbseq" appended)
        if run_dataset.endswith("_perturbseq"):
            run_dataset = run_dataset[:-len("_perturbseq")]
        # Normalize via aliases (e.g. CatBoost short names)
        run_dataset = DATASET_ALIASES.get(run_dataset, run_dataset)
        if run_dataset != dataset:
            continue
        # Read JSON
        json_path = run_dir / "logs" / json_name
        if not json_path.exists():
            continue
        with open(json_path) as f:
            data = json.load(f)
        summary = data.get("summary", {})
        folds.append(summary)
    return folds


def load_all_data() -> dict[str, dict[str, dict[str, list[float]]]]:
    """Load all per-fold data. Returns {model: {dataset: {metric: [values]}}}."""
    all_data: dict[str, dict[str, dict[str, list[float]]]] = {}

    # Load from JSON files
    for model, src in MODEL_SOURCES.items():
        all_data[model] = {}
        for ds in DATASETS:
            folds = load_metrics_from_json(src["dir"], src["prefix"],
                                           src["json_glob"], ds)
            if not folds:
                print(f"  WARNING: no folds for {model} / {ds}")
                all_data[model][ds] = {m: [] for m, _, _ in METRICS}
                continue
            all_data[model][ds] = {}
            for metric_key, _, _ in METRICS:
                vals = [f[metric_key] for f in folds if metric_key in f]
                all_data[model][ds][metric_key] = vals

    # scGPT / scLAMBDA from hardcoded records
    for model_label in ["scGPT", "scLAMBDA"]:
        all_data[model_label] = {}
        for ds in DATASETS:
            recs = [r for r in SCGPT_SCLAMBDA_RECORDS
                    if r["model_label"] == model_label and r["dataset"] == ds]
            all_data[model_label][ds] = {}
            for metric_key, _, _ in METRICS:
                vals = [r[metric_key] for r in recs if metric_key in r]
                all_data[model_label][ds][metric_key] = vals

    return all_data


# ── Plotting ──────────────────────────────────────────────────────────────────

def make_figure(all_data: dict, model_order: list[str] | None = None) -> plt.Figure:
    if model_order is None:
        model_order = MODEL_ORDER
    n_metrics = len(METRICS)
    n_datasets = len(DATASETS)
    n_models = len(model_order)

    fig, axes = plt.subplots(
        n_metrics, n_datasets,
        figsize=(n_datasets * 3.4, n_metrics * 2.6),
        sharey="row",
    )

    for row, (metric_key, metric_name, lower_better) in enumerate(METRICS):
        for col, ds in enumerate(DATASETS):
            ax = axes[row, col]

            positions = []
            data_for_box = []
            colors = []
            pos = 0
            for i, model in enumerate(model_order):
                vals = all_data.get(model, {}).get(ds, {}).get(metric_key, [])
                data_for_box.append(vals if vals else [np.nan])
                colors.append(MODEL_COLORS[model])
                positions.append(pos)
                pos += 1
                # Add gap after Bootstrap (controls vs models separator)
                if model == "Bootstrap":
                    pos += 0.5

            bp = ax.boxplot(
                data_for_box,
                positions=positions,
                widths=0.6,
                patch_artist=True,
                showfliers=True,
                flierprops=dict(marker="o", markersize=3, alpha=0.5),
                medianprops=dict(color="white", linewidth=1.5),
                whiskerprops=dict(color="#555555", linewidth=0.8),
                capprops=dict(color="#555555", linewidth=0.8),
            )

            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_edgecolor("#333333")
                patch.set_linewidth(0.7)
                patch.set_alpha(0.9)

            # Scatter individual fold points
            rng = np.random.default_rng(42)
            for p, vals, color in zip(positions, data_for_box, colors):
                clean = [v for v in vals if not np.isnan(v)]
                if clean:
                    jitter = rng.uniform(-0.12, 0.12, size=len(clean))
                    ax.scatter(
                        p + jitter, clean,
                        s=12, color="white", edgecolors="#333333",
                        linewidths=0.5, zorder=5, alpha=0.8,
                    )

            # Formatting
            ax.set_xticks(positions)
            if row == n_metrics - 1:
                labels = []
                for m in model_order:
                    short = m.replace(" Baseline", "").replace("Mean", "Mean")
                    labels.append(short)
                ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
            else:
                ax.set_xticklabels([])

            if row == 0:
                ax.set_title(DATASET_DISPLAY[ds], fontsize=9, fontweight="bold")

            if col == 0:
                # Shorter metric labels for y-axis
                short_metric = {
                    "paper_relative_mse_top20_de": "Rel. MSE\n(top-20 DE)",
                    "paper_cosine_top20_de": "Cosine Sim.\n(top-20 DE)",
                    "paper_phenocopy_auroc": "Phenocopy\nAUROC",
                    "paper_phenocopy_recall_at_10": "Phenocopy\nRecall@10",
                }
                arrow = r" $\downarrow$" if lower_better else r" $\uparrow$"
                ax.set_ylabel(short_metric[metric_key] + arrow, fontsize=8)

            ax.grid(axis="y", alpha=0.3, linewidth=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", labelsize=7)
            # Clean up spines
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)

    fig.tight_layout(h_pad=1.0, w_pad=0.5)
    return fig


# ── Multi-modal sources (for appendix figure) ────────────────────────────────

MULTIMODAL_SOURCES = {
    "Mean Baseline": MODEL_SOURCES["Mean Baseline"],  # same controls
    "Bootstrap": MODEL_SOURCES["Bootstrap"],
    "CatBoost": MODEL_SOURCES["CatBoost"],  # already multi-modal
    "PRESAGE": {
        "dir": RESULTS_BASE / "presage_reproducible5",
        "prefix": "presage_",
        "json_glob": "presage_test_metrics.json",
    },
    "TabICL": {
        "dir": RESULTS_BASE / "tabicl_best_recipes",
        "prefix": "tabicl_multiview_",
        "json_glob": "tabicl_multiview_test_metrics.json",
    },
}

MULTIMODAL_ORDER = [
    "Mean Baseline",
    "Bootstrap",
    "CatBoost",
    "PRESAGE",
    "TabICL",
]


def load_multimodal_data() -> dict[str, dict[str, dict[str, list[float]]]]:
    """Load multi-modal per-fold data (no scGPT/scLAMBDA)."""
    all_data: dict[str, dict[str, dict[str, list[float]]]] = {}
    for model, src in MULTIMODAL_SOURCES.items():
        all_data[model] = {}
        for ds in DATASETS:
            folds = load_metrics_from_json(src["dir"], src["prefix"],
                                           src["json_glob"], ds)
            if not folds:
                print(f"  WARNING: no folds for {model} / {ds}")
                all_data[model][ds] = {m: [] for m, _, _ in METRICS}
                continue
            all_data[model][ds] = {}
            for metric_key, _, _ in METRICS:
                vals = [f[metric_key] for f in folds if metric_key in f]
                all_data[model][ds][metric_key] = vals
    return all_data


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    multimodal = "--multimodal" in sys.argv

    if multimodal:
        model_order = MULTIMODAL_ORDER
        print("Loading MULTI-MODAL per-fold metrics...")
        all_data = load_multimodal_data()
        out_name = "pseudobulk_boxplots_multimodal"
    else:
        model_order = MODEL_ORDER
        print("Loading PERTURB-SEQ per-fold metrics...")
        all_data = load_all_data()
        out_name = "pseudobulk_boxplots"

    # Print summary
    for model in model_order:
        for ds in DATASETS:
            n = len(all_data.get(model, {}).get(ds, {}).get(METRICS[0][0], []))
            if n != 5:
                print(f"  {model} / {ds}: {n} folds")

    print("Creating figure...")
    fig = make_figure(all_data, model_order=model_order)

    out_dir = Path(__file__).resolve().parent.parent / "figures"
    out_dir.mkdir(exist_ok=True)
    for fmt in ("pdf", "png"):
        path = out_dir / f"{out_name}.{fmt}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Saved: {path}")
    plt.close(fig)
