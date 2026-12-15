"""
FreeSurfer Morphometric Quality Control (QC) Machine Learning & Risk-Triage Pipeline.

Trains, validates, and cross-benchmarks supervised ensemble architectures against
an unsupervised anomaly detection baseline to identify structural MRI reconstructions
at high risk of failing expert visual quality control. Implements repeated
stratified cross-validation with non-parametric bootstrap confidence intervals,
out-of-fold probability calibration, risk-tier triage partitioning, and SHAP
interpretability analysis.
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TypedDict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Optional SHAP framework import
try:
    import shap
except ImportError:
    shap = None

# -----------------------------------------------------------------------------
# Global Typography, Palette, and Scientific Style Configurations
# -----------------------------------------------------------------------------
RANDOM_SEED: Final[int] = 42
QC_TARGET_COLUMN: Final[str] = "vQV_flag"

# Publication-grade palette: QC Pass = Slate Blue, QC Fail = Burnt Sienna
PALETTE_COLOR_PASS: Final[str] = "#2E6171"
PALETTE_COLOR_FAIL: Final[str] = "#B84A39"

GROUP_PALETTE: Final[dict[int | bool, str]] = {
    0: PALETTE_COLOR_PASS,
    1: PALETTE_COLOR_FAIL,
    False: PALETTE_COLOR_PASS,
    True: PALETTE_COLOR_FAIL,
}

LABEL_PASS: Final[str] = "QC Pass"
LABEL_FAIL: Final[str] = "QC Fail"

FEATURE_NAME_MAPPINGS: Final[dict[str, str]] = {
    "euler": r"Euler Defect Number ($\chi$)",
    "total_intracranial": r"Estimated Total Intracranial Volume ($\mathrm{eTIV}$)",
    "ventricle_to_brain_ratio": r"Ventricle-to-Brain Ratio ($\mathrm{VBR}$)",
    "cortex_to_wm_ratio": r"Cortical to White Matter Ratio",
    "gm_fraction": r"Gray Matter Fraction ($\mathrm{GM} / \mathrm{eTIV}$)",
    "wm_fraction": r"White Matter Fraction ($\mathrm{WM} / \mathrm{eTIV}$)",
    "csf_fraction": r"CSF Fraction ($\mathrm{CSF} / \mathrm{eTIV}$)",
    "left_lateral_ventricle_norm": r"Left Lateral Ventricle ($V / \mathrm{eTIV}$)",
    "right_lateral_ventricle_norm": r"Right Lateral Ventricle ($V / \mathrm{eTIV}$)",
    "left_inferior_lateral_ventricle_norm": r"Left Inf. Lateral Ventricle ($V / \mathrm{eTIV}$)",
    "right_inferior_lateral_ventricle_norm": r"Right Inf. Lateral Ventricle ($V / \mathrm{eTIV}$)",
    "3rd_ventricle_norm": r"Third Ventricle ($V / \mathrm{eTIV}$)",
    "left_hippocampus_norm": r"Left Hippocampus ($V / \mathrm{eTIV}$)",
    "right_hippocampus_norm": r"Right Hippocampus ($V / \mathrm{eTIV}$)",
    "left_accumbens_area_norm": r"Left Accumbens ($V / \mathrm{eTIV}$)",
    "right_accumbens_area_norm": r"Right Accumbens ($V / \mathrm{eTIV}$)",
    "left_pallidum_norm": r"Left Pallidum ($V / \mathrm{eTIV}$)",
    "right_pallidum_norm": r"Right Pallidum ($V / \mathrm{eTIV}$)",
    "right_thalamus_norm": r"Right Thalamus ($V / \mathrm{eTIV}$)",
    "hippocampus_ai": r"Hippocampus Asymmetry Index ($\mathrm{AI}$)",
    "amygdala_ai": r"Amygdala Asymmetry Index ($\mathrm{AI}$)",
}

MODEL_ACADEMIC_LABELS: Final[dict[str, str]] = {
    "LogisticRegression": r"Logistic Regression ($L_2$ Regularised)",
    "DecisionTree(depth=3)": r"Constrained Decision Tree ($\mathrm{Depth}=3$)",
    "RandomForest": r"Random Forest Ensemble",
    "XGBoost": r"Gradient-Boosted Trees (XGBoost)",
    "IsolationForest": r"Isolation Forest (Unsupervised)",
}

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger: logging.Logger = logging.getLogger("FreeSurfer_ML_QC")

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.edgecolor": "#1F1F1F",
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "mathtext.fontset": "dejavuserif",
    }
)
warnings.filterwarnings("ignore", category=FutureWarning)


# -----------------------------------------------------------------------------
# Data Models and Output Schemas
# -----------------------------------------------------------------------------
class CrossValidationMetricRecord(TypedDict):
    model_identifier: str
    model_label: str
    metric_name: str
    metric_label: str
    mean_estimate: float
    ci_95_lower: float
    ci_95_upper: float
    number_of_folds: int


@dataclass(frozen=True)
class PipelineDirectories:
    root: Path
    figures: Path
    tables: Path

    @classmethod
    def initialize(cls, output_dir: Path) -> PipelineDirectories:
        dirs = cls(
            root=output_dir,
            figures=output_dir / "figures",
            tables=output_dir / "tables",
        )
        for directory in [dirs.root, dirs.figures, dirs.tables]:
            directory.mkdir(parents=True, exist_ok=True)
        return dirs


def format_feature_title(feature_name: str) -> str:
    """Formats column identifiers into clean publication-grade typography."""
    if feature_name in FEATURE_NAME_MAPPINGS:
        return FEATURE_NAME_MAPPINGS[feature_name]
    return (
        feature_name.replace("_norm", " (Norm)")
        .replace("_ai", " (AI)")
        .replace("_ratio", " Ratio")
        .replace("_fraction", " Fraction")
        .replace("_", " ")
        .title()
    )


# -----------------------------------------------------------------------------
# Core Predictive Pipeline Class
# -----------------------------------------------------------------------------
class FreeSurferMLQCPipeline:
    """
    Supervised and unsupervised classification framework for automated
    FreeSurfer quality assurance and workload triage.
    """

    def __init__(
        self,
        dataset_path: str | Path,
        output_directory: str | Path,
        n_splits: int = 5,
        n_repeats: int = 20,
        random_seed: int = RANDOM_SEED,
    ) -> None:
        self.dataset_path: Final[Path] = Path(dataset_path)
        self.directories: Final[PipelineDirectories] = PipelineDirectories.initialize(
            Path(output_directory)
        )
        self.n_splits: Final[int] = n_splits
        self.n_repeats: Final[int] = n_repeats
        self.random_seed: Final[int] = random_seed

        self.cohort_dataframe: pd.DataFrame = pd.DataFrame()
        self.predictor_names: list[str] = []
        self.features_matrix: np.ndarray = np.empty((0, 0), dtype=float)
        self.target_vector: np.ndarray = np.empty((0,), dtype=int)
        self.subject_identifiers: np.ndarray = np.empty((0,), dtype=object)

        self.cross_validation_results: list[CrossValidationMetricRecord] = []
        self.out_of_fold_probabilities: dict[str, np.ndarray] = {}
        self.top_performing_model_name: str = ""
        self.top_performing_model_pipeline: Pipeline | None = None

        self.threshold_bypass: float = 0.0
        self.threshold_high_risk: float = 0.0

    def load_and_curate_cohort(self) -> None:
        """Loads cohort CSV, normalizes boolean targets, and isolates predictors."""
        if not self.dataset_path.is_file():
            raise FileNotFoundError(f"Cohort CSV not located at: {self.dataset_path}")

        logger.info(f"Loading quality control data from: {self.dataset_path}")
        self.cohort_dataframe = pd.read_csv(self.dataset_path)

        if QC_TARGET_COLUMN not in self.cohort_dataframe.columns:
            raise KeyError(
                f"Required target '{QC_TARGET_COLUMN}' missing from source data."
            )

        target_series = self.cohort_dataframe[QC_TARGET_COLUMN]
        if pd.api.types.is_object_dtype(target_series) or pd.api.types.is_string_dtype(
            target_series
        ):
            bool_map: dict[str, bool] = {
                "true": True,
                "1": True,
                "1.0": True,
                "fail": True,
                "false": False,
                "0": False,
                "0.0": False,
                "pass": False,
            }
            clean_target = (
                target_series.astype(str).str.strip().str.lower().map(bool_map)
            )
            self.cohort_dataframe[QC_TARGET_COLUMN] = clean_target.fillna(False).astype(
                bool
            )
        else:
            self.cohort_dataframe[QC_TARGET_COLUMN] = target_series.astype(bool)

        numeric_columns = self.cohort_dataframe.select_dtypes(
            include=[np.number]
        ).columns.tolist()

        self.predictor_names = sorted(
            [
                col
                for col in numeric_columns
                if col.endswith(("_norm", "_ai", "_ratio", "_fraction"))
                or col in {"total_intracranial", "euler"}
            ]
        )

        self.features_matrix = self.cohort_dataframe[self.predictor_names].to_numpy(
            dtype=float
        )
        self.target_vector = (
            self.cohort_dataframe[QC_TARGET_COLUMN].to_numpy(dtype=bool).astype(int)
        )

        id_column = (
            "id"
            if "id" in self.cohort_dataframe.columns
            else self.cohort_dataframe.columns[0]
        )
        self.subject_identifiers = self.cohort_dataframe[id_column].to_numpy()

        n_pass = int((self.target_vector == 0).sum())
        n_fail = int((self.target_vector == 1).sum())
        logger.info(
            f"Cohort partitioned: {n_pass} Valid (Pass), {n_fail} Defective (Fail) "
            f"[Prevalence: {n_fail / len(self.target_vector):.2%}; Predictors: {len(self.predictor_names)}]"
        )

    def build_classifier_portfolio(self) -> dict[str, Pipeline]:
        """Constructs calibrated scikit-learn classification pipelines."""
        n_pass = int((self.target_vector == 0).sum())
        n_fail = int((self.target_vector == 1).sum())
        imbalance_ratio = (n_pass / n_fail) if n_fail > 0 else 1.0

        return {
            "LogisticRegression": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(
                            penalty="l2",
                            C=0.5,
                            class_weight="balanced",
                            max_iter=2000,
                            random_state=self.random_seed,
                        ),
                    ),
                ]
            ),
            "DecisionTree(depth=3)": Pipeline(
                [
                    (
                        "classifier",
                        DecisionTreeClassifier(
                            max_depth=3,
                            min_samples_leaf=5,
                            class_weight="balanced",
                            random_state=self.random_seed,
                        ),
                    )
                ]
            ),
            "RandomForest": Pipeline(
                [
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=500,
                            max_depth=5,
                            min_samples_leaf=3,
                            class_weight="balanced_subsample",
                            random_state=self.random_seed,
                            n_jobs=-1,
                        ),
                    )
                ]
            ),
            "XGBoost": Pipeline(
                [
                    (
                        "classifier",
                        XGBClassifier(
                            n_estimators=300,
                            max_depth=3,
                            learning_rate=0.05,
                            subsample=0.8,
                            colsample_bytree=0.7,
                            reg_lambda=2.0,
                            scale_pos_weight=imbalance_ratio,
                            eval_metric="logloss",
                            random_state=self.random_seed,
                            n_jobs=-1,
                        ),
                    )
                ]
            ),
        }

    @staticmethod
    def compute_bootstrap_confidence_interval(
        values: np.ndarray, n_bootstrap: int = 5000, seed: int = RANDOM_SEED
    ) -> tuple[float, float, float]:
        """Calculates 95% empirical percentile bootstrap confidence intervals."""
        cleaned_values = values[~np.isnan(values)]
        if len(cleaned_values) == 0:
            return (np.nan, np.nan, np.nan)

        rng = np.random.default_rng(seed)
        resampled_means = rng.choice(
            cleaned_values, size=(n_bootstrap, len(cleaned_values)), replace=True
        ).mean(axis=1)

        ci_lower, ci_upper = np.percentile(resampled_means, [2.5, 97.5])
        return (float(cleaned_values.mean()), float(ci_lower), float(ci_upper))

    def execute_cross_validation(self) -> pd.DataFrame:
        """Runs repeated stratified k-fold cross-validation across supervised models."""
        logger.info(
            f"Commencing Repeated Stratified CV ({self.n_splits} folds x {self.n_repeats} repeats "
            f"= {self.n_splits * self.n_repeats} total iterations)..."
        )
        models = self.build_classifier_portfolio()
        cv_sampler = RepeatedStratifiedKFold(
            n_splits=self.n_splits,
            n_repeats=self.n_repeats,
            random_state=self.random_seed,
        )

        n_samples = len(self.target_vector)
        oof_accumulators = {name: np.zeros(n_samples, dtype=float) for name in models}
        oof_counts = {name: np.zeros(n_samples, dtype=int) for name in models}

        metric_identifiers = [
            ("roc_auc", "ROC-AUC"),
            ("auprc", "AUPRC"),
            ("sensitivity", "Sensitivity (Nominal 0.5)"),
            ("specificity", "Specificity (Nominal 0.5)"),
            ("precision", "Precision (Nominal 0.5)"),
            ("f1", "F1 Score (Nominal 0.5)"),
        ]

        metric_records: list[CrossValidationMetricRecord] = []

        for model_name in models:
            logger.info(f"Evaluating model architecture: {model_name}")
            fold_performance: dict[str, list[float]] = {
                key: [] for key, _ in metric_identifiers
            }

            for train_idx, test_idx in cv_sampler.split(
                self.features_matrix, self.target_vector
            ):
                if self.target_vector[train_idx].sum() < 2:
                    continue

                active_pipeline = self.build_classifier_portfolio()[model_name]
                active_pipeline.fit(
                    self.features_matrix[train_idx], self.target_vector[train_idx]
                )

                predicted_probabilities = active_pipeline.predict_proba(
                    self.features_matrix[test_idx]
                )[:, 1]
                predicted_classes = (predicted_probabilities >= 0.5).astype(int)
                y_ground_truth = self.target_vector[test_idx]

                if len(np.unique(y_ground_truth)) < 2:
                    continue

                oof_accumulators[model_name][test_idx] += predicted_probabilities
                oof_counts[model_name][test_idx] += 1

                fold_performance["roc_auc"].append(
                    float(roc_auc_score(y_ground_truth, predicted_probabilities))
                )
                fold_performance["auprc"].append(
                    float(
                        average_precision_score(y_ground_truth, predicted_probabilities)
                    )
                )
                fold_performance["sensitivity"].append(
                    float(
                        recall_score(
                            y_ground_truth,
                            predicted_classes,
                            pos_label=1,
                            zero_division=0,
                        )
                    )
                )
                tn, fp, fn, tp = confusion_matrix(
                    y_ground_truth, predicted_classes, labels=[0, 1]
                ).ravel()
                fold_performance["specificity"].append(
                    float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan
                )
                fold_performance["precision"].append(
                    float(
                        precision_score(
                            y_ground_truth,
                            predicted_classes,
                            pos_label=1,
                            zero_division=0,
                        )
                    )
                )
                fold_performance["f1"].append(
                    float(
                        f1_score(
                            y_ground_truth,
                            predicted_classes,
                            pos_label=1,
                            zero_division=0,
                        )
                    )
                )

            for metric_key, metric_title in metric_identifiers:
                scores_array = np.array(fold_performance[metric_key], dtype=float)
                mean_val, ci_lo, ci_hi = self.compute_bootstrap_confidence_interval(
                    scores_array, seed=self.random_seed
                )
                metric_records.append(
                    CrossValidationMetricRecord(
                        model_identifier=model_name,
                        model_label=MODEL_ACADEMIC_LABELS.get(model_name, model_name),
                        metric_name=metric_key,
                        metric_label=metric_title,
                        mean_estimate=mean_val,
                        ci_95_lower=ci_lo,
                        ci_95_upper=ci_hi,
                        number_of_folds=len(scores_array[~np.isnan(scores_array)]),
                    )
                )

        # Average out-of-fold probabilities
        for model_name in models:
            self.out_of_fold_probabilities[model_name] = np.divide(
                oof_accumulators[model_name],
                oof_counts[model_name],
                out=np.full(n_samples, np.nan),
                where=oof_counts[model_name] > 0,
            )

        self.cross_validation_results = metric_records
        summary_df = pd.DataFrame(metric_records)
        summary_csv = self.directories.tables / "cv_metrics_summary.csv"
        summary_df.to_csv(summary_csv, index=False)
        logger.info(f"Cross-validated metric summaries saved to: {summary_csv}")

        # Determine top-performing model via mean ROC-AUC
        roc_rankings = summary_df[summary_df["metric_name"] == "roc_auc"].set_index(
            "model_identifier"
        )["mean_estimate"]
        self.top_performing_model_name = str(roc_rankings.idxmax())
        logger.info(
            f"Top model architecture selected by ROC-AUC: {self.top_performing_model_name} "
            f"({roc_rankings[self.top_performing_model_name]:.3f})"
        )

        # Fit top-performing model on full data for downstream attribution
        self.top_performing_model_pipeline = self.build_classifier_portfolio()[
            self.top_performing_model_name
        ]
        self.top_performing_model_pipeline.fit(self.features_matrix, self.target_vector)

        return summary_df

    def execute_unsupervised_anomaly_detection(self) -> tuple[float, float]:
        """Fits an unsupervised Isolation Forest on QC-Pass volumes as a label-free benchmark."""
        logger.info("Executing unsupervised anomaly baseline (Isolation Forest)...")
        mask_pass = self.target_vector == 0

        scaler = StandardScaler().fit(self.features_matrix[mask_pass])
        scaled_full = scaler.transform(self.features_matrix)
        scaled_pass = scaler.transform(self.features_matrix[mask_pass])

        isolation_forest = IsolationForest(
            n_estimators=500,
            contamination="auto",
            random_state=self.random_seed,
            n_jobs=-1,
        )
        isolation_forest.fit(scaled_pass)

        # Anomaly scoring: inverse score indicates anomaly severity
        anomaly_scores = -isolation_forest.score_samples(scaled_full)
        auroc = float(roc_auc_score(self.target_vector, anomaly_scores))
        auprc = float(average_precision_score(self.target_vector, anomaly_scores))

        logger.info(
            f"Isolation Forest (Pass-Trained Baseline): ROC-AUC = {auroc:.3f}, AUPRC = {auprc:.3f}"
        )

        self.out_of_fold_probabilities["IsolationForest"] = anomaly_scores
        return auroc, auprc

    def derive_operational_triage_tiers(self) -> dict[str, Any]:
        """
        Derives operational decision thresholds from out-of-fold probability
        distributions to balance manual workload reduction and diagnostic sensitivity.
        """
        logger.info("Deriving risk triage boundaries from out-of-fold probabilities...")
        oof_best = self.out_of_fold_probabilities[self.top_performing_model_name]
        valid_mask = ~np.isnan(oof_best)

        threshold_grid = np.linspace(0.0, 1.0, 501)
        sensitivities: list[float] = []
        specificities: list[float] = []

        for threshold in threshold_grid:
            predicted = (oof_best[valid_mask] >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(
                self.target_vector[valid_mask], predicted, labels=[0, 1]
            ).ravel()
            sensitivities.append(tp / (tp + fn) if (tp + fn) > 0 else np.nan)
            specificities.append(tn / (tn + fp) if (tn + fp) > 0 else np.nan)

        arr_spec = np.array(specificities)
        valid_thresholds = threshold_grid[arr_spec >= 0.85]

        # Tau Low: Minimum threshold retaining >= 85% specificity
        self.threshold_bypass = (
            float(valid_thresholds.min())
            if len(valid_thresholds) > 0
            else float(np.nanmedian(oof_best))
        )
        # Tau High: Top 5% risk tail (95th percentile)
        self.threshold_high_risk = float(np.nanpercentile(oof_best[valid_mask], 95))

        n_valid = int(valid_mask.sum())
        n_bypass = int((oof_best[valid_mask] < self.threshold_bypass).sum())
        n_review = int(
            (
                (oof_best[valid_mask] >= self.threshold_bypass)
                & (oof_best[valid_mask] < self.threshold_high_risk)
            ).sum()
        )
        n_high = int((oof_best[valid_mask] >= self.threshold_high_risk).sum())

        retained_sensitivity = float(
            recall_score(
                self.target_vector[valid_mask],
                (oof_best[valid_mask] >= self.threshold_bypass).astype(int),
                zero_division=0,
            )
        )

        triage_manifest = {
            "top_model_architecture": self.top_performing_model_name,
            "threshold_bypass_tau_low": self.threshold_bypass,
            "threshold_high_risk_tau_high": self.threshold_high_risk,
            "count_tier_1_bypass": n_bypass,
            "count_tier_2_manual_review": n_review,
            "count_tier_3_high_risk": n_high,
            "sensitivity_retained_above_tau_low": retained_sensitivity,
            "manual_workload_reduction_pct": 100.0 * (n_bypass / n_valid),
        }

        with open(self.directories.tables / "risk_tier_summary.json", "w") as json_file:
            json.dump(triage_manifest, json_file, indent=2)

        # Export individual tiered records
        def assign_tier(score: float) -> str:
            if np.isnan(score):
                return "Unknown"
            if score >= self.threshold_high_risk:
                return "Tier3_HighRisk"
            if score >= self.threshold_bypass:
                return "Tier2_ManualReview"
            return "Tier1_AutomatedBypass"

        export_df = pd.DataFrame(
            {
                "subject_id": self.subject_identifiers,
                "ground_truth_flag": self.target_vector,
                f"predicted_risk_{self.top_performing_model_name}": oof_best,
                "assigned_triage_tier": [assign_tier(s) for s in oof_best],
            }
        )
        for model_name, scores in self.out_of_fold_probabilities.items():
            export_df[f"oof_score_{model_name}"] = scores

        export_df.sort_values(
            by=f"predicted_risk_{self.top_performing_model_name}", ascending=False
        ).to_csv(
            self.directories.tables / "subject_risk_scores_ranked.csv", index=False
        )

        flagged_subjects = export_df[
            export_df["assigned_triage_tier"].isin(
                ["Tier2_ManualReview", "Tier3_HighRisk"]
            )
        ]
        flagged_subjects.to_csv(
            self.directories.tables / "prioritized_cohort_for_manual_review.csv",
            index=False,
        )
        logger.info(
            f"Triage boundaries established: tau_low={self.threshold_bypass:.3f}, "
            f"tau_high={self.threshold_high_risk:.3f} | Retained Sensitivity: {retained_sensitivity:.2%}"
        )

        return triage_manifest

    def render_discriminative_curves(self) -> None:
        """Renders cross-validated ROC and Precision-Recall trajectory curves."""
        logger.info("Plotting discrimination trajectories (ROC and PR curves)...")
        fig = plt.figure(figsize=(9.0, 4.0))
        ax_roc = fig.add_subplot(1, 2, 1)
        ax_pr = fig.add_subplot(1, 2, 2)

        models = self.build_classifier_portfolio()

        for model_name in models:
            scores = self.out_of_fold_probabilities.get(model_name)
            if scores is None:
                continue
            valid_mask = ~np.isnan(scores)
            if len(np.unique(self.target_vector[valid_mask])) < 2:
                continue

            model_display_name = MODEL_ACADEMIC_LABELS.get(model_name, model_name)
            RocCurveDisplay.from_predictions(
                y_true=self.target_vector[valid_mask],
                y_pred=scores[valid_mask],
                name=model_display_name,
                ax=ax_roc,
                linewidth=1.1,
            )
            PrecisionRecallDisplay.from_predictions(
                y_true=self.target_vector[valid_mask],
                y_pred=scores[valid_mask],
                name=model_display_name,
                ax=ax_pr,
                linewidth=1.1,
            )

        ax_roc.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.7)
        ax_roc.set_title(
            r"$\bf{A.}$ Receiver Operating Characteristic", loc="left", pad=10
        )
        ax_roc.set_xlabel("1 - Specificity (False Positive Rate)")
        ax_roc.set_ylabel("Sensitivity (True Positive Rate)")
        ax_roc.legend(frameon=False, loc="lower right", fontsize=7.5)

        base_prevalence = float(self.target_vector.sum() / len(self.target_vector))
        ax_pr.axhline(
            base_prevalence,
            color="gray",
            linestyle=":",
            linewidth=0.9,
            label=f"Baseline Prevalence ({base_prevalence:.1%})",
        )
        ax_pr.set_title(r"$\bf{B.}$ Precision-Recall Trajectory", loc="left", pad=10)
        ax_pr.set_xlabel("Sensitivity (Recall)")
        ax_pr.set_ylabel("Precision (Positive Predictive Value)")
        ax_pr.legend(frameon=False, loc="upper right", fontsize=7.5)

        fig.savefig(self.directories.figures / "fig3_roc_pr_trajectories.png")
        plt.close(fig)

    def render_calibration_diagnostics(self) -> None:
        """Plots probability calibration curves for the top-performing architecture."""
        logger.info("Rendering posterior probability calibration diagnostics...")
        oof_best = self.out_of_fold_probabilities[self.top_performing_model_name]
        valid_mask = ~np.isnan(oof_best)

        fraction_of_positives, mean_predicted_value = calibration_curve(
            self.target_vector[valid_mask],
            oof_best[valid_mask],
            n_bins=5,
            strategy="quantile",
        )

        fig = plt.figure(figsize=(4.5, 4.0))
        ax = fig.add_subplot(1, 1, 1)

        model_label = MODEL_ACADEMIC_LABELS.get(
            self.top_performing_model_name, self.top_performing_model_name
        )
        ax.plot(
            mean_predicted_value,
            fraction_of_positives,
            "s-",
            color=PALETTE_COLOR_FAIL,
            linewidth=1.2,
            label=model_label,
        )
        ax.plot(
            [0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.7, label="Ideal Calibration"
        )

        ax.set_xlabel(r"Mean Predicted Posterior Probability $\hat{P}(\mathrm{Fail})$")
        ax.set_ylabel(r"Observed Quality Failure Rate")
        ax.set_title(
            r"$\bf{A.}$ Posterior Calibration Curve",
            loc="left",
            pad=10,
        )
        ax.legend(frameon=False, loc="best")
        fig.savefig(self.directories.figures / "fig5a_calibration_curve.png")
        plt.close(fig)

    def render_risk_score_distributions(self) -> None:
        """Visualizes risk probability density distributions stratified by ground truth."""
        logger.info("Plotting risk score distributions and triage thresholds...")
        oof_best = self.out_of_fold_probabilities[self.top_performing_model_name]
        valid_mask = ~np.isnan(oof_best)

        fig = plt.figure(figsize=(6.0, 4.2))
        ax = fig.add_subplot(1, 1, 1)

        for flag_value, label_str in [(0, LABEL_PASS), (1, LABEL_FAIL)]:
            class_mask = valid_mask & (self.target_vector == flag_value)
            ax.hist(
                oof_best[class_mask],
                bins=25,
                alpha=0.55,
                density=True,
                color=GROUP_PALETTE[flag_value],
                label=label_str,
                edgecolor="none",
            )

        ax.axvline(
            self.threshold_bypass,
            color="#D97706",
            linestyle="--",
            linewidth=1.1,
            label=rf"$\tau_{{\mathrm{{low}}}} = {self.threshold_bypass:.3f}$ (Bypass)",
        )
        ax.axvline(
            self.threshold_high_risk,
            color=PALETTE_COLOR_FAIL,
            linestyle="-.",
            linewidth=1.1,
            label=rf"$\tau_{{\mathrm{{high}}}} = {self.threshold_high_risk:.3f}$ (High Risk)",
        )

        ax.set_xlabel(r"Out-of-Fold Predicted Probability $\hat{P}(\mathrm{Fail})$")
        ax.set_ylabel("Empirical Density")
        ax.set_title(
            r"$\bf{B.}$ Risk Density Distribution and Triage Boundaries",
            loc="left",
            pad=10,
        )
        ax.legend(frameon=False, loc="upper right")
        fig.savefig(self.directories.figures / "fig5b_risk_density_distribution.png")
        plt.close(fig)

    def render_triage_confusion_matrix(self) -> None:
        """Renders the confusion matrix for the binary bypass versus review triage decision."""
        logger.info("Rendering operational triage confusion matrix...")
        oof_best = self.out_of_fold_probabilities[self.top_performing_model_name]
        valid_mask = ~np.isnan(oof_best)

        # Binary decision: 0 = Bypass (Tier 1), 1 = Flagged for Review (Tiers 2 & 3)
        triage_predictions = (oof_best[valid_mask] >= self.threshold_bypass).astype(int)
        conf_mat = confusion_matrix(
            self.target_vector[valid_mask], triage_predictions, labels=[0, 1]
        )

        fig = plt.figure(figsize=(4.0, 3.6))
        ax = fig.add_subplot(1, 1, 1)
        cax = ax.imshow(conf_mat, cmap="Blues", interpolation="nearest")

        for (row_idx, col_idx), count in np.ndenumerate(conf_mat):
            text_color = "white" if count > (conf_mat.max() / 2) else "#222222"
            ax.text(
                col_idx,
                row_idx,
                f"{count}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=11,
                fontweight="bold",
            )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(
            [r"Bypass ($\mathrm{Tier\ 1}$)", r"Flagged ($\mathrm{Tier\ 2/3}$)"]
        )
        ax.set_yticklabels([LABEL_PASS, LABEL_FAIL])
        ax.set_xlabel("Automated Triage Routing")
        ax.set_ylabel("Expert Consensus Ground Truth")
        ax.set_title(
            r"$\bf{C.}$ Triage Routing Matrix at $\tau_{\mathrm{low}}$",
            loc="left",
            pad=10,
        )

        fig.colorbar(cax, fraction=0.046, pad=0.04)
        fig.savefig(self.directories.figures / "fig5c_confusion_matrix_triage.png")
        plt.close(fig)

    def compute_and_render_shap_attributions(self) -> None:
        """Extracts and visualizes TreeSHAP feature attributions for ensemble models."""
        if shap is None or self.top_performing_model_pipeline is None:
            logger.info(
                "SHAP module unavailable or model uninitialized. Skipping SHAP."
            )
            return

        logger.info(
            f"Computing SHAP attributions for top model: {self.top_performing_model_name}..."
        )
        classifier_step = self.top_performing_model_pipeline.named_steps["classifier"]

        if "scaler" in self.top_performing_model_pipeline.named_steps:
            transformed_features = self.top_performing_model_pipeline.named_steps[
                "scaler"
            ].transform(self.features_matrix)
        else:
            transformed_features = self.features_matrix

        formatted_feature_names = [
            format_feature_title(col) for col in self.predictor_names
        ]

        try:
            if self.top_performing_model_name in (
                "RandomForest",
                "XGBoost",
                "DecisionTree(depth=3)",
            ):
                explainer = shap.TreeExplainer(classifier_step)
                raw_shap = explainer.shap_values(transformed_features)

                if isinstance(raw_shap, list):
                    shap_matrix = raw_shap[1]
                elif hasattr(raw_shap, "ndim") and raw_shap.ndim == 3:
                    shap_matrix = raw_shap[:, :, 1]
                else:
                    shap_matrix = raw_shap
            else:
                explainer = shap.LinearExplainer(classifier_step, transformed_features)
                shap_matrix = explainer.shap_values(transformed_features)

            fig = plt.figure(figsize=(7.5, 6.0))
            shap.summary_plot(
                shap_matrix,
                transformed_features,
                feature_names=formatted_feature_names,
                show=False,
                max_display=15,
            )
            plt.title(
                r"$\bf{A.}$ Morphometric SHAP Attribution Signatures",
                loc="left",
                pad=10,
                fontsize=9.5,
            )
            fig.savefig(self.directories.figures / "fig4_shap_attribution_summary.png")
            plt.close(fig)

            # Export feature importance table
            mean_abs_shap = pd.DataFrame(
                {
                    "predictor_name": self.predictor_names,
                    "feature_label": formatted_feature_names,
                    "mean_absolute_shap": np.abs(shap_matrix).mean(axis=0),
                }
            ).sort_values("mean_absolute_shap", ascending=False)

            shap_csv = self.directories.tables / "shap_feature_importance.csv"
            mean_abs_shap.to_csv(shap_csv, index=False)

            # Export LaTeX view
            latex_shap_path = self.directories.tables / "shap_importance_top10.tex"
            latex_view = mean_abs_shap.head(10)[
                ["feature_label", "mean_absolute_shap"]
            ].copy()
            latex_view.columns = ["Morphometric Indicator", r"Mean $|\mathrm{SHAP}|$"]
            latex_view.to_latex(
                latex_shap_path,
                index=False,
                escape=False,
                float_format="%.4f",
            )
            logger.info(f"SHAP importance outputs exported to: {shap_csv}")
        except Exception as error:  # noqa: BLE001
            logger.warning(
                f"SHAP extraction interrupted due to internal error: {error}"
            )

    def export_publication_tables(self) -> None:
        """Generates LaTeX tables of cross-validation benchmark statistics."""
        logger.info("Generating publication-ready LaTeX tables...")
        if not self.cross_validation_results:
            return

        raw_df = pd.DataFrame(self.cross_validation_results)
        latex_output_path = self.directories.tables / "table2_model_performance.tex"

        models_order = [
            "LogisticRegression",
            "DecisionTree(depth=3)",
            "RandomForest",
            "XGBoost",
        ]

        table_rows: list[dict[str, str]] = []
        for model_id in models_order:
            sub = raw_df[raw_df["model_identifier"] == model_id].set_index(
                "metric_name"
            )
            if sub.empty:
                continue

            row_dict: dict[str, str] = {
                "Model Architecture": MODEL_ACADEMIC_LABELS.get(model_id, model_id)
            }

            roc_row = sub.loc["roc_auc"]
            row_dict["ROC-AUC (95% CI)"] = (
                f"{roc_row['mean_estimate']:.3f} [{roc_row['ci_95_lower']:.3f}, {roc_row['ci_95_upper']:.3f}]"
            )

            pr_row = sub.loc["auprc"]
            row_dict["AUPRC"] = f"{pr_row['mean_estimate']:.3f}"

            sens_row = sub.loc["sensitivity"]
            row_dict["Sensitivity"] = f"{sens_row['mean_estimate']:.3f}"

            spec_row = sub.loc["specificity"]
            row_dict["Specificity"] = f"{spec_row['mean_estimate']:.3f}"

            prec_row = sub.loc["precision"]
            row_dict["Precision"] = f"{prec_row['mean_estimate']:.3f}"

            f1_row = sub.loc["f1"]
            row_dict["F1 Score"] = f"{f1_row['mean_estimate']:.3f}"

            table_rows.append(row_dict)

        formatted_df = pd.DataFrame(table_rows)
        formatted_df.to_latex(
            latex_output_path,
            index=False,
            escape=False,
        )
        logger.info(f"Model benchmark LaTeX table saved to: {latex_output_path}")

    def execute_analytical_pipeline(self) -> None:
        """Orchestrates end-to-end training, validation, triage, and visual reporting."""
        self.load_and_curate_cohort()
        self.execute_cross_validation()
        self.execute_unsupervised_anomaly_detection()
        self.derive_operational_triage_tiers()
        self.render_discriminative_curves()
        self.render_calibration_diagnostics()
        self.render_risk_score_distributions()
        self.render_triage_confusion_matrix()
        self.compute_and_render_shap_attributions()
        self.export_publication_tables()
        logger.info(
            f"Predictive pipeline complete. All artifacts generated in: {self.directories.root.resolve()}"
        )


# -----------------------------------------------------------------------------
# CLI Entry Point
# -----------------------------------------------------------------------------
def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FreeSurfer Quality Control Predictive Risk-Scoring Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Path to the cohort morphometric feature table (CSV).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("qc_ml_outputs"),
        help="Directory where publication figures and summary tables will be saved.",
    )
    parser.add_argument(
        "--splits",
        type=int,
        default=5,
        help="Number of cross-validation folds per repeat.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=20,
        help="Number of repeated cross-validation samplings.",
    )
    return parser


def main() -> None:
    arguments = build_argument_parser().parse_args()
    pipeline = FreeSurferMLQCPipeline(
        dataset_path=arguments.csv,
        output_directory=arguments.out,
        n_splits=arguments.splits,
        n_repeats=arguments.repeats,
        random_seed=RANDOM_SEED,
    )
    pipeline.execute_analytical_pipeline()


if __name__ == "__main__":
    main()
