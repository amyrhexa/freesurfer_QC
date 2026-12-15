"""
Quantitative Morphometric Quality Control (QC) Assessment Pipeline for FreeSurfer.

Evaluates structural parcellations, topological integrity metrics, and allometric
scaling distributions between visually certified (Pass) and defective (Fail)
reconstructions using robust non-parametric hypothesis testing and multivariate
manifold embeddings.
"""

from __future__ import annotations

import argparse
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypedDict

import matplotlib

matplotlib.use("Agg")  # Enforce headless rendering; suppresses Wayland/Qt warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

try:
    import umap
except ImportError:
    umap = None

# -----------------------------------------------------------------------------
# Global Typography, Palette, and Scientific Style Configurations
# -----------------------------------------------------------------------------
RANDOM_SEED: Final[int] = 42
QC_TARGET_COLUMN: Final[str] = "vQV_flag"

PALETTE_COLOR_PASS: Final[str] = "#2E6171"
PALETTE_COLOR_FAIL: Final[str] = "#B84A39"

# Handles native booleans, string coercions from Seaborn, and numeric flags
GROUP_PALETTE: Final[dict[bool | str | int, str]] = {
    False: PALETTE_COLOR_PASS,
    True: PALETTE_COLOR_FAIL,
    "False": PALETTE_COLOR_PASS,
    "True": PALETTE_COLOR_FAIL,
    0: PALETTE_COLOR_PASS,
    1: PALETTE_COLOR_FAIL,
    "0": PALETTE_COLOR_PASS,
    "1": PALETTE_COLOR_FAIL,
}

LABEL_PASS: Final[str] = "Pass"
LABEL_FAIL: Final[str] = "Defective (Fail)"
GROUP_LABELS: Final[dict[bool, str]] = {
    False: LABEL_PASS,
    True: LABEL_FAIL,
}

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
    "left_hippocampus_norm": r"Left Hippocampus ($V / \mathrm{eTIV}$)",
    "right_hippocampus_norm": r"Right Hippocampus ($V / \mathrm{eTIV}$)",
    "left_accumbens_area_norm": r"Left Accumbens ($V / \mathrm{eTIV}$)",
    "right_accumbens_area_norm": r"Right Accumbens ($V / \mathrm{eTIV}$)",
    "hippocampus_ai": r"Hippocampus Asymmetry Index ($\mathrm{AI}$)",
    "amygdala_ai": r"Amygdala Asymmetry Index ($\mathrm{AI}$)",
}

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger: logging.Logger = logging.getLogger("FreeSurfer_QC_Pipeline")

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
class UnivariateRecord(TypedDict):
    feature_identifier: str
    feature_label: str
    mean_qc_pass: float
    std_qc_pass: float
    mean_qc_fail: float
    std_qc_fail: float
    median_qc_pass: float
    iqr_qc_pass: float
    median_qc_fail: float
    iqr_qc_fail: float
    cohens_d: float
    abs_cohens_d: float
    rank_biserial_r: float
    mann_whitney_u: float
    p_value_raw: float


@dataclass(frozen=True)
class PipelineDirectories:
    root: Path
    distributions: Path
    hypothesis_testing: Path
    manifold_projections: Path
    allometry_and_scaling: Path
    summary_tables: Path

    @classmethod
    def initialize(cls, output_dir: Path) -> PipelineDirectories:
        dirs = cls(
            root=output_dir,
            distributions=output_dir / "distributions",
            hypothesis_testing=output_dir / "hypothesis_testing",
            manifold_projections=output_dir / "manifold_projections",
            allometry_and_scaling=output_dir / "allometry_and_scaling",
            summary_tables=output_dir / "summary_tables",
        )
        for directory in [
            dirs.root,
            dirs.distributions,
            dirs.hypothesis_testing,
            dirs.manifold_projections,
            dirs.allometry_and_scaling,
            dirs.summary_tables,
        ]:
            directory.mkdir(parents=True, exist_ok=True)
        return dirs


def format_feature_title(feature_name: str) -> str:
    """Transforms raw morphometric column names into LaTeX-ready descriptions."""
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
# Core Quality Control Pipeline
# -----------------------------------------------------------------------------
class FreeSurferQCAnalyzer:
    """
    Automated statistical evaluator for FreeSurfer morphological outputs,
    quantifying systematic reconstruction variations across visual QC outcomes.
    """

    def __init__(self, dataset_path: str | Path, output_directory: str | Path) -> None:
        self.dataset_path: Final[Path] = Path(dataset_path)
        self.directories: Final[PipelineDirectories] = PipelineDirectories.initialize(
            Path(output_directory)
        )
        self.sample_metadata: pd.DataFrame = pd.DataFrame()
        self.morphometric_features: list[str] = []
        self.statistical_summary: pd.DataFrame = pd.DataFrame()

    def load_and_curate_cohort(self) -> None:
        """Loads and canonicalizes quality labels and filters predictor variables."""
        if not self.dataset_path.is_file():
            raise FileNotFoundError(f"Dataset not located at: {self.dataset_path}")

        logger.info(f"Importing cohort from: {self.dataset_path}")
        self.sample_metadata = pd.read_csv(self.dataset_path)

        if QC_TARGET_COLUMN not in self.sample_metadata.columns:
            raise KeyError(
                f"Ground-truth flag '{QC_TARGET_COLUMN}' missing from source dataset."
            )

        target_series = self.sample_metadata[QC_TARGET_COLUMN]
        if pd.api.types.is_object_dtype(target_series) or pd.api.types.is_string_dtype(
            target_series
        ):
            mapping: dict[str, bool] = {
                "true": True,
                "1": True,
                "1.0": True,
                "fail": True,
                "false": False,
                "0": False,
                "0.0": False,
                "pass": False,
            }
            standardized = (
                target_series.astype(str).str.strip().str.lower().map(mapping)
            )
            self.sample_metadata[QC_TARGET_COLUMN] = standardized.fillna(False).astype(
                bool
            )
        else:
            self.sample_metadata[QC_TARGET_COLUMN] = target_series.astype(bool)

        n_pass: int = int((~self.sample_metadata[QC_TARGET_COLUMN]).sum())
        n_fail: int = int(self.sample_metadata[QC_TARGET_COLUMN].sum())
        logger.info(
            f"Cohort partitioned: {n_pass} Valid (Pass), {n_fail} Defective (Fail) "
            f"[Failure prevalence: {n_fail / len(self.sample_metadata):.2%}]"
        )

        numeric_columns = self.sample_metadata.select_dtypes(
            include=[np.number]
        ).columns.tolist()

        self.morphometric_features = sorted(
            [
                col
                for col in numeric_columns
                if col.endswith(("_norm", "_ai", "_ratio", "_fraction"))
                or col in {"total_intracranial", "euler"}
            ]
        )
        logger.info(
            f"Extracted {len(self.morphometric_features)} normalized morphometric indicators."
        )

    def compute_group_divergence_statistics(self) -> pd.DataFrame:
        """
        Executes parametric and rank-based univariate hypothesis tests,
        calculating effect sizes (Cohen's d, Rank-Biserial r) and Benjamini-Hochberg FDR.
        """
        logger.info("Executing univariate divergence testing across QC partitions...")
        records: list[UnivariateRecord] = []

        mask_pass = (~self.sample_metadata[QC_TARGET_COLUMN]).to_numpy(dtype=bool)
        mask_fail = self.sample_metadata[QC_TARGET_COLUMN].to_numpy(dtype=bool)

        for feature in self.morphometric_features:
            values_pass = (
                self.sample_metadata.loc[mask_pass, feature]
                .dropna()
                .to_numpy(dtype=float)
            )
            values_fail = (
                self.sample_metadata.loc[mask_fail, feature]
                .dropna()
                .to_numpy(dtype=float)
            )

            n_p, n_f = len(values_pass), len(values_fail)
            if n_p < 2 or n_f < 2:
                continue

            mean_p, std_p = (
                float(np.mean(values_pass)),
                float(np.std(values_pass, ddof=1)),
            )
            mean_f, std_f = (
                float(np.mean(values_fail)),
                float(np.std(values_fail, ddof=1)),
            )

            med_p = float(np.median(values_pass))
            med_f = float(np.median(values_fail))
            iqr_p = float(stats.iqr(values_pass))
            iqr_f = float(stats.iqr(values_fail))

            degrees_of_freedom = n_p + n_f - 2
            pooled_variance = (
                (n_p - 1) * (std_p**2) + (n_f - 1) * (std_f**2)
            ) / degrees_of_freedom
            pooled_std = float(np.sqrt(pooled_variance))

            cohens_d = (mean_f - mean_p) / pooled_std if pooled_std > 0 else 0.0

            mw_res = stats.mannwhitneyu(
                values_fail, values_pass, alternative="two-sided"
            )
            u_stat = float(mw_res.statistic)
            p_val = float(mw_res.pvalue)

            rank_biserial = float(1.0 - (2.0 * u_stat) / (n_p * n_f))

            records.append(
                UnivariateRecord(
                    feature_identifier=feature,
                    feature_label=format_feature_title(feature),
                    mean_qc_pass=mean_p,
                    std_qc_pass=std_p,
                    mean_qc_fail=mean_f,
                    std_qc_fail=std_f,
                    median_qc_pass=med_p,
                    iqr_qc_pass=iqr_p,
                    median_qc_fail=med_f,
                    iqr_qc_fail=iqr_f,
                    cohens_d=cohens_d,
                    abs_cohens_d=abs(cohens_d),
                    rank_biserial_r=rank_biserial,
                    mann_whitney_u=u_stat,
                    p_value_raw=p_val,
                )
            )

        summary_df = pd.DataFrame(records)

        if not summary_df.empty:
            raw_p_values = summary_df["p_value_raw"].to_numpy(dtype=float)
            _, fdr_corrected_p, _, _ = multipletests(
                raw_p_values, alpha=0.05, method="fdr_bh"
            )
            p_fdr_arr = np.asarray(fdr_corrected_p, dtype=float)
            summary_df["p_value_fdr"] = p_fdr_arr
            summary_df["neg_log10_padj"] = -np.log10(np.clip(p_fdr_arr, 1e-300, 1.0))
            summary_df = summary_df.sort_values(
                by="abs_cohens_d", ascending=False
            ).reset_index(drop=True)

        summary_csv = (
            self.directories.summary_tables / "univariate_morphometric_qc_metrics.csv"
        )
        summary_df.to_csv(summary_csv, index=False)

        latex_export_path = (
            self.directories.summary_tables / "top_discriminative_markers.tex"
        )
        latex_view = summary_df.head(10)[
            [
                "feature_label",
                "mean_qc_pass",
                "mean_qc_fail",
                "cohens_d",
                "p_value_raw",
                "p_value_fdr",
            ]
        ].copy()
        latex_view.columns = [
            "Morphometric Feature",
            r"Mean$_{\text{Pass}}$",
            r"Mean$_{\text{Fail}}$",
            r"Cohen's $d$",
            r"$p_{\text{raw}}$",
            r"$p_{\text{FDR}}$",
        ]
        latex_view.to_latex(
            latex_export_path,
            index=False,
            escape=False,
            float_format="%.4f",
        )

        logger.info(f"Univariate statistics saved to: {summary_csv}")
        self.statistical_summary = summary_df
        return summary_df

    def render_statistical_effect_profiles(self) -> None:
        """Visualizes ranked standardized effect sizes and volcanic significance profiles."""
        if self.statistical_summary.empty:
            logger.warning("Statistical summary empty. Skipping effect visualization.")
            return

        top_k = min(20, len(self.statistical_summary))
        top_cohort = self.statistical_summary.head(top_k).sort_values("cohens_d")

        fig, ax = plt.subplots(figsize=(6.5, 6))
        d_scores = top_cohort["cohens_d"].to_numpy(dtype=float)
        bar_colors = [
            PALETTE_COLOR_FAIL if val > 0 else PALETTE_COLOR_PASS for val in d_scores
        ]

        y_positions = np.arange(len(top_cohort))
        ax.barh(y_positions, d_scores, color=bar_colors, height=0.65, alpha=0.85)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(top_cohort["feature_label"])
        ax.axvline(0, color="#1A1A1A", linestyle="-", linewidth=0.8)
        ax.grid(axis="x", linestyle="--", alpha=0.3)

        ax.set_xlabel(r"Standardized Effect Size (Cohen's $d$)")
        ax.set_title(
            r"$\bf{A.}$ Morphometric Divergence Between QC Status Groups",
            loc="left",
            pad=10,
        )

        for idx, val in enumerate(d_scores):
            horizontal_offset = 0.04 if val >= 0 else -0.04
            text_align = "left" if val >= 0 else "right"
            ax.text(
                val + horizontal_offset,
                idx,
                f"{val:+.2f}",
                va="center",
                ha=text_align,
                fontsize=7.5,
                color="#222222",
            )

        legend_elements = [
            Patch(
                facecolor=PALETTE_COLOR_FAIL,
                label="Elevated in Defective Reconstructions",
            ),
            Patch(
                facecolor=PALETTE_COLOR_PASS,
                label="Reduced in Defective Reconstructions",
            ),
        ]
        ax.legend(handles=legend_elements, loc="lower right", frameon=False)
        fig.savefig(
            self.directories.hypothesis_testing / "cohens_d_morphometric_forest.png"
        )
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        d_all = self.statistical_summary["cohens_d"].to_numpy(dtype=float)
        log_p = self.statistical_summary["neg_log10_padj"].to_numpy(dtype=float)
        fdr_sig = self.statistical_summary["p_value_fdr"].to_numpy(dtype=float) < 0.05

        ax.scatter(
            d_all[~fdr_sig],
            log_p[~fdr_sig],
            c="#7F8C8D",
            alpha=0.45,
            s=25,
            edgecolors="none",
            label=r"FDR $q \geq 0.05$",
        )
        ax.scatter(
            d_all[fdr_sig],
            log_p[fdr_sig],
            c=PALETTE_COLOR_FAIL,
            alpha=0.85,
            s=35,
            edgecolors="none",
            label=r"FDR $q < 0.05$",
        )

        ax.axhline(-np.log10(0.05), color="#C0392B", linestyle=":", linewidth=0.85)
        ax.text(
            ax.get_xlim()[0] * 0.95,
            -np.log10(0.05) + 0.1,
            r"$q = 0.05$",
            color="#C0392B",
            fontsize=7.5,
        )

        ax.set_xlabel(r"Standardized Difference (Cohen's $d$)")
        ax.set_ylabel(r"$-\log_{10}(p_{\mathrm{FDR}})$")
        ax.set_title(
            r"$\bf{B.}$ Univariate Significance Profile vs Effect Size",
            loc="left",
            pad=10,
        )
        ax.legend(loc="upper left", frameon=False)

        for _, top_feature in self.statistical_summary.head(5).iterrows():
            ax.annotate(
                str(top_feature["feature_label"]),
                xy=(
                    float(top_feature["cohens_d"]),
                    float(top_feature["neg_log10_padj"]),
                ),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=6.5,
                alpha=0.9,
            )

        fig.savefig(
            self.directories.hypothesis_testing / "volcano_significance_profile.png"
        )
        plt.close(fig)

    def render_morphometric_distributions(self, top_k_features: int = 6) -> None:
        """Renders hybrid distributions (KDE, Boxplot, Scatter) for top discriminators."""
        if self.statistical_summary.empty:
            return

        top_candidates = self.statistical_summary.head(top_k_features)

        for _, row in top_candidates.iterrows():
            feat: str = str(row["feature_identifier"])
            label: str = str(row["feature_label"])

            fig = plt.figure(figsize=(7.5, 3.2))
            gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0])
            ax_dist = fig.add_subplot(gs[0, 0])
            ax_box = fig.add_subplot(gs[0, 1])

            for flag_val, group_name in [(False, LABEL_PASS), (True, LABEL_FAIL)]:
                data_subset = self.sample_metadata.loc[
                    self.sample_metadata[QC_TARGET_COLUMN] == flag_val, feat
                ].dropna()
                sns.kdeplot(
                    x=data_subset.to_numpy(dtype=float),
                    ax=ax_dist,
                    color=GROUP_PALETTE[flag_val],
                    label=group_name,
                    fill=True,
                    alpha=0.25,
                    linewidth=1.2,
                )
            ax_dist.set_xlabel(label)
            ax_dist.set_ylabel("Kernel Density")
            ax_dist.set_title("Probability Density", loc="left", fontsize=9)
            ax_dist.legend(frameon=False, loc="best")

            sns.boxplot(
                data=self.sample_metadata,
                x=QC_TARGET_COLUMN,
                y=feat,
                hue=QC_TARGET_COLUMN,
                legend=False,
                ax=ax_box,
                palette=GROUP_PALETTE,
                width=0.3,
                fliersize=0,
                boxprops={"alpha": 0.7},
                linewidth=0.8,
            )
            sns.stripplot(
                data=self.sample_metadata,
                x=QC_TARGET_COLUMN,
                y=feat,
                hue=QC_TARGET_COLUMN,
                legend=False,
                ax=ax_box,
                palette=GROUP_PALETTE,
                alpha=0.45,
                size=3.5,
                jitter=0.18,
            )

            ax_box.set_xticks([0, 1])
            ax_box.set_xticklabels([LABEL_PASS, LABEL_FAIL])
            ax_box.set_xlabel("Reconstruction Outcome")
            ax_box.set_ylabel(label)
            ax_box.set_title("Sample Dispersion", loc="left", fontsize=9)

            fig.suptitle(f"Morphometric Profile: {label}", fontsize=10, y=1.03)
            fig.savefig(self.directories.distributions / f"distribution_{feat}.png")
            plt.close(fig)

    def render_multivariate_manifolds(self) -> None:
        """Projects morphometric spaces into lower dimensions using PCA and UMAP embeddings."""
        logger.info("Computing multivariate manifold projections (PCA, UMAP)...")

        feature_matrix = self.sample_metadata[self.morphometric_features].to_numpy()
        imputed_matrix = SimpleImputer(strategy="median").fit_transform(feature_matrix)
        scaled_matrix = StandardScaler().fit_transform(imputed_matrix)

        pca_model = PCA(n_components=2, random_state=RANDOM_SEED)
        pc_coordinates = pca_model.fit_transform(scaled_matrix)
        variance_explained = pca_model.explained_variance_ratio_ * 100

        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        mask_pass = (~self.sample_metadata[QC_TARGET_COLUMN]).to_numpy(dtype=bool)
        mask_fail = self.sample_metadata[QC_TARGET_COLUMN].to_numpy(dtype=bool)

        ax.scatter(
            pc_coordinates[mask_pass, 0],
            pc_coordinates[mask_pass, 1],
            c=PALETTE_COLOR_PASS,
            alpha=0.6,
            s=22,
            edgecolors="none",
            label=LABEL_PASS,
        )
        ax.scatter(
            pc_coordinates[mask_fail, 0],
            pc_coordinates[mask_fail, 1],
            c=PALETTE_COLOR_FAIL,
            alpha=0.85,
            s=32,
            edgecolors="#222222",
            linewidth=0.4,
            label=LABEL_FAIL,
        )

        ax.set_xlabel(f"Principal Component 1 ({variance_explained[0]:.1f}% Variance)")
        ax.set_ylabel(f"Principal Component 2 ({variance_explained[1]:.1f}% Variance)")
        ax.set_title(
            r"$\bf{A.}$ Principal Component Orthogonal Decomposition",
            loc="left",
            pad=10,
        )
        ax.legend(frameon=False, loc="best")
        fig.savefig(
            self.directories.manifold_projections / "pca_orthogonal_decomposition.png"
        )
        plt.close(fig)

        if umap is not None:
            logger.info(
                "UMAP implementation identified. Executing non-linear embedding..."
            )
            umap_reducer = umap.UMAP(
                n_neighbors=25, min_dist=0.3, random_state=RANDOM_SEED
            )
            umap_coordinates: np.ndarray = np.asarray(
                umap_reducer.fit_transform(scaled_matrix), dtype=np.float64
            )

            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            ax.scatter(
                umap_coordinates[mask_pass, 0],
                umap_coordinates[mask_pass, 1],
                c=PALETTE_COLOR_PASS,
                alpha=0.6,
                s=22,
                edgecolors="none",
                label=LABEL_PASS,
            )
            ax.scatter(
                umap_coordinates[mask_fail, 0],
                umap_coordinates[mask_fail, 1],
                c=PALETTE_COLOR_FAIL,
                alpha=0.85,
                s=32,
                edgecolors="#222222",
                linewidth=0.4,
                label=LABEL_FAIL,
            )

            ax.set_xlabel("UMAP Dimension 1")
            ax.set_ylabel("UMAP Dimension 2")
            ax.set_title(
                r"$\bf{B.}$ Non-Linear UMAP Manifold Embedding", loc="left", pad=10
            )
            ax.legend(frameon=False, loc="best")
            fig.savefig(
                self.directories.manifold_projections / "umap_manifold_embedding.png"
            )
            plt.close(fig)

    def render_allometric_and_topological_diagnostics(self) -> None:
        """Assesses reconstruction topology (Euler number) and volumetric scaling interactions."""
        logger.info(
            "Evaluating allometric trajectories and surface topology metrics..."
        )

        euler_identifiers = [
            col for col in self.sample_metadata.columns if "euler" in col.lower()
        ]
        if euler_identifiers:
            euler_column = euler_identifiers[0]
            fig, ax = plt.subplots(figsize=(4.5, 4))
            sns.boxplot(
                data=self.sample_metadata,
                x=QC_TARGET_COLUMN,
                y=euler_column,
                hue=QC_TARGET_COLUMN,
                legend=False,
                ax=ax,
                palette=GROUP_PALETTE,
                width=0.35,
                fliersize=0,
                boxprops={"alpha": 0.75},
            )
            sns.stripplot(
                data=self.sample_metadata,
                x=QC_TARGET_COLUMN,
                y=euler_column,
                hue=QC_TARGET_COLUMN,
                legend=False,
                ax=ax,
                palette=GROUP_PALETTE,
                alpha=0.55,
                jitter=0.2,
                size=3.5,
            )

            ax.set_xticks([0, 1])
            ax.set_xticklabels([LABEL_PASS, LABEL_FAIL])
            ax.set_xlabel("Reconstruction Outcome")
            ax.set_ylabel(r"Topological Defect Number ($\chi$)")
            ax.set_title(
                "Cortical Surface Mesh Topology by QC Status", loc="left", pad=10
            )
            fig.savefig(
                self.directories.allometry_and_scaling / "euler_topological_defects.png"
            )
            plt.close(fig)

        intracranial_cols = [
            c
            for c in self.sample_metadata.columns
            if any(term in c.lower() for term in ["etiv", "icv", "intracranial"])
        ]
        if intracranial_cols:
            etiv_metric = intracranial_cols[0]
            morphological_targets = [
                col
                for col in self.sample_metadata.columns
                if any(
                    tissue in col.lower()
                    for tissue in ["cortical_gray", "cerebral_white", "subcortical"]
                )
                and not col.endswith(("_norm", "_ai"))
            ][:2]

            for target_volume in morphological_targets:
                fig, ax = plt.subplots(figsize=(5.5, 4.5))

                for flag_val, label_str in [(False, LABEL_PASS), (True, LABEL_FAIL)]:
                    cohort_subset = self.sample_metadata[
                        self.sample_metadata[QC_TARGET_COLUMN] == flag_val
                    ]
                    if len(cohort_subset) < 2:
                        continue

                    sns.regplot(
                        data=cohort_subset,
                        x=etiv_metric,
                        y=target_volume,
                        ax=ax,
                        color=GROUP_PALETTE[flag_val],
                        scatter_kws={"alpha": 0.45, "s": 22},
                        line_kws={
                            "linewidth": 1.2,
                            "linestyle": "-" if flag_val else "--",
                        },
                        label=label_str,
                    )

                clean_target_name = format_feature_title(target_volume)
                ax.set_xlabel(r"Estimated Total Intracranial Volume ($\mathrm{mm}^3$)")
                ax.set_ylabel(f"{clean_target_name} " + r"($\mathrm{mm}^3$)")
                ax.set_title(
                    f"Allometric Scaling: {clean_target_name} vs eTIV",
                    loc="left",
                    pad=10,
                )
                ax.legend(frameon=False, loc="best")

                fig.savefig(
                    self.directories.allometry_and_scaling
                    / f"scaling_{target_volume}_vs_etiv.png"
                )
                plt.close(fig)

    def execute_analytical_pipeline(self) -> None:
        """Runs all stages of the quality assessment workflow."""
        self.load_and_curate_cohort()
        self.compute_group_divergence_statistics()
        self.render_statistical_effect_profiles()
        self.render_morphometric_distributions()
        self.render_multivariate_manifolds()
        self.render_allometric_and_topological_diagnostics()
        logger.info(
            f"QC assessment completed. Artifacts exported to: {self.directories.root.resolve()}"
        )


# -----------------------------------------------------------------------------
# CLI Entry Point
# -----------------------------------------------------------------------------
def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FreeSurfer Morphometric Quality Control Evaluation Pipeline",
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
        default=Path("qc_visualizations_report"),
        help="Directory where publication figures and summary tables will be saved.",
    )
    return parser


def main() -> None:
    arguments = build_argument_parser().parse_args()
    analyzer = FreeSurferQCAnalyzer(
        dataset_path=arguments.csv,
        output_directory=arguments.out,
    )
    analyzer.execute_analytical_pipeline()


if __name__ == "__main__":
    main()
