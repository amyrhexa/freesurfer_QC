"""
FreeSurfer Feature Engineering for Quality Control (QC).

Derives intracranial normalizations, bilateral asymmetry indices, global tissue
fractions, and regional anatomical ratios for downstream machine learning QC models.
"""

import argparse
import re
import sys

import numpy as np
import pandas as pd


def to_snake_case(name: str) -> str:
    """Standardizes arbitrary column labels into snake_case."""
    cleaned = re.sub(r"[-\s]+", "_", name.strip())
    cleaned = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", cleaned)
    return cleaned.lower()


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """
    Safely divides two Series, replacing zero or invalid denominators with NaN
    and casting infinite results to NaN.
    """
    valid_denom = denominator.replace({0: np.nan})
    result = numerator / valid_denom
    return result.replace([np.inf, -np.inf], np.nan)


def calc_asymmetry_index(left: pd.Series, right: pd.Series) -> pd.Series:
    """
    Computes normalized bilateral asymmetry index:
        AI = |left - right| / ((left + right) / 2)
    """
    diff = (left - right).abs()
    mean_volume = (left + right) / 2.0
    return safe_divide(diff, mean_volume)


def validate_columns(df: pd.DataFrame, required_columns: list[str]) -> None:
    """Verifies presence of all required base structural measurements."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        sys.exit(f"Error: Missing required columns in dataset: {missing}")


def engineer_qc_features(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Generates FreeSurfer-derived QC feature groups."""
    required = [
        "total_intracranial",
        "left_cerebral_white_matter",
        "right_cerebral_white_matter",
        "left_cerebral_cortex",
        "right_cerebral_cortex",
        "left_lateral_ventricle",
        "right_lateral_ventricle",
        "left_inferior_lateral_ventricle",
        "right_inferior_lateral_ventricle",
        "left_cerebellum_white_matter",
        "right_cerebellum_white_matter",
        "left_cerebellum_cortex",
        "right_cerebellum_cortex",
        "left_thalamus",
        "right_thalamus",
        "left_caudate",
        "right_caudate",
        "left_putamen",
        "right_putamen",
        "left_pallidum",
        "right_pallidum",
        "left_hippocampus",
        "right_hippocampus",
        "left_amygdala",
        "right_amygdala",
        "left_accumbens_area",
        "right_accumbens_area",
        "left_ventral_dc",
        "right_ventral_dc",
        "3rd_ventricle",
        "4th_ventricle",
        "csf",
    ]
    validate_columns(df, required)

    new_features = pd.DataFrame(index=df.index)
    etiv = df["total_intracranial"]

    # -------------------------------------------------------------------------
    # Group A: Intracranial Volume Normalization (V_norm = volume / eTIV)
    # Corrects for head size variance; preserves raw eTIV as an outlier check.
    # -------------------------------------------------------------------------
    norm_structures = [
        "left_cerebral_cortex",
        "right_cerebral_cortex",
        "left_cerebral_white_matter",
        "right_cerebral_white_matter",
        "left_thalamus",
        "right_thalamus",
        "left_caudate",
        "right_caudate",
        "left_putamen",
        "right_putamen",
        "left_pallidum",
        "right_pallidum",
        "left_hippocampus",
        "right_hippocampus",
        "left_amygdala",
        "right_amygdala",
        "left_accumbens_area",
        "right_accumbens_area",
        "left_ventral_dc",
        "right_ventral_dc",
        "left_lateral_ventricle",
        "right_lateral_ventricle",
        "left_inferior_lateral_ventricle",
        "right_inferior_lateral_ventricle",
        "3rd_ventricle",
        "4th_ventricle",
        "csf",
        "left_cerebellum_white_matter",
        "right_cerebellum_white_matter",
        "left_cerebellum_cortex",
        "right_cerebellum_cortex",
    ]
    for col in norm_structures:
        new_features[f"{col}_norm"] = safe_divide(df[col], etiv)

    # -------------------------------------------------------------------------
    # Group B: Left-Right Asymmetry Indices
    # Detects hemisphere-specific segmentation failures or boundary bleeding.
    # -------------------------------------------------------------------------
    new_features["cortex_ai"] = calc_asymmetry_index(
        df["left_cerebral_cortex"], df["right_cerebral_cortex"]
    )
    new_features["white_matter_ai"] = calc_asymmetry_index(
        df["left_cerebral_white_matter"], df["right_cerebral_white_matter"]
    )
    new_features["hippocampus_ai"] = calc_asymmetry_index(
        df["left_hippocampus"], df["right_hippocampus"]
    )
    new_features["amygdala_ai"] = calc_asymmetry_index(
        df["left_amygdala"], df["right_amygdala"]
    )
    new_features["caudate_ai"] = calc_asymmetry_index(
        df["left_caudate"], df["right_caudate"]
    )
    new_features["putamen_ai"] = calc_asymmetry_index(
        df["left_putamen"], df["right_putamen"]
    )
    new_features["pallidum_ai"] = calc_asymmetry_index(
        df["left_pallidum"], df["right_pallidum"]
    )
    new_features["ventricle_ai"] = calc_asymmetry_index(
        df["left_lateral_ventricle"], df["right_lateral_ventricle"]
    )

    left_cerebellum_total = (
        df["left_cerebellum_white_matter"] + df["left_cerebellum_cortex"]
    )
    right_cerebellum_total = (
        df["right_cerebellum_white_matter"] + df["right_cerebellum_cortex"]
    )
    new_features["cerebellum_ai"] = calc_asymmetry_index(
        left_cerebellum_total, right_cerebellum_total
    )

    # -------------------------------------------------------------------------
    # Group C: Tissue Proportion and Balance Features
    # Flags skull strip failures, WM under-segmentation, and tissue mislabeling.
    # -------------------------------------------------------------------------
    white_matter = df["left_cerebral_white_matter"] + df["right_cerebral_white_matter"]
    cortical_gray_matter = df["left_cerebral_cortex"] + df["right_cerebral_cortex"]

    subcortical_parts = [
        "thalamus",
        "caudate",
        "putamen",
        "pallidum",
        "hippocampus",
        "amygdala",
        "accumbens_area",
        "ventral_dc",
    ]
    subcortical_cols = [
        f"{side}_{part}" for part in subcortical_parts for side in ("left", "right")
    ]
    subcortical_volume: pd.Series = df[subcortical_cols].sum(axis=1)

    total_gray_matter: pd.Series = cortical_gray_matter + subcortical_volume

    new_features["white_matter"] = white_matter
    new_features["cortical_gray_matter"] = cortical_gray_matter
    new_features["subcortical_volume"] = subcortical_volume

    new_features["gm_wm_ratio"] = safe_divide(total_gray_matter, white_matter)
    new_features["wm_fraction"] = safe_divide(white_matter, etiv)
    new_features["gm_fraction"] = safe_divide(total_gray_matter, etiv)
    new_features["csf_fraction"] = safe_divide(df["csf"], etiv)

    # -------------------------------------------------------------------------
    # Group D: Regional Plausibility Ratios
    # Identifies ventricular expansion, cortical erosion, or ratio abnormalities.
    # -------------------------------------------------------------------------
    total_ventricles = (
        df["left_lateral_ventricle"]
        + df["right_lateral_ventricle"]
        + df["left_inferior_lateral_ventricle"]
        + df["right_inferior_lateral_ventricle"]
        + df["3rd_ventricle"]
        + df["4th_ventricle"]
    )
    total_hippocampus = df["left_hippocampus"] + df["right_hippocampus"]

    new_features["ventricle_to_brain_ratio"] = safe_divide(total_ventricles, etiv)
    new_features["cortex_to_wm_ratio"] = safe_divide(cortical_gray_matter, white_matter)
    new_features["hippocampus_to_cortex_ratio"] = safe_divide(
        total_hippocampus, cortical_gray_matter
    )
    new_features["subcortical_to_brain_ratio"] = safe_divide(subcortical_volume, etiv)

    engineered_count = new_features.shape[1]
    combined_df = pd.concat([df, new_features], axis=1)

    return combined_df, engineered_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Engineer FreeSurfer QC features from raw regional volumes."
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        type=str,
        help="Path to input raw FreeSurfer CSV",
    )
    parser.add_argument(
        "--output", "-o", required=True, type=str, help="Path to output feature CSV"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        raw_df = pd.read_csv(args.input)
    except FileNotFoundError:
        sys.exit(f"Error: Input file not found at '{args.input}'")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
        sys.exit(f"Error reading '{args.input}': {e}")

    original_shape = raw_df.shape

    # Standardize column headers to snake_case
    df = raw_df.rename(columns=to_snake_case)

    # Generate features
    processed_df, engineered_count = engineer_qc_features(df)
    final_shape = processed_df.shape

    # Export output
    try:
        processed_df.to_csv(args.output, index=False)
    except OSError as e:
        sys.exit(f"Error saving to '{args.output}': {e}")

    print(f"Original dataframe shape: {original_shape}")
    print(f"Generated feature count:  {engineered_count}")
    print(f"Final dataframe shape:    {final_shape}")
    print(f"Output path:              {args.output}")


if __name__ == "__main__":
    main()
