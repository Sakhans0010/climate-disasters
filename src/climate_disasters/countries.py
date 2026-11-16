"""Putting EM-DAT's country codes onto two consistent country keys.

EM-DAT mixes historical and sub-national codes, and it is inconsistent about them:
some pre-1991 Soviet events are coded to successor states (KAZ from 1911, AZE from
1902) while others use SUN. Each row therefore gets two keys. iso_modern is for the
panel on modern borders, which starts in 1993. iso_stable groups each dissolved state
with its successors, so a unit means the same territory across the whole record.

The decisions themselves live in data/reference/iso_policy.csv, which lists only the
codes that need one. Any other code maps to itself in both keys.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

POLICY_COLUMNS = ["emdat_iso", "emdat_name", "iso_modern", "iso_stable", "unit_type", "note"]
MAPPED_COLUMNS = ["iso_modern", "iso_stable", "unit_type"]

ISO_FORMAT = r"[A-Z]{3}"
# Group keys carry a G_ prefix so they can never collide with a real three-letter code,
# and a join on iso_stable cannot mistake a group for a country.
STABLE_FORMAT = r"[A-Z]{3}|G_[A-Z]{3}"
STABLE_GROUPS = {"G_SUN", "G_YUG", "G_CSK", "G_ANT"}

UNLISTED_UNIT_TYPE = "country"

# The modern-border panel starts in 1993. A row under one of these codes from 1992
# onwards could not be placed on modern borders. ANT is left out on purpose: the
# Netherlands Antilles existed until 2010, so its 1995 row is not an error.
DISSOLVED_CODES = ["SUN", "YUG", "CSK"]
FIRST_YEAR_WITHOUT_DISSOLVED = 1992


class CountryValidationError(ValueError):
    """Raised when the policy table or the harmonised table breaks a rule of this step."""


def read_policy(path: Path) -> pd.DataFrame:
    """Read data/reference/iso_policy.csv and return every column as text.

    Raises CountryValidationError if a column in POLICY_COLUMNS is missing.
    """
    policy = pd.read_csv(path, dtype="string")
    missing = sorted(set(POLICY_COLUMNS) - set(policy.columns))
    if missing:
        raise CountryValidationError(f"{path.name} is missing expected columns: {missing}")
    return policy


def find_policy_problems(policy: pd.DataFrame, emdat_codes: pd.Series) -> list[str]:
    """Check the policy table against the codes EM-DAT actually uses.

    Takes the policy and the iso_emdat column of the events, and returns a list of problems, empty
    when the policy passes: duplicate rows, malformed targets, and targets that are not codes in the
    data (or, for iso_stable, one of STABLE_GROUPS). A well-formed typo such as RUZ passes the
    format check, and iso_modern and iso_stable become join keys in later steps, so each target must
    also be a real code in the data.
    """
    problems = []

    duplicated = policy["emdat_iso"].duplicated(keep=False)
    if duplicated.any():
        codes = sorted(policy.loc[duplicated, "emdat_iso"].unique())
        problems.append(f"duplicate policy rows for {codes}")

    for col, pattern in [("iso_modern", ISO_FORMAT), ("iso_stable", STABLE_FORMAT)]:
        malformed = ~policy[col].fillna("").str.fullmatch(pattern)
        if malformed.any():
            codes = policy.loc[malformed, "emdat_iso"].tolist()
            problems.append(f"malformed {col} on policy rows {codes}")

    known = set(emdat_codes.dropna())
    unknown_modern = set(policy["iso_modern"].dropna()) - known
    if unknown_modern:
        problems.append(f"iso_modern targets not in EM-DAT: {sorted(unknown_modern)}")

    unknown_stable = set(policy["iso_stable"].dropna()) - known - STABLE_GROUPS
    if unknown_stable:
        problems.append(f"iso_stable values not in EM-DAT or a group: {sorted(unknown_stable)}")

    return problems


def validate_policy(policy: pd.DataFrame, emdat_codes: pd.Series) -> pd.DataFrame:
    """Return the policy unchanged if find_policy_problems finds nothing.

    Otherwise raise CountryValidationError listing every problem found.
    """
    problems = find_policy_problems(policy, emdat_codes)
    if problems:
        raise CountryValidationError("Policy checks failed:\n  - " + "\n  - ".join(problems))
    return policy


def harmonise(events: pd.DataFrame, policy: pd.DataFrame) -> pd.DataFrame:
    """Add iso_modern, iso_stable and unit_type to the step 01 table.

    Takes the step 01 events and a validated policy, and returns a copy with the three columns
    placed after country_emdat. Every row is kept. Codes the policy does not list map to themselves
    in both keys with unit type "country".
    """
    df = events.copy()
    lookup = policy.set_index("emdat_iso")
    listed = df["iso_emdat"].isin(policy["emdat_iso"])

    # Only codes absent from the policy take the default, so a blank cell in a policy
    # row stays blank here and is reported by find_problems.
    for col in ["iso_modern", "iso_stable"]:
        df[col] = df["iso_emdat"].map(lookup[col]).where(listed, df["iso_emdat"])
    df["unit_type"] = df["iso_emdat"].map(lookup["unit_type"]).where(listed, UNLISTED_UNIT_TYPE)

    first = ["disno", "event_id", "year", "seq", "iso_emdat", "country_emdat", *MAPPED_COLUMNS]
    return df[first + [c for c in df.columns if c not in first]]


def find_problems(df: pd.DataFrame) -> list[str]:
    """Check the harmonised table.

    Returns a list of problems, empty when the table passes: rows without a key or unit type, and
    rows under SUN, YUG or CSK from FIRST_YEAR_WITHOUT_DISSOLVED onwards. Every check runs, as in
    emdat.find_problems.
    """
    problems = []

    for col in MAPPED_COLUMNS:
        unmapped = df[col].isna()
        if unmapped.any():
            codes = sorted(df.loc[unmapped, "iso_emdat"].unique())
            problems.append(f"{unmapped.sum()} rows without {col}, codes {codes}")

    dissolved = df["iso_modern"].isin(DISSOLVED_CODES)
    too_late = dissolved & (df["year"] >= FIRST_YEAR_WITHOUT_DISSOLVED)
    if too_late.any():
        examples = df.loc[too_late, "disno"].tolist()[:5]
        problems.append(
            f"{too_late.sum()} rows under {DISSOLVED_CODES} from "
            f"{FIRST_YEAR_WITHOUT_DISSOLVED} onwards, e.g. {examples}"
        )

    return problems


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Return the harmonised table unchanged if find_problems finds nothing.

    Otherwise raise CountryValidationError listing every problem found.
    """
    problems = find_problems(df)
    if problems:
        raise CountryValidationError("Country checks failed:\n  - " + "\n  - ".join(problems))
    return df


def repeated_event_keys(df: pd.DataFrame, key: str) -> pd.Series:
    """Return the event and key pairs that hold more than one row.

    Takes the harmonised table and a key column (iso_modern or iso_stable), and returns a Series
    indexed by event_id and key with the number of rows in each such pair. Merging puts some events
    under one key twice, such as a flood in both Czechia and Slovakia under G_CSK. The rows stay,
    because deaths are recorded per row, but it is why step 03 has to count distinct event_id rather
    than rows.
    """
    sizes = df.groupby(["event_id", key]).size()
    return sizes[sizes > 1]


def mapping_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return the rows and years affected by each non-trivial mapping.

    Takes the harmonised table and returns one row per mapping that changes a code in at least one
    key, with its unit type, both keys, the number of rows it covers and their first and last year.
    Codes that map to themselves in both keys are left out.
    """
    changed = (df["iso_modern"] != df["iso_emdat"]) | (df["iso_stable"] != df["iso_emdat"])
    return (
        df[changed]
        .groupby(["unit_type", "iso_emdat", "iso_modern", "iso_stable"])
        .agg(rows=("year", "size"), first_year=("year", "min"), last_year=("year", "max"))
        .reset_index()
    )


def summarise(df: pd.DataFrame) -> dict[str, int]:
    """Return the counts worth logging every time step 02 runs.

    Takes the harmonised table and returns its number of rows, the units in each key, and for both
    keys the event-key pairs that hold more than one row and the rows they cover.
    """
    summary = {"country_event_rows": len(df)}
    for key in ["iso_emdat", "iso_modern", "iso_stable"]:
        summary[f"units_{key}"] = df[key].nunique()
    for key in ["iso_modern", "iso_stable"]:
        repeated = repeated_event_keys(df, key)
        summary[f"repeated_event_keys_{key}"] = len(repeated)
        summary[f"rows_in_repeated_keys_{key}"] = int(repeated.sum())
    return summary
