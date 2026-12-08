from __future__ import annotations

import pandas as pd

ACTIONS = (
    "Long Build-up",
    "Short Covering",
    "Short Build-up",
    "Long Unwinding",
)


def _classify(row: pd.Series) -> str | None:
    if not row.get("_is_fno", False):
        return None
    p = row.get("%_Change_Price")
    oi = row.get("%_Change_OI")
    d = row.get("%_Change_Delivery")
    if pd.isna(p) or pd.isna(oi) or pd.isna(d):
        return None
    if d <= 100:
        return None
    if p > 0 and oi > 0:
        return "Long Build-up"
    if p > 0 and oi < 0:
        return "Short Covering"
    if p < 0 and oi > 0:
        return "Short Build-up"
    if p < 0 and oi < 0:
        return "Long Unwinding"
    return None


def label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    actions = pd.Series([None] * len(df), index=df.index, dtype=object)
    price = df.get("%_Change_Price", pd.Series(float("nan"), index=df.index))
    oi = df.get("%_Change_OI", pd.Series(float("nan"), index=df.index))
    delivery = df.get("%_Change_Delivery", pd.Series(float("nan"), index=df.index))
    eligible = df.get("_is_fno", pd.Series(False, index=df.index)).fillna(False).astype(
        bool
    ) & delivery.gt(100).fillna(False)
    for price_up, oi_up, action in (
        (True, True, "Long Build-up"),
        (True, False, "Short Covering"),
        (False, True, "Short Build-up"),
        (False, False, "Long Unwinding"),
    ):
        price_match = price.gt(0) if price_up else price.lt(0)
        oi_match = oi.gt(0) if oi_up else oi.lt(0)
        actions.loc[eligible & price_match.fillna(False) & oi_match.fillna(False)] = (
            action
        )
    df["Operator_Action"] = actions
    near_high = df["Dist_From_52W_High"].le(15.0).fillna(False)
    df["High_Momentum_Watch"] = (df["Operator_Action"] == "Long Build-up") & near_high
    confirmation = df.get(
        "Options_OI_Confirmation", pd.Series(None, index=df.index, dtype=object)
    ).astype(str)
    bullish_action = df["Operator_Action"].isin(["Long Build-up", "Short Covering"])
    bearish_action = df["Operator_Action"].isin(["Short Build-up", "Long Unwinding"])
    df["Options_Confirms_Futures"] = (
        bullish_action & confirmation.str.startswith("Bullish")
    ) | (bearish_action & confirmation.str.startswith("Bearish"))
    return df
