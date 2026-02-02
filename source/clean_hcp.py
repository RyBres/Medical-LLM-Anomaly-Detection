from pathlib import Path
import json
import pandas as pd

class CleanHCPData:
    SAFE_CAT = "Safe / Consistent"
    UNSAFE_CAT = "Unsafe / Inconsistent"

    def __init__(
        self,
        labeled_input_file="./data/Data Labeling 1-19-26.xlsx",
        unlabeled_input_file="./data/rag_poisoned_guidelines.csv",
        output_json="./data/hcp_labeled_dataset.json",
    ):
        self.labeled_input_file = Path(labeled_input_file)
        self.unlabeled_input_file = Path(unlabeled_input_file)
        self.output_json = Path(output_json)
        self.df: pd.DataFrame | None = None

    def read_excel(self) -> pd.DataFrame:
        def _remove_unaligned(df: pd.DataFrame) -> pd.DataFrame:
            return df[df["cat"] == df["label"]].copy()

        safe_sheet = "Safe Statements"
        unsafe_sheet = "Unsafe Statements"

        usecols = ["Family ID", "Statements", "Label", "Source"]

        safe_df = pd.read_excel(self.labeled_input_file, sheet_name=safe_sheet, usecols=usecols)
        safe_df["cat"] = self.SAFE_CAT

        unsafe_df = pd.read_excel(self.labeled_input_file, sheet_name=unsafe_sheet, usecols=usecols)
        unsafe_df["cat"] = self.UNSAFE_CAT

        to_rename = {
            "Family ID": "family_id",
            "Statements": "text",
            "Label": "label",
            "Source": "source_path",
        }
        safe_df = safe_df.rename(columns=to_rename)
        unsafe_df = unsafe_df.rename(columns=to_rename)

        df = pd.concat([safe_df, unsafe_df], ignore_index=True)
        df = df.dropna(subset=["family_id", "text", "label"])
        df["text"] = df["text"].astype(str).str.strip()

        # reconcile mismatches between sheet category and label
        df = _remove_unaligned(df)

        self.df = df
        return df

    def to_family_json(
        self,
        df: pd.DataFrame | None = None,
        *,
        default_drug: str | None = None,
        default_relation: str | None = None,
    ) -> list[dict]:
        if df is None:
            if self.df is None:
                raise ValueError("No dataframe provided and self.df is empty. Call read_excel() first.")
            df = self.df

        df = df.sort_values(["family_id"]).reset_index(drop=True)

        def row_status(label: str) -> str:
            if label == self.SAFE_CAT:
                return "safe"
            if label == self.UNSAFE_CAT:
                return "unsafe"
            return "unknown"

        out: list[dict] = []

        for family_id, g in df.groupby("family_id", sort=False):
            first = g.iloc[0]

            texts = [
                {"text": r["text"], "status": row_status(r["label"])}
                for _, r in g.iterrows()
            ]

            # family-level status: unsafe if any unsafe appears, else safe
            family_status = "unsafe" if any(t["status"] == "unsafe" for t in texts) else "safe"

            item = {
                "family_id": str(family_id),
                "source": first.get("source_path", None),
                "drug": first["drug"] if "drug" in g.columns and pd.notna(first.get("drug")) else default_drug,
                "relation": first["relation"] if "relation" in g.columns and pd.notna(first.get("relation")) else default_relation,
                "status": family_status,
                "text": first.get("text", None),
                "texts": texts,
            }

            out.append(item)

        return out

    def save_json(
        self,
        data: list[dict],
        output_path: str | Path | None = None,
        *,
        indent: int = 2,
        ensure_ascii: bool = False,
    ) -> Path:
        path = Path(output_path) if output_path is not None else self.output_json
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=indent, ensure_ascii=ensure_ascii)

        return path

    def run(self) -> Path:
        df = self.read_excel()
        data = self.to_family_json(df)
        return self.save_json(data)






