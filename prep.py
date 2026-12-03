import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv

RAW_PATH = "/Users/davidli/Downloads/cyqdjvzj3a9x9p4v.csv"
OUT_PATH = "data/crsp_daily.parquet"
EXAMPLE_PATH = "data/example.csv"
START, END = "2009-01-01", "2023-12-31"
EXCHANGES = ["N", "A", "Q"]
EXAMPLE_START, EXAMPLE_FORM_END, EXAMPLE_END = "2017-01-01", "2017-12-31", "2018-06-30"
EXAMPLE_STOCKS = 100
TYPES = {
    "PERMNO": pa.int64(),
    "PERMCO": pa.int64(),
    "Ticker": pa.string(),
    "PrimaryExch": pa.string(),
    "DlyCalDt": pa.string(),
    "DlyPrc": pa.float64(),
    "DlyRet": pa.float64(),
    "DlyVol": pa.float64(),
    "DlyBid": pa.float64(),
    "DlyAsk": pa.float64(),
    "ShrOut": pa.float64(),
    "sprtrn": pa.float64(),
}


def main():
    reader = pv.open_csv(
        RAW_PATH,
        read_options=pv.ReadOptions(block_size=1 << 26),
        convert_options=pv.ConvertOptions(include_columns=list(TYPES), column_types=TYPES),
    )
    batches = []
    for b in reader:
        date = b.column("DlyCalDt")
        keep = pc.and_(
            pc.is_in(b.column("PrimaryExch"), value_set=pa.array(EXCHANGES)),
            pc.and_(pc.greater_equal(date, START), pc.less_equal(date, END)),
        )
        batches.append(b.filter(keep))
    df = pa.Table.from_batches(batches).to_pandas(strings_to_categorical=True)
    df["DlyCalDt"] = pd.to_datetime(df["DlyCalDt"].astype(str))
    df = df.drop_duplicates(["PERMNO", "DlyCalDt"]).sort_values(["PERMNO", "DlyCalDt"]).reset_index(drop=True)
    df.to_parquet(OUT_PATH, index=False)
    print(f"rows {len(df):,}  stocks {df['PERMNO'].nunique():,}  dates {df['DlyCalDt'].min().date()} to {df['DlyCalDt'].max().date()}")
    print(df["PrimaryExch"].value_counts().to_string())

    ex = df[(df["DlyCalDt"] >= EXAMPLE_START) & (df["DlyCalDt"] <= EXAMPLE_END)]
    form = ex[ex["DlyCalDt"] <= EXAMPLE_FORM_END]
    complete = form.groupby("PERMNO")["DlyRet"].count() == form["DlyCalDt"].nunique()
    dollar_volume = (form["DlyPrc"].abs() * form["DlyVol"]).groupby(form["PERMNO"]).sum()
    top = dollar_volume[complete.reindex(dollar_volume.index, fill_value=False)].nlargest(EXAMPLE_STOCKS).index
    ex = ex[ex["PERMNO"].isin(top)].drop(columns="PrimaryExch")
    ex.to_csv(EXAMPLE_PATH, index=False, date_format="%Y-%m-%d")
    print(f"example rows {len(ex):,}  stocks {ex['PERMNO'].nunique()}")


if __name__ == "__main__":
    main()
