"""Convert the acquisition script/notebook's trusted pickle into the analysis schema."""
import argparse
from pathlib import Path
import pandas as pd

RAW_PATH = 'data/crsp_data.pkl'
OUT_PATH = 'data/crsp_daily.parquet'
EXAMPLE_PATH = 'data/example.csv'
RENAME = dict(permno='PERMNO', permco='PERMCO', ticker='Ticker', comnam='IssuerNm', siccd='SICCD', date='DlyCalDt', prc='DlyPrc', ret='DlyRet', vol='DlyVol', bid='DlyBid', ask='DlyAsk', shrout='ShrOut')

def prepare(raw):
    required = set(RENAME) | {'exchcd', 'sprtrn'}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f'Missing acquisition fields: {sorted(missing)}. Refresh with project_data_acquisition.py.')
    df = raw.loc[raw.exchcd.isin([1,2,3]), list(RENAME)+['exchcd','sprtrn']].rename(columns=RENAME).copy()
    df['PrimaryExch'] = df.pop('exchcd').map({1:'N',2:'A',3:'Q'})
    df['DlyCalDt'] = pd.to_datetime(df['DlyCalDt'])
    df = df[df.DlyCalDt.between('2009-01-01','2023-12-31')]
    if df.duplicated(['PERMNO','DlyCalDt']).any():
        raise ValueError('Duplicate security-date rows in input')
    return df.sort_values(['PERMNO','DlyCalDt']).reset_index(drop=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=RAW_PATH)
    args = parser.parse_args()
    obj = pd.read_pickle(args.input)  # only load your own trusted files
    df = prepare(obj['data'] if isinstance(obj, dict) else obj)
    if df.empty or df.DlyCalDt.min() > pd.Timestamp('2009-01-05') or df.DlyCalDt.max() < pd.Timestamp('2023-12-29'):
        raise ValueError('Full analysis requires January 2009 through December 2023 data')
    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH,index=False)
    ex = df[df.DlyCalDt.between('2017-01-01','2018-06-30')]
    form = ex[ex.DlyCalDt <= '2017-12-31']
    complete = form.groupby('PERMNO').DlyRet.count() == form.DlyCalDt.nunique()
    dv = (form.DlyPrc.abs()*form.DlyVol).groupby(form.PERMNO).sum()
    top = dv[complete.reindex(dv.index,fill_value=False)].nlargest(100).index
    ex[ex.PERMNO.isin(top)].to_csv(EXAMPLE_PATH,index=False,date_format='%Y-%m-%d')
    print(f'Prepared {len(df):,} rows; {df.PERMNO.nunique():,} securities')

if __name__ == '__main__':
    main()
