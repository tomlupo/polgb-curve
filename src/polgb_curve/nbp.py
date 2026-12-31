"""NBP reference rate history (static.nbp.pl XML, public), used to anchor the curve's short end."""
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from .bondspot import HEADERS

URLS = ('https://static.nbp.pl/dane/stopy/stopy_procentowe_archiwum.xml',
        'https://static.nbp.pl/dane/stopy/stopy_procentowe.xml')


def parse(xml: bytes) -> pd.Series:
    """Reference-rate decisions in one NBP rates XML: effective date -> rate in percent."""
    root = ET.fromstring(xml)
    out = {}
    for node in root.iter():
        if node.tag == 'pozycja' and node.get('id') == 'ref':
            start = node.get('obowiazuje_od')
            if start is None:  # archive layout: the date sits on the parent <pozycje>
                continue
            out[start] = node.get('oprocentowanie')
        if node.tag == 'pozycje' and node.get('obowiazuje_od'):
            for child in node:
                if child.get('id') == 'ref':
                    out[node.get('obowiazuje_od')] = child.get('oprocentowanie')
    s = pd.Series({pd.Timestamp(k): float(v.replace(',', '.')) for k, v in out.items()})
    return s.sort_index()


def fetch(data: Path, timeout: float = 60) -> Path:
    parts = []
    for url in URLS:
        with urlopen(Request(url, headers=HEADERS), timeout=timeout) as r:
            parts.append(parse(r.read()))
    s = pd.concat(parts)
    s = s[~s.index.duplicated(keep='last')].sort_index()
    path = Path(data) / 'nbp_reference_rate.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    s.rename_axis('effective').rename('ref_pct').to_csv(path)
    return path


def load(data: Path) -> pd.Series:
    """Decisions series (effective date -> percent)."""
    s = pd.read_csv(Path(data) / 'nbp_reference_rate.csv', parse_dates=['effective'], index_col='effective')
    return s['ref_pct']


def rate_on(decisions: pd.Series, day) -> float:
    """The reference rate in force on ``day``, in percent (NaN before the first decision)."""
    s = decisions[decisions.index <= pd.Timestamp(day)]
    return float(s.iloc[-1]) if len(s) else float('nan')


def decisions(data: Path) -> pd.Series:
    """:func:`load`, downloading the history first when it is not cached."""
    if not (Path(data) / 'nbp_reference_rate.csv').exists():
        fetch(data)
    return load(data)
