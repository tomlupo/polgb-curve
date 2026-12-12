from polgb_curve.bondspot import parse_fixing

PAGE = """<html><body><h2>FIXING DRUGI SPW, Data: 2026-12-11</h2>
<table><tr><th>LP</th><th>Nazwa</th><th>ISIN</th><th>Cena K</th><th>Cena S</th><th>Rent.K</th><th>Rent.S</th><th>Cena fix</th><th>Rent fix</th></tr>
<tr><td>1</td><td>PS0728</td><td>PL0000115192</td><td>104,90</td><td>105,05</td><td>4,25</td><td>4,15</td><td>104,98</td><td>4,20</td></tr>
<tr><td>2</td><td>WZ1128</td><td>PL0000000001</td><td>101,00</td><td>100,50</td><td></td><td></td><td>100,80</td><td></td></tr>
</table></body></html>"""


def test_parse_fixing_reads_second_session_and_nulls_crossed_quotes():
    df = parse_fixing(PAGE, '2026-12-11')
    assert df.session.eq('second').all()
    assert df.fix_price.tolist() == [104.98, 100.80]
    assert df.loc[1, ['bid_price', 'ask_price']].isna().all()


def test_page_without_fixing_returns_none():
    assert parse_fixing('<html><body>brak danych</body></html>', '2026-12-12') is None
