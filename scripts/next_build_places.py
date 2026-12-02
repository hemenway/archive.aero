#!/usr/bin/env python3
"""Build the viewer's search gazetteer (worklist 19, item E1).

One static JSON file, shipped as an asset of the site build
(`node next/build.mjs --places FILE`) and read by next/app/search-core.js:

    { "v": 1, "generated": "...", "rows": [[kind, name, ident, region, lat, lng, extra, page], ...] }

    kind 'c'  chart location: ident = slug, region = chart type, extra = [w, s, e, n],
              eighth element = the years held ("1932–1970")
         'a'  airport: ident = ICAO or FAA code, region = state,
              extra = 3 large / 2 medium / 1 small, page = 1 when /airports/<ident> exists
         'p'  place: region = state, extra = population to two significant figures (0 = unknown)

Rows are ordered most to least prominent within a kind; the search uses that
order as its last tie-break.

Sources, all public:
  - the chart index folder written by scripts/next_build_overlays.py (names, bbox);
  - OurAirports airports.csv (public domain) for airports;
  - places: the Census Bureau's Gazetteer place file (incorporated places and
    CDPs, with an interior point each), plus the New England towns and the
    five New York boroughs from its county-subdivision file, which are what
    people there call their town. Population is the Bureau's latest
    sub-county estimate; a CDP has no estimate, so it takes its 2010 count
    from the 2010 Gazetteer; 0 when neither file knows it. A municipality
    that only OurAirports names (an unincorporated spot with an airfield)
    is kept with population 0, at the median of its facilities.
    The files are in historical-data/census/ (gitignored); its README has
    the download addresses.

Freeman airfield entries are deliberately left out: the search covers chart
locations, current airports and towns.

    ~/venv/bin/python scripts/next_build_places.py \
        --charts ~/archive-next-build/prod/next/charts.<hash> \
        --airport-pages ~/archive-next-build/prod/next/airports.<hash>/index.json \
        --out ~/archive-next-build/prod/next/places.json
"""
import argparse
import csv
import gzip
import io
import json
import re
import statistics
import sys
import time
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / 'historical-data' / 'ourairports-airports-2026-08-22.csv'
DEFAULT_CENSUS = ROOT / 'historical-data' / 'census'
CENSUS_FILES = {'places': '2025_Gaz_place_national.zip', 'cousubs': '2025_Gaz_cousubs_national.zip',
                'places2010': 'Gaz_places_national_2010.zip', 'estimates': 'sub-est2025.csv'}
ESTIMATE_COLUMN = 'POPESTIMATE2025'
SIZE = {'large_airport': 3, 'medium_airport': 2, 'small_airport': 1, 'seaplane_base': 1}
MAX_GZIP = 600 * 1024   # next/build.mjs holds the same limit

# The legal-status word the Census appends to a name ("Abbeville city", "Abanda CDP").
STATUS = re.compile(r' (?:CDP|city|town|village|borough|plantation|gore|grant|location|purchase|township|comunidad|zona urbana'
                    r'|municipality|city and borough|corporation|urban county'
                    r'|(?:unified|consolidated|metropolitan|metro) government)$')
# Consolidated governments and official names nobody types, as (state, Census name) -> the name in use.
ALIASES = {('GA', 'Athens-Clarke County'): 'Athens', ('GA', 'Augusta-Richmond County'): 'Augusta', ('GA', 'Macon-Bibb County'): 'Macon',
           ('GA', 'Cusseta-Chattahoochee County'): 'Cusseta', ('GA', 'Georgetown-Quitman County'): 'Georgetown',
           ('HI', 'Urban Honolulu'): 'Honolulu', ('ID', 'Boise City'): 'Boise', ('KY', 'Louisville/Jefferson County'): 'Louisville',
           ('KY', 'Lexington-Fayette'): 'Lexington', ('TN', 'Nashville-Davidson'): 'Nashville', ('TN', 'Hartsville/Trousdale County'): 'Hartsville',
           ('TN', 'Lynchburg, Moore County'): 'Lynchburg', ('MT', 'Anaconda-Deer Lodge County'): 'Anaconda', ('MT', 'Butte-Silver Bow'): 'Butte',
           ('CA', 'San Buenaventura (Ventura)'): 'Ventura', ('CA', 'El Paso de Robles (Paso Robles)'): 'Paso Robles',
           ('WV', 'Bath (Berkeley Springs)'): 'Berkeley Springs', ('WV', 'Addison (Webster Springs)'): 'Webster Springs'}
NEW_ENGLAND = {'CT', 'ME', 'MA', 'NH', 'RI', 'VT'}
BOROUGHS = {'Bronx', 'Brooklyn', 'Manhattan', 'Queens', 'Staten Island'}
STATES = set('AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY PR'.split())


def chart_rows(charts_dir):
    rows = []
    for path in sorted(Path(charts_dir).glob('*.json')):
        if path.name == 'index.json':
            continue
        rec = json.loads(path.read_text())
        box = rec.get('bbox')
        if not rec.get('names') or rec.get('am') or not box or len(box) != 4:
            continue  # an antimeridian sheet has no box to fit
        w, s, e, n = box
        held = [c['d'] for c in rec.get('charts', []) if c.get('pm')]
        tiled = len(held)
        if not tiled:
            continue
        first, last = min(held)[:4], max(held)[:4]
        rows.append((-tiled, ['c', rec['names'][0], rec['slug'], rec.get('type', 'sectional'),
                              round((s + n) / 2, 3), round((w + e) / 2, 3), [w, s, e, n],
                              first if first == last else f'{first}–{last}']))
    return [r for _, r in sorted(rows, key=lambda t: (t[0], t[1][1]))]


def read_airports(csv_path):
    with open(csv_path, newline='', encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            if row['iso_country'] != 'US' or row['type'] == 'closed':
                continue
            try:
                row['lat'], row['lng'] = float(row['latitude_deg']), float(row['longitude_deg'])
            except ValueError:
                continue
            row['state'] = row['iso_region'][3:] if row['iso_region'].startswith('US-') else ''
            yield row


def airport_rows(airports, pages):
    rows = []
    for a in airports:
        size = SIZE.get(a['type'])
        local = a['local_code'].strip()
        ident = a['icao_code'].strip() or (local if len(local) == 3 else '')
        name = a['name'].strip()
        # An airport page is the site's own record: its ident and name win over the
        # source's (OurAirports files KPBI under another code and name, 2026-08).
        page = pages.get(a['ident'].lower()) or pages.get(ident.lower())
        if page:
            ident, name = page['icao'], page['name']
        if not size or not ident:
            continue
        row = ['a', name, ident.upper(), a['state'], round(a['lat'], 4), round(a['lng'], 4), size]
        if page:
            row.append(1)
        rows.append((-size, 0 if len(row) == 8 else 1, 0 if a['scheduled_service'] == 'yes' else 1, row[1], 0 if a.get('gps_code', '').strip() else 1, row))
    # OurAirports sometimes files one field twice under one code (IA8 and IA80, both
    # local code IA8): keep the more prominent row. Two fields that share a code stay.
    # Of the two, the one the source gives a GPS code is its real record
    # ("Salmon Bar", not the "Salmom Bar" duplicate).
    kept, at = {}, defaultdict(list)
    for key in sorted(rows, key=lambda t: t[:4]):
        row, canonical = key[-1], key[4]
        twin = next((i for i, lat, lng in at[row[2]] if abs(row[4] - lat) < 0.05 and abs(row[5] - lng) < 0.05), None)
        if twin is None:
            at[row[2]].append((len(kept), row[4], row[5]))
            kept[len(kept)] = (canonical, row)
        elif canonical < kept[twin][0] and len(row) >= len(kept[twin][1]):
            kept[twin] = (canonical, row)
    return [row for _, row in kept.values()]


def census_table(path, delimiter):
    """One Gazetteer file out of its zip, as dicts with stripped cells."""
    with zipfile.ZipFile(path) as zf:
        raw = zf.read(zf.namelist()[0])
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        text = raw.decode('latin-1')   # the 2010 file
    rows = csv.reader(io.StringIO(text), delimiter=delimiter)
    head = [c.strip() for c in next(rows)]
    return [dict(zip(head, (c.strip() for c in r))) for r in rows if len(r) >= len(head)]


def place_name(state, census_name):
    name = census_name.replace(' (balance)', '')
    # Massachusetts cities that keep the title of town are "Amherst Town city".
    # Only there: Charles Town WV, New Town ND and Old Town ME are cities named Town.
    if state == 'MA':
        name = name.replace(' Town city', ' city')
    name = STATUS.sub('', name)
    return ALIASES.get((state, name), name)


def census_places(folder):
    """[name, state, lat, lng, population] for every place, New England town and New York borough."""
    folder = Path(folder)
    missing = [f for f in CENSUS_FILES.values() if not (folder / f).exists()]
    if missing:
        sys.exit(f'Census files missing from {folder}: {", ".join(missing)} (see historical-data/README.md)')
    estimate = {}
    with open(folder / CENSUS_FILES['estimates'], newline='', encoding='latin-1') as fh:
        for r in csv.DictReader(fh):
            if r['SUMLEV'] == '162':
                estimate[r['STATE'] + r['PLACE']] = int(r[ESTIMATE_COLUMN])
            elif r['SUMLEV'] == '050':   # a New York borough is its county
                estimate[r['STATE'] + r['COUNTY']] = int(r[ESTIMATE_COLUMN])
            elif r['SUMLEV'] == '061':
                estimate[r['STATE'] + r['COUNTY'] + r['COUSUB']] = int(r[ESTIMATE_COLUMN])
    count2010 = {r['GEOID']: int(r['POP10']) for r in census_table(folder / CENSUS_FILES['places2010'], '\t')}

    found = []
    for r in census_table(folder / CENSUS_FILES['places'], '|'):
        # Every functional status: the consolidated cities (Nashville, Indianapolis) are "F", Washington is "N".
        if r['USPS'] not in STATES:
            continue
        pop = estimate.get(r['GEOID']) or count2010.get(r['GEOID'], 0)
        found.append([place_name(r['USPS'], r['NAME']), r['USPS'], float(r['INTPTLAT']), float(r['INTPTLONG']), pop])
    for r in census_table(folder / CENSUS_FILES['cousubs'], '|'):
        name = place_name(r['USPS'], r['NAME'])
        town = r['USPS'] in NEW_ENGLAND and r['FUNCSTAT'] == 'A'
        borough = r['USPS'] == 'NY' and name in BOROUGHS and r['NAME'].endswith(' borough')
        if town or borough:
            found.append([name, r['USPS'], float(r['INTPTLAT']), float(r['INTPTLONG']), estimate.get(r['GEOID'] if town else r['GEOID'][:5], 0)])

    # A New England town and the place at its centre share a name: one row, at the
    # place's point (the town centre, where the town's own point is its middle),
    # with the larger population. Same-named places further apart are different towns.
    merged = {}
    for row in found:
        key = (row[0].lower(), row[1])
        for kept in merged.setdefault(key, []):
            if abs(kept[2] - row[2]) < 0.15 and abs(kept[3] - row[3]) < 0.2:
                kept[4] = max(kept[4], row[4])
                break
        else:
            merged[key].append(row)
    return merged


def spelling(name):
    """One key for a town however it is written: "Coeur d'Alene" / "Coeur D Alene",
    "St. Louis" / "Saint Louis", "Mt Vernon" / "Mount Vernon", "Canon City" / "Cañon City".
    The same folding the search does (next/app/search-core.js), so a town never gets two rows."""
    plain = ''.join(c for c in unicodedata.normalize('NFD', name.lower()) if not unicodedata.combining(c))
    words = re.sub(r'[^a-z0-9]+', ' ', plain).split()
    return ''.join({'saint': 'st', 'mount': 'mt', 'fort': 'ft'}.get(w, w) for w in words)


def two_figures(n):
    """Population is only a ranking weight: two significant figures compress to half the bytes."""
    if n < 100:
        return n
    unit = 10 ** (len(str(n)) - 2)
    return round(n / unit) * unit


def place_rows(airports, census):
    # Two decimals (about a kilometre) is plenty for a town, and with the rounded
    # population it takes 85 KB gzip off 35,000 rows.
    rows = [(-pop, name, state, ['p', name, '', state, round(lat, 2), round(lng, 2), two_figures(pop)])
            for group in census.values() for name, state, lat, lng, pop in group]
    known = {(spelling(name), state) for name, state in census}
    groups, shown = defaultdict(list), {}
    for a in airports:
        town = a['municipality'].strip()
        # "Dallas-Fort Worth", "Minneapolis/St Paul", "Honolulu, Oahu" are a service area or a note, not a town.
        if not town or not a['state'] or '/' in town or ',' in town or len(town) < 3 or (spelling(town), a['state']) in known:
            continue
        key = (spelling(town), a['state'])
        groups[(shown.setdefault(key, town), a['state'])].append(a)
    extra = 0
    for (town, state), members in groups.items():
        lat = statistics.median(m['lat'] for m in members)
        lng = statistics.median(m['lng'] for m in members)
        rows.append((0, town, state, ['p', town, '', state, round(lat, 2), round(lng, 2), 0]))
        extra += 1
    return [r[-1] for r in sorted(rows, key=lambda t: t[:3])], extra


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--charts', required=True, help='chart index folder (charts.<hash>/)')
    ap.add_argument('--airport-pages', help='index.json of the airport-page folder (airports.<hash>/)')
    ap.add_argument('--airports-csv', default=str(DEFAULT_CSV))
    ap.add_argument('--census', default=str(DEFAULT_CENSUS), help='folder holding the Census Gazetteer and population files')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    pages = {}
    if args.airport_pages:
        pages = {str(r['ident']).lower(): r for r in json.loads(Path(args.airport_pages).read_text())}
    airports = list(read_airports(args.airports_csv))
    charts, fields = chart_rows(args.charts), airport_rows(airports, pages)
    places, uncounted = place_rows(airports, census_places(args.census))
    missing = set(pages) - {r[2].lower() for r in fields if len(r) == 8}
    if missing:
        sys.exit(f'airport pages with no gazetteer row: {sorted(missing)}')

    data = {'v': 1, 'generated': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'rows': charts + fields + places}
    body = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
    size = len(gzip.compress(body.encode('utf-8'), 9))
    if size > MAX_GZIP:
        sys.exit(f'places file is {size} bytes gzip, over the {MAX_GZIP} limit')
    Path(args.out).expanduser().write_text(body, encoding='utf-8')
    print(f'{args.out}: {len(charts)} chart locations, {len(fields)} airports ({len(pages)} with a page), '
          f'{len(places)} places ({uncounted} named only by OurAirports); {len(body):,} bytes, {size:,} gzip')


if __name__ == '__main__':
    main()
