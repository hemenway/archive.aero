"""Name handling in scripts/next_build_places.py (the viewer's search gazetteer)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import next_build_places as places  # noqa: E402


class PlaceNames(unittest.TestCase):
    def test_status_words_are_dropped(self):
        for state, census, name in [
            ('AL', 'Abbeville city', 'Abbeville'), ('AL', 'Abanda CDP', 'Abanda'), ('ID', "Coeur d'Alene city", "Coeur d'Alene"),
            ('IN', 'Indianapolis city (balance)', 'Indianapolis'), ('AK', 'Anchorage municipality', 'Anchorage'),
            ('NY', 'Brooklyn borough', 'Brooklyn'), ('PR', 'Aguada zona urbana', 'Aguada'),
        ]:
            self.assertEqual(places.place_name(state, census), name)

    def test_consolidated_governments_take_the_name_in_use(self):
        self.assertEqual(places.place_name('TN', 'Nashville-Davidson metropolitan government (balance)'), 'Nashville')
        self.assertEqual(places.place_name('KY', 'Louisville/Jefferson County metro government (balance)'), 'Louisville')
        self.assertEqual(places.place_name('HI', 'Urban Honolulu CDP'), 'Honolulu')

    def test_town_city_is_a_massachusetts_form_only(self):
        self.assertEqual(places.place_name('MA', 'Amherst Town city'), 'Amherst')
        self.assertEqual(places.place_name('MA', 'Watertown Town city'), 'Watertown')
        # Cities whose name ends in Town keep it.
        self.assertEqual(places.place_name('WV', 'Charles Town city'), 'Charles Town')
        self.assertEqual(places.place_name('ND', 'New Town city'), 'New Town')
        self.assertEqual(places.place_name('ME', 'Old Town city'), 'Old Town')

    def test_one_spelling_key_per_town(self):
        same = [("Coeur d'Alene", 'Coeur D Alene'), ('St. Louis', 'Saint Louis'), ('Mount Vernon', 'Mt Vernon'),
                ('Fort Myers', 'Ft. Myers'), ('Cañon City', 'Canon City'), ('Utqiaġvik', 'Utqiagvik')]
        for a, b in same:
            self.assertEqual(places.spelling(a), places.spelling(b), (a, b))
        self.assertNotEqual(places.spelling('Stockton'), places.spelling('St. Ockton Heights'))

    def test_two_figures(self):
        self.assertEqual([places.two_figures(n) for n in (0, 21, 99, 149, 2378, 8_478_072)], [0, 21, 99, 150, 2400, 8_500_000])

    def test_one_row_per_airport_code_and_place(self):
        base = {'type': 'small_airport', 'icao_code': '', 'state': 'IA', 'scheduled_service': 'no'}
        rows = places.airport_rows([
            {**base, 'ident': 'IA8', 'local_code': 'IA8', 'name': 'Dyersville Area Airport', 'lat': 42.4959, 'lng': -91.1798},
            {**base, 'ident': 'IA80', 'local_code': 'IA8', 'name': 'Dyersville Area Airport', 'lat': 42.4958, 'lng': -91.1799},
            {**base, 'ident': '5MO', 'local_code': '5MO', 'name': 'Applegate Airport', 'state': 'MO', 'lat': 40.39, 'lng': -92.56},
            {**base, 'ident': '5MO1', 'local_code': '5MO', 'name': 'Plattsburg Airpark', 'state': 'MO', 'lat': 39.59, 'lng': -94.46},
            # The same field twice, one misspelled: the row the source gives a GPS code wins.
            {**base, 'ident': 'US-7483', 'local_code': 'O48', 'name': 'Salmom Bar Airport', 'state': 'OR', 'lat': 45.5, 'lng': -117.0, 'gps_code': ''},
            {**base, 'ident': 'US-7482', 'local_code': 'O48', 'name': 'Salmon Bar Airport', 'state': 'OR', 'lat': 45.5, 'lng': -117.0, 'gps_code': 'KO48'},
        ], {})
        self.assertEqual(sorted(r[2] for r in rows), ['5MO', '5MO', 'IA8', 'O48'])
        self.assertEqual([r[1] for r in rows if r[2] == 'O48'], ['Salmon Bar Airport'])


if __name__ == '__main__':
    unittest.main()
