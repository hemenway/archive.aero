"""The zip-row container guard keeps half-sheets and drops insets."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from slicer import ChartSlicer


class ContainerGuardTests(unittest.TestCase):
    def setUp(self):
        s = ChartSlicer.__new__(ChartSlicer)
        s.logs = []
        s.log = s.logs.append
        s.abbreviations = {}
        s._pick_shapefile_for_source = lambda loc, src, shp: shp
        self.slicer = s

    def guard(self, location, names, shp='/shp/x.shp'):
        files = [Path(f'/src/{n}') for n in names]
        kept = self.slicer._guard_container_members({}, location, files, Path(shp), None)
        return sorted(p.name for p in kept)

    def test_north_south_halves_both_kept(self):
        names = ['New York 86 North.tif', 'New York 86 South.tif']
        self.assertEqual(self.guard('New York', names), names)
        self.assertEqual(self.slicer.logs, [])

    def test_insets_still_collapse_to_the_main_sheet(self):
        names = ['Hawaiian Islands 87.tif', 'Honolulu Inset 87.tif',
                 'Samoan Islands Inset 87.tif', 'Mariana Islands Inset 87.tif']
        self.assertEqual(self.guard('Hawaiian Islands', names), ['Hawaiian Islands 87.tif'])
        self.assertTrue(any('share cutline' in line for line in self.slicer.logs))

    def test_duplicate_of_one_half_still_collapses(self):
        names = ['Kansas City 89 North.tif', 'Kansas City 89 North copy.tif',
                 'Kansas City 89 South.tif']
        self.assertEqual(self.guard('Kansas City', names),
                         ['Kansas City 89 North.tif', 'Kansas City 89 South.tif'])


if __name__ == '__main__':
    unittest.main()
