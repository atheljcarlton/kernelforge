import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from backend import core

class TestCore(unittest.TestCase):
    def test_presets_bounded(self):
        self.assertEqual(core.PRESETS['quick'],(128,256,512))
        self.assertTrue(all(16 <= n <= 4096 for preset in core.PRESETS.values() for n in preset))

    def test_validation_rejects_bad_config(self):
        for name, n in [('bogus',30),('quick',True),('quick',0),('quick',301),('quick','12')]:
            with self.subTest(name=name,iterations=n):
                with self.assertRaises(ValueError):core.execute(name,n)

    def test_history_skips_corrupt_files(self):
        with tempfile.TemporaryDirectory() as d,patch.object(core,'RESULTS',Path(d)):
            (Path(d)/'a.json').write_text('{ broken')
            (Path(d)/'b.json').write_text(json.dumps({'id':'ok','measurements':[]}))
            self.assertEqual(len(core.history()),1)

    def test_execute_subprocess_contract(self):
        fake={'size':128,'gpu':'test','results':[{'kernel': 'naive','correct':True}]}
        class CP:stdout=json.dumps(fake)
        with tempfile.TemporaryDirectory() as d,patch.object(core,'RESULTS',Path(d)),patch.object(core,'BINARY',Path(__file__)),patch.object(core,'PRESETS',{'test':(128,)}),patch.object(core.subprocess,'run',return_value=CP()) as run:
            doc=core.execute('test',3)
            self.assertTrue(doc['all_correct'])
            self.assertEqual(len(core.history()),1)
            self.assertEqual(run.call_args.args[0][1:3],['--size','128'])

if __name__=='__main__':unittest.main()
