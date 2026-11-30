import json
import tempfile
import unittest
from pathlib import Path
from maritime.benchmark import run
from maritime.replay import write_replay


class ReplayTests(unittest.TestCase):
    def test_offline_export_and_no_mutation(self):
        result = run('head_on', limit=3)
        original = json.dumps(result)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'replay.html'
            write_replay([result], path)
            html = path.read_text()
            raw = html.split('<script id="data" type="application/json">')[1].split('</script>')[0]
            exported = json.loads(raw)[0]
            self.assertEqual(exported['initial'], result['initial'])
            self.assertEqual(exported['trace'][0]['projection'][0],
                             [result['trace'][0]['own']['x'],result['trace'][0]['own']['y']])
            self.assertNotIn('__REPLAY_DATA__', html)
            self.assertNotIn('<script src=',html)
        self.assertEqual(original,json.dumps(result))

    def test_missing_trace(self):
        with self.assertRaises(ValueError):
            write_replay([{'trace':[]}],'/tmp/unused-replay.html')

    def test_embedded_data_cannot_close_script(self):
        result=run('clear',limit=1)
        result['scenario']='</script><script>alert(1)</script>'
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'replay.html'
            write_replay([result],path)
            self.assertNotIn(result['scenario'],path.read_text())
