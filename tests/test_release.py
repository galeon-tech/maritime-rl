import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

class ReleaseTests(unittest.TestCase):
 def test_demo_checksums_and_existing_runs_are_preserved(self):
  from tools.demo import install
  with TemporaryDirectory() as directory:
   root=Path(directory);source=root/'source';destination=root/'local'
   names=['rl/aligned-ppo/policy.zip','evaluation/existing-cases.json','evaluation/stress-cases.json','evaluation/v5.json']
   for name in names:
    path=source/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'demo')
   (source/'manifest.json').write_text(json.dumps(dict(files={n:dict(sha256=hashlib.sha256(b'demo').hexdigest()) for n in names})))
   (destination/'aligned-ppo').mkdir(parents=True);(destination/'aligned-ppo'/'policy.zip').write_bytes(b'local training')
   self.assertEqual(install(source,destination),[])
   self.assertEqual((destination/'aligned-ppo'/'policy.zip').read_bytes(),b'local training')
   self.assertEqual((destination/'v5-comparison'/'report.json').read_bytes(),b'demo')
   (source/names[0]).write_bytes(b'tampered')
   with self.assertRaisesRegex(ValueError,'checksum mismatch'):install(source,destination)
 def test_custom_run_is_selected_only_at_startup_and_requires_v5_metadata(self):
  from maritime.rl.catalog import configure_v5,directory,RUNS
  with TemporaryDirectory() as temporary,patch.dict(RUNS):
   path=Path(temporary);(path/'training.json').write_text('{"version":"v4"}')
   (path/'history.json').write_text('{"episodes":[],"checkpoints":[]}')
   (path/'policy.zip').write_bytes(b'checkpoint fixture')
   with self.assertRaisesRegex(ValueError,'completed V5'):configure_v5(path)
   (path/'training.json').write_text('{"version":"v5"}')
   configure_v5(path)
   self.assertEqual(directory('v5'),path.resolve())
   with self.assertRaises(ValueError):directory(str(path))
