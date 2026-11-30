"""Portable, offline replay built from recorded physics, not browser simulation."""
import json
from pathlib import Path
from math import hypot
from .core import Vessel, step, Model


def write_replay(results, destination):
    if not results or any(not r.get('trace') for r in results):
        raise ValueError('Replay requires nonempty traces')
    # Enrich a copy; never change benchmark results or run the planner again.
    data = json.loads(json.dumps(results))
    for result in data:
        for row in result['trace']:
            state = Vessel(**row['own'])
            points = [[state.x, state.y]]
            for t in range(result.get("horizon",80)):
                state = step(state, row['course'], row['speed'], 1, Model(**result.get('model',{})))
                if t % 4 == 3:
                    points.append([round(state.x, 3), round(state.y, 3)])
                if hypot(state.x-result['goal']['x'],state.y-result['goal']['y']) < 10:
                    points.append([state.x,state.y])
                    break
            row['projection'] = points
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    template = Path(__file__).with_name('replay.html').read_text()
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace('__REPLAY_DATA__', payload))
