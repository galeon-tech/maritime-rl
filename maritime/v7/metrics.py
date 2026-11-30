"""Swept hull-clearance diagnostics; thresholds are research choices."""
from maritime.v5.evaluate import summarize as legacy_summary


def approaches(trace):
    previous={20:set(),30:set()}; entries={20:0,30:0}; seconds={20:0,30:0}
    for frame in trace:
        gaps=frame['clearances_m']
        for threshold in (20,30):
            active={k for k,v in gaps.items() if v<threshold}
            entries[threshold]+=len(active-previous[threshold])
            seconds[threshold]+=bool(active)
            previous[threshold]=active
    return dict(clearance_margin_m=20,near_miss_threshold_m=30,
                margin_entries=entries[20],near_miss_entries=entries[30],
                seconds_inside_margin=seconds[20],seconds_inside_near_miss=seconds[30],
                observed_seconds=len(trace))


def summarize(rows):
    result=legacy_summary(rows)
    result.update(near_miss_runs=sum(r['minimum_clearance_m']<30 for r in rows),
                  collision_free_margin_breaches=sum(r['margin_violation'] and not r['collision'] for r in rows),
                  collision_free_near_misses=sum(r['minimum_clearance_m']<30 and not r['collision'] for r in rows),
                  margin_entries=sum(r['approaches']['margin_entries'] for r in rows),
                  near_miss_entries=sum(r['approaches']['near_miss_entries'] for r in rows),
                  seconds_inside_margin=sum(r['approaches']['seconds_inside_margin'] for r in rows),
                  seconds_inside_near_miss=sum(r['approaches']['seconds_inside_near_miss'] for r in rows),
                  observed_seconds=sum(r['approaches']['observed_seconds'] for r in rows))
    for name in ['margin','near_miss']:
        result[f'fraction_time_inside_{name}']=result[f'seconds_inside_{name}']/max(1,result['observed_seconds'])
    return result
