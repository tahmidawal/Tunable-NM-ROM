"""CPU-only reservation arithmetic, including scheduler overtime and shutdown."""
TERMINAL={'COMPLETED','FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED'}

def reserved_seconds(jobs,actual,local_seconds,grace_seconds):
    assert local_seconds>=0 and grace_seconds>=0
    charged=local_seconds
    for job in jobs:
        status,elapsed=actual.get(job['id'],('PENDING',0))
        assert elapsed>=0
        charged+=elapsed if status.split()[0] in TERMINAL else max(elapsed,job['reserved_minutes']*60+grace_seconds)
    return charged

def admission(jobs,actual,local_seconds,requested_minutes,grace_seconds,ceiling_hours):
    assert requested_minutes>0
    charged=reserved_seconds(jobs,actual,local_seconds,grace_seconds)
    reservation=requested_minutes*60+grace_seconds
    return dict(charged_seconds=charged,new_reservation_seconds=reservation,
                admissible=charged+reservation<=ceiling_hours*3600)
