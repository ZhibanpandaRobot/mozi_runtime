#!/usr/bin/env python3
"""Analyze latency JSONL offline, joining host/MCU by command sequence, never clocks."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

UINT32_RANGE = 1 << 32  # MCU microsecond timestamps wrap modulo 2^32.
UINT32_HALF_RANGE = 1 << 31
MICROSECONDS_PER_MILLISECOND = 1000
MILLISECONDS_PER_SECOND = 1000
# Outlier clue thresholds, ms: a stage slower than this is reported as a likely cause.
SCHEDULING_CLUE_MS = 5
FEEDBACK_AGE_CLUE_MS = 15
# Report list lengths.
DISCARDED_COMMANDS_LISTED = 100
WORST_COMMANDS_LISTED = 20


def delta_us(new, old):
    """Signed uint32 difference; handles timer rollover for short transactions."""
    return ((new-old+UINT32_HALF_RANGE) % UINT32_RANGE) - UINT32_HALF_RANGE


def summary(values):
    values = sorted(values)
    if not values:
        return {"n": 0}
    def percentile(p):
        x = (len(values)-1)*p
        i = int(x)
        return values[i] + (values[min(i+1,len(values)-1)]-values[i])*(x-i)
    return dict(n=len(values), p50=percentile(.5), p95=percentile(.95), p99=percentile(.99),
                p999=percentile(.999), max=values[-1])


def status_experiment(records, commands, first_goal):
    """Relate request-handler intervals to commands on the host monotonic clock."""
    by_view = defaultdict(list)
    for r in records:
        if r.get("type") == "host_timing" and r.get("stage") == "http_status":
            by_view[r["view"]].append(r)
    latencies = []
    for sequence, goal in first_goal.items():
        command = commands.get(sequence, {})
        received_at = (command.get("policy") or {}).get("feedback_received_monotonic_s")
        send_at = command.get("send_finished_monotonic_s")
        if received_at is None or send_at is None:
            continue
        age = delta_us(goal["event_us"], goal["sample_us"]) / MICROSECONDS_PER_MILLISECOND
        latencies.append((age, received_at, send_at))
    latencies.sort(reverse=True)
    tail_size = (len(latencies) + 99) // 100
    result = {}
    for view, requests in by_view.items():
        spans = [(r["started_monotonic_s"], r["ended_monotonic_s"]) for r in requests]
        overlapping = [any(begin < sent and end > received for begin, end in spans)
                       for _, received, sent in latencies]
        result[view] = dict(
            requests=len(requests), modes=dict(Counter(r["mode"] for r in requests)),
            handler_ms=summary([(end - begin) * MILLISECONDS_PER_SECOND for begin, end in spans]),
            mutex_wait_ms=summary([(r["lock_acquired_monotonic_s"] - r["lock_requested_monotonic_s"])
                                   * MILLISECONDS_PER_SECOND for r in requests]),
            mutex_held_ms=summary([(r["lock_released_monotonic_s"] - r["lock_acquired_monotonic_s"])
                                   * MILLISECONDS_PER_SECOND for r in requests]),
            commands_with_overlap=sum(overlapping), commands_checked=len(latencies),
            top_one_percent_with_overlap=sum(overlapping[:tail_size]), top_one_percent_checked=tail_size,
        )
    return result


def analyze(records, generation=None):
    meta = next(r for r in records if r.get("type") == "metadata")
    selected = lambda r: generation is None or r.get("motion_generation") == generation
    policies = [r for r in records if r.get("type") == "policy" and selected(r)]
    commands = {r["sequence"]: r for r in records if r.get("type") == "command" and selected(r)}
    lookup = {(r.get("motion_generation"),r.get("policy_steps")): r for r in policies}
    host = defaultdict(list)
    for r in policies:
        for name in ("inference_wall_ms", "inference_thread_cpu_ms", "post_inference_lock_wait_ms", "feedback_age_ms",
                     "post_inference_pack_ms", "commit_mutex_wait_ms", "commit_rx_drain_ms"):
            if isinstance(r.get(name),(int,float)): host[name].append(r[name])
        if "inference_wall_ms" in r and "inference_thread_cpu_ms" in r:
            host["inference_wall_minus_thread_cpu_ms"].append(r["inference_wall_ms"]-r["inference_thread_cpu_ms"])
    for r in commands.values():
        host["bridge_notify_ms"].append(r["send_duration_ms"])
        dispatch_at = r.get("send_dispatch_monotonic_s")
        dequeued_at = r.get("sender_dequeued_monotonic_s")
        if dispatch_at is not None:
            host["dispatch_to_notify_ms"].append((r["monotonic_s"] - dispatch_at) * MILLISECONDS_PER_SECOND)
            if dequeued_at is not None:
                host["dispatch_to_sender_dequeue_ms"].append((dequeued_at - dispatch_at) * MILLISECONDS_PER_SECOND)
                host["sender_dequeue_to_notify_ms"].append((r["monotonic_s"] - dequeued_at) * MILLISECONDS_PER_SECOND)
        p = r.get("policy")
        if p and "snapshot_monotonic_s" in p:
            host["snapshot_to_send_ms"].append((r["monotonic_s"]-p["snapshot_monotonic_s"])*MILLISECONDS_PER_SECOND)
            if "feedback_received_monotonic_s" in p:
                host["source_host_admission_to_send_ms"].append((r["monotonic_s"]-p["feedback_received_monotonic_s"])*MILLISECONDS_PER_SECOND)
    for r in records:
        if r.get("type") == "host_timing" and selected(r):
            for name in ("decode_ms","lock_wait_ms","trigger_to_tick_ms","tick_wall_ms","tick_thread_cpu_ms"):
                if isinstance(r.get(name),(int,float)): host[name].append(r[name])
    batches = [r for r in records if r.get("type") == "mcu_latency"]
    events = {}; duplicates = 0; losses = defaultdict(int)
    for batch in batches:
        token = batch["token"]
        losses[token] = max(losses[token], batch["dropped"])
        for e in batch["events"]:
            key = (token,e["event_sequence"])
            if key in events: duplicates += 1
            events[key] = e
    codes = Counter(); mcu = defaultdict(list); first_goal = {}; received = {}
    unmatched = set()
    for (token,event_id),e in events.items():
        cmd = e["command_sequence"]
        if generation is not None and cmd not in commands:
            unmatched.add(cmd); continue
        name = e["event"]; codes[name] += 1
        if name == "received":
            received[cmd] = e
            mcu["mcu_callback_to_admission_ms"].append(delta_us(e["event_us"],e["aux_us"])/MICROSECONDS_PER_MILLISECOND)
            mcu["source_to_mcu_received_ms"].append(delta_us(e["received_us"],e["sample_us"])/MICROSECONDS_PER_MILLISECOND)
        elif name in ("goal_written","goal_failed"):
            mcu["goal_write_ms"].append(delta_us(e["event_us"],e["aux_us"])/MICROSECONDS_PER_MILLISECOND)
            if name == "goal_written":
                age = delta_us(e["event_us"],e["sample_us"])
                if cmd not in first_goal or age < delta_us(first_goal[cmd]["event_us"],first_goal[cmd]["sample_us"]):
                    first_goal[cmd] = e
        elif name == "feedback_read":
            mcu["servo_feedback_read_ms"].append(delta_us(e["event_us"],e["aux_us"])/MICROSECONDS_PER_MILLISECOND)
    terminals = []
    for e in events.values():
        if e["event"] in ("late_drop","superseded","queue_overflow","cancelled","rejected","goal_failed"):
            c=commands.get(e["command_sequence"])
            if generation is not None and c is None: continue
            p=(c or {}).get("policy") or {}
            policy=lookup.get(((c or {}).get("motion_generation"),p.get("policy_steps")),{})
            terminals.append(dict(command_sequence=e["command_sequence"],event=e["event"],
                arrival_lateness_ms=delta_us(e["received_us"],e["due_us"])/MICROSECONDS_PER_MILLISECOND,
                detail=e["detail"],queue_depth=e["queue_depth"],policy_steps=p.get("policy_steps"),
                inference_wall_ms=policy.get("inference_wall_ms"),
                post_inference_lock_wait_ms=policy.get("post_inference_lock_wait_ms")))
    for cmd,e in received.items():
        c=commands.get(cmd,{})
        p=c.get("policy") or {}
        if "feedback_received_monotonic_s" in p:
            # Subtract elapsed DURATIONS, never absolute host/MCU timestamps.
            host_elapsed=(c["monotonic_s"]-p["feedback_received_monotonic_s"])*MILLISECONDS_PER_SECOND
            mcu_elapsed=delta_us(e["received_us"],e["sample_us"])/MICROSECONDS_PER_MILLISECOND
            mcu["transport_and_mcu_admission_residual_ms"].append(mcu_elapsed-host_elapsed)
    outliers = []
    for cmd,e in first_goal.items():
        source_to_write = delta_us(e["event_us"],e["sample_us"])/MICROSECONDS_PER_MILLISECOND
        late = delta_us(e["aux_us"],e["due_us"])/MICROSECONDS_PER_MILLISECOND
        mcu["source_to_first_goal_ms"].append(source_to_write)
        mcu["due_to_first_goal_start_ms"].append(late)
        mcu["received_to_first_goal_start_ms"].append(delta_us(e["aux_us"],e["received_us"])/MICROSECONDS_PER_MILLISECOND)
        c = commands.get(cmd,{})
        p = c.get("policy") or {}
        policy = lookup.get((c.get("motion_generation"),p.get("policy_steps")),{})
        clues = []
        if late > SCHEDULING_CLUE_MS: clues.append("MCU due-to-write scheduling/bus wait")
        if policy.get("commit_mutex_wait_ms",0) > SCHEDULING_CLUE_MS: clues.append("host commit mutex wait")
        elif policy.get("post_inference_lock_wait_ms",0) > SCHEDULING_CLUE_MS: clues.append("host inference-return-to-commit delay")
        if policy.get("inference_wall_ms",0)-policy.get("inference_thread_cpu_ms",0) > SCHEDULING_CLUE_MS:
            clues.append("inference wall time exceeds calling-thread CPU; scheduling/native wait candidate")
        if policy.get("feedback_age_ms",0) > FEEDBACK_AGE_CLUE_MS: clues.append("source feedback already old at snapshot")
        outliers.append(dict(command_sequence=cmd, source_to_first_goal_ms=source_to_write,
            due_to_write_start_ms=late, policy_steps=p.get("policy_steps"),
            inference_wall_ms=policy.get("inference_wall_ms"),
            post_inference_lock_wait_ms=policy.get("post_inference_lock_wait_ms"), clues=clues))
    end = next((r for r in reversed(records) if r.get("type") == "capture_end"),{})
    warnings = []
    if not batches: warnings.append("No MZL1 acknowledgement/events: MCU may not support this profile; do not infer zero drops.")
    if losses and sum(losses.values()): warnings.append("MCU recording loss: event coverage is incomplete.")
    if not end: warnings.append("Missing capture_end: file may be truncated.")
    if end.get("dropped",0): warnings.append("Host recording queue lost records.")
    if meta.get("profile") == "latency" and not end.get("latency_mcu_drained"):
        warnings.append("No final MCU drain acknowledgement; tail events may be missing.")
    matched_sequences = commands.keys() & first_goal.keys()
    return dict(profile=meta.get("profile"),generation=generation,walk_inference=meta.get("walk_inference"),
        status_ab=status_experiment(records, commands, first_goal),host_ms={k:summary(v) for k,v in host.items()},
        mcu_ms={k:summary(v) for k,v in mcu.items()},mcu_events=dict(codes),mcu_recording_dropped=sum(losses.values()),
        duplicate_events=duplicates,unmatched_command_sequences=len(unmatched),
        commands_sent=len(commands), commands_with_first_goal=len(matched_sequences),
        commands_above_12_ms=sum(delta_us(first_goal[seq]["event_us"], first_goal[seq]["sample_us"])
                                 > 12 * MICROSECONDS_PER_MILLISECOND for seq in matched_sequences),
        discarded_commands=sorted(terminals,key=lambda r:-r["arrival_lateness_ms"])[:DISCARDED_COMMANDS_LISTED],
        worst_commands=sorted(outliers,key=lambda r:-r["source_to_first_goal_ms"])[:WORST_COMMANDS_LISTED],warnings=warnings,
        interpretation=["All durations use a single clock domain; no host minus MCU timestamp subtraction.",
        "source-to-due (TIMED_TARGET_APPLY_DELAY_US, 0 = apply on arrival) includes upstream stages; never add it again to inference/transport.",
        "CPU vs wall time gives diagnostic clues, not proof of OS scheduling or CPU throttling.",
        "Transport residual subtracts host elapsed time from MCU elapsed time; it combines both link directions, queues and MCU admission, with clock-rate error. It is not one-way latency.",
        "Repeated goal writes are counted; first-goal latency uses the earliest recorded write per command.",
        "If a first write was lost, the earliest recorded write may overestimate first-write latency."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    parser.add_argument("--generation",type=int)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    records = [json.loads(l) for l in args.capture.read_text().splitlines() if l.strip()]
    result = json.dumps(analyze(records,args.generation),indent=2,ensure_ascii=False)
    if args.out: args.out.write_text(result+"\n")
    print(result)


if __name__ == "__main__":
    main()
