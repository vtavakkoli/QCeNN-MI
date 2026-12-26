"""One compact inverse-action echo, locally or on a selected MQSS resource."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from qiskit import qasm3
from qiskit.providers import JobStatus

from .hardware import (
    build_compact_inverse,
    compile_native,
    fixture,
    read_echo_counts,
    run_verification,
)


def connect():
    token = os.environ.get("MQSS_TOKEN", "").strip()
    if not token:
        raise ValueError("Set MQSS_TOKEN in your environment")
    from mqss.qiskit_adapter import MQSSQiskitAdapter

    return MQSSQiskitAdapter(token=token)


def prepare(size):
    matrix = fixture(size, "dense_spd")
    rhs = np.ones(size) / np.sqrt(size)
    operation = build_compact_inverse(matrix, tolerance=1e-6)
    reference = np.linalg.solve(matrix, rhs)
    circuit = operation.circuit(rhs, verification_state=reference)
    circuit.measure_all()
    # Decompose custom preparation gates for portable QASM. MQSS maps to hardware.
    native = compile_native(circuit, topology="all_to_all")
    qasm3.dumps(native)
    return native, int(operation.resource_report["data_qubits"])


def submit(adapter, name, circuit, shots, timeout):
    candidates = adapter.backends(name=name, online=True)
    if len(candidates) != 1 or candidates[0].name != name:
        raise ValueError("Requested resource unavailable or offline")
    backend = candidates[0]
    try:
        capacity = backend.num_qubits
    except NotImplementedError:
        capacity = backend.client.get_resource_info(name).qubits
    if not capacity or circuit.num_qubits > capacity:
        raise ValueError("Insufficient or unknown backend capacity")
    job = backend.run(circuit, shots=shots)
    job_id = str(job.job_id())
    print(f"MQSS job {job_id}", file=sys.stderr, flush=True)
    deadline = time.monotonic() + timeout
    while True:
        status = job.status()
        if status == JobStatus.DONE:
            return job.result().get_counts(), job_id
        if status in (JobStatus.CANCELLED, JobStatus.ERROR):
            raise RuntimeError(f"MQSS job {job_id} ended with {status.name}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Job {job_id} may still be running. Check before resubmitting.")
        time.sleep(3)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List accessible online resources")
    mode.add_argument("--submit", metavar="RESOURCE", help="Send one job to this MQSS resource")
    parser.add_argument("--size", type=int, choices=[2, 4, 10, 100], default=2)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--output", type=Path, help="Create a new JSON report")
    args = parser.parse_args(argv)
    if not 1 <= args.shots <= 100000 or args.timeout < 1:
        parser.error("Use 1–100000 shots and a positive timeout")
    if args.list:
        print(json.dumps([b.name for b in connect().backends(online=True)]))
        return
    if args.output and args.output.exists():
        parser.error("Output already exists")
    circuit, data = prepare(args.size)
    if args.submit is not None:
        counts, job_id = submit(connect(), args.submit, circuit, args.shots, args.timeout)
    else:
        counts, job_id = run_verification(circuit, shots=args.shots)
    if sum(counts.values()) != args.shots or any(
        len(key.replace(" ", "")) != circuit.num_clbits or set(key) - set("01 ") or value < 0
        for key, value in counts.items()
    ):
        raise ValueError("Unexpected count format or shot total")
    report = {
        "provider": "mqss" if args.submit else "local-aer",
        "backend": args.submit or "aer_simulator",
        "job_id": job_id,
        "fixture": "dense_spd",
        "size": args.size,
        "submitted_width": circuit.num_qubits,
        "submitted_depth": circuit.depth(),
        "data_qubits": data,
        "echo": read_echo_counts(counts, data_qubits=data, total_qubits=circuit.num_clbits),
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            print(text, file=stream)


if __name__ == "__main__":
    main()
