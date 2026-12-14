"""Idle-only experiment barriers; writes separate rank reports, then rank0 index."""
import json
from pathlib import Path


def run(scheduler, action, report_path):
    sparse = scheduler.tree_cache.granulekv_sparse
    context = sparse.tp_context
    states=context.gather('experiment-preflight',dict(action=action,
        idle=scheduler.is_fully_idle() and not sparse.sessions and not sparse.resources.active,
        phase=sparse.experiment_phase,prefixes=len(sparse.prefix_catalog.records)))
    if any(s['action']!=action or not s['idle'] for s in states):
        raise RuntimeError('experiment boundary requires an idle engine on every rank')
    if any((s['phase'],s['prefixes'])!=(states[0]['phase'],states[0]['prefixes']) for s in states):
        raise RuntimeError('TP experiment phase/catalog disagree')
    local_path = f'{report_path}.rank-{context.rank}.json' if report_path else None
    context.in_control=True
    try:
        def execute():
            if not action.startswith("corpus-"):
                return scheduler.granulekv_experiment(action, local_path)
            from . import corpus
            catalog = sparse.prefix_catalog
            connector = sparse.runtime.connector
            sparse.runtime.drain()
            checksum = None
            if action == "corpus-export" and connector.corpus_build:
                corpus.require(sparse.experiment_phase == "cold", "export before cold")
                checksum = corpus.export(catalog, context.rank, connector.identity["deployment_id"])
            elif action == "corpus-import" and not connector.corpus_build:
                corpus.restore(catalog, context.rank)
            elif action.startswith("corpus-group-") and not connector.corpus_build:
                scheduler.granulekv_experiment("cold")
                corpus.activate(catalog, action.removeprefix("corpus-group-"))
            else:
                raise ValueError("unexpected TP2 corpus action")
            scheduler.granulekv_experiment("status", local_path)
            if checksum:
                path = Path(local_path)
                path.write_text(json.dumps(dict(json.loads(path.read_text()), manifest=checksum)))
        context.stage('experiment:'+action, execute)
    finally:
        context.in_control=False
    if report_path is not None:
        local=json.loads(Path(local_path).read_text())
        reports=context.gather('experiment-reports',local)
        if context.rank==0:
            # Preserve existing keys for the test control API; details are per rank.
            report=dict(reports[0],tp_size=2,ranks=reports)
            Path(report_path).write_text(json.dumps(report,indent=2)+'\n')
