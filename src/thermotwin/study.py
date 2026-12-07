"""Evidence for the explanatory interface, read from frozen project artifacts."""
import json
import xml.etree.ElementTree as ET
from . import ROOT, INPUTS, STATES, DT
from .data import metadata
from .registry import release


def study_evidence():
    manifest = metadata('data_manifest'); splits = metadata('splits')
    diagnostics = json.loads((ROOT / 'artifacts/diagnostics.json').read_text(encoding='utf-8'))
    suites=ET.parse(ROOT/'artifacts/test-results.xml').getroot().iter('testsuite')
    checks=list(suites)
    startup=json.loads((ROOT/'artifacts/startup_validation.json').read_text(encoding='utf-8'))
    observability_path=ROOT/'artifacts/observability_validation.json'
    observability=json.loads(observability_path.read_text(encoding='utf-8')) if observability_path.exists() else None
    integration_path=ROOT/'artifacts/integration_validation.json'
    integration=json.loads(integration_path.read_text(encoding='utf-8')) if integration_path.exists() else None
    return {
        'source': manifest['source'], 'license': 'CC BY-SA 4.0',
        'sha256': manifest['sha256'], 'rows': manifest['rows'],
        'profiles': len(manifest['profile_lengths']), 'dt_s': DT,
        'inputs': INPUTS, 'targets': STATES,
        'splits': {name: {'ids': ids, 'profiles': len(ids),
                         'rows': sum(manifest['profile_lengths'][str(pid)] for pid in ids)}
                   for name, ids in splits.items()},
        'observer_test': diagnostics['observer_test'],
        'observer_calibration': diagnostics['observer_calibration'],
        'selection': release(),
        'verification': {'tests':sum(int(s.get('tests',0)) for s in checks),
                         'failures':sum(int(s.get('failures',0))+int(s.get('errors',0)) for s in checks),
                         'startup_independent_temperature_error_c':startup['radau_dop853_max_error']['temperature_c'],
                         'observability_independent_error_c':observability['independent_dop853_max_error_c'] if observability else None},
        'integration_verification': integration and {k:integration[k] for k in ['cases','worst','passed','scope']},
    }
