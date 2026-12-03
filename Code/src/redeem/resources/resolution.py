"""Offline configured-resource selection; no readiness probes or legacy fallback."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
from .storage import ProfileStore
from .validation import validate_profiles, _service_url, OPERATIONS


@dataclass(frozen=True)
class ConfiguredResource:
    """Detached saved resource/binding/auth selection, not live-access evidence."""
    resource: dict
    binding: dict
    auth: dict
    operation: str

    @property
    def label(self):
        return f'{self.resource["name"]} [{self.binding["id"]}]'

    @property
    def model_name(self):
        return self.binding['runtime'].get('model_name')

    def runtime(self):
        """Construct an existing CORE adapter from this binding, never connect."""
        rt=deepcopy(self.binding['runtime']);kind=rt.pop('kind')
        if kind=='local_python':return None
        if kind in ('local_bart','ssh_bart'):
            from ..reconstruction import BartRuntime,SshBartRuntime
            rt['temporary_root']=Path(rt['temporary_root'])
            if kind=='local_bart':return BartRuntime(**rt)
            return SshBartRuntime(**rt,host=self.auth['username']+'@'+self.resource['endpoint'],
                identity_file=self.auth.get('identity_file'))
        if kind=='tyger':
            from ..execution import TygerRuntime
            rt.pop('run_root')
            return TygerRuntime(server_url=_service_url(self.resource['endpoint'],'resource.endpoint'),**rt)
        if kind=='ssh_snraware':
            from ..denoising import SshSnrawareRuntime
            rt['launcher']=rt.pop('executable')
            return SshSnrawareRuntime(**rt,host=self.auth['username']+'@'+self.resource['endpoint'],
                identity_file=self.auth.get('identity_file'))
        raise ValueError('No implemented adapter for configured backend')

    def provenance(self):
        records=(self.resource,self.binding,self.auth)
        return {'resource_id':self.resource['id'],'binding_id':self.binding['id'],
                'auth_id':self.auth['id'],'resource_name':self.resource['name'],
                'configuration_sha256':hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest(),
                'status':'configured; live readiness not established'}


def configured_resources(records, operation):
    """Only enabled resources, bindings and auth declaring the operation.

    Structure/compatibility is checked offline. Missing binding never resolves;
    unsaved editor drafts and standalone maraca/tyger JSON settings are not read.
    """
    checked=validate_profiles(records)
    resources={r['id']:r for r in checked if r['record_type']=='resource'}
    auth={r['id']:r for r in checked if r['record_type']=='auth'}
    result=[]
    for binding in checked:
        if binding['record_type']!='binding' or not binding['enabled']:continue
        resource=resources[binding['resource_id']];login=auth[binding['auth_id']]
        if not resource['enabled'] or not login.get('enabled',True):continue
        if operation not in resource['declared_operations']:continue
        if operation not in OPERATIONS[binding['runtime']['kind']]:continue
        result.append(ConfiguredResource(deepcopy(resource),deepcopy(binding),deepcopy(login),operation))
    return tuple(sorted(result,key=lambda r:r.label))


def configured_store():
    """Same default local file as the Resource Manager; optional shared catalogues."""
    path=os.environ.get('REDEEM_RESOURCE_PROFILES')
    shared=json.loads(os.environ.get('REDEEM_RESOURCE_CATALOGUES','[]'))
    if not isinstance(shared,list) or any(not isinstance(p,str) for p in shared):
        raise ValueError('REDEEM_RESOURCE_CATALOGUES must be a JSON list of paths')
    return ProfileStore(Path(path) if path else None,external_paths=[Path(p) for p in shared])
