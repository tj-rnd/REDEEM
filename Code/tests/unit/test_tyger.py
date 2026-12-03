"""Binary transfer, service binding and safe resume via a fake Tyger CLI."""

import json
from pathlib import Path

import pytest

from redeem import TygerRuntime


def runtime():
    return TygerRuntime(server_url='https://example.invalid',image='approved/model:v1',model_sha256='a'*64)


def cli(monkeypatch,status='Succeeded'):
    calls=[]
    def command(self,args,*,stdin=None,stdout=None,timeout=60):
        calls.append(args)
        if args==['--version']:return 'test'
        if args==['login','status']:return 'You are logged in to https://example.invalid as test'
        if args[:2]==['buffer','create']:return 'buffer-'+str(len(calls))
        if args[:2]==['buffer','write']:
            assert stdin.read()==b'NPY\x00\xff\r\n'
            return ''
        if args[:2]==['run','create']:return '42'
        if args[:2]==['run','show']:return json.dumps({'status':status})
        if args[:2]==['buffer','read']:stdout.write(b'NPZ\x00\xff\r\n');return ''
        raise AssertionError(args)
    monkeypatch.setattr(TygerRuntime,'_command',command)
    return calls


def test_binary_transport_resume_and_payload_identity(tmp_path,monkeypatch):
    calls=cli(monkeypatch);p=tmp_path/'input.npy';p.write_bytes(b'NPY\x00\xff\r\n')
    output,record=runtime().run_inference(p,tmp_path,'worker')
    assert output.read_bytes()==b'NPZ\x00\xff\r\n' and record['run_id']=='42'
    runtime().run_inference(p,tmp_path,'worker')
    assert sum(c[:2]==['run','create'] for c in calls)==1
    assert sum(c[:2]==['buffer','write'] for c in calls)==1
    assert sum(c[:2]==['buffer','read'] for c in calls)==1
    p.write_bytes(b'changed')
    with pytest.raises(ValueError,match='different input'):runtime().run_inference(p,tmp_path,'worker')


def test_wrong_service_does_not_touch_buffers(tmp_path,monkeypatch):
    calls=cli(monkeypatch)
    r=TygerRuntime(server_url='https://other.invalid',image='image',model_sha256='a'*64)
    p=tmp_path/'input.npy';p.write_bytes(b'NPY\x00\xff\r\n')
    with pytest.raises(RuntimeError,match='configured service'):r.run_inference(p,tmp_path,'worker')
    assert not any(c[0]=='buffer' for c in calls)


def test_terminal_failure_and_uncertain_submission_do_not_duplicate(tmp_path,monkeypatch):
    calls=cli(monkeypatch,'Failed');p=tmp_path/'input.npy';p.write_bytes(b'NPY\x00\xff\r\n')
    for _ in range(2):
        with pytest.raises(RuntimeError,match='no automatic resubmission'):runtime().run_inference(p,tmp_path,'worker')
    assert sum(c[:2]==['run','create'] for c in calls)==1
    state_path=tmp_path/'tyger_state.json';state=json.loads(state_path.read_text())
    state.pop('run_id');state['stage']='submission_pending';state_path.write_text(json.dumps(state))
    with pytest.raises(RuntimeError,match='reconcile'):runtime().run_inference(p,tmp_path,'worker')
    assert sum(c[:2]==['run','create'] for c in calls)==1


def test_atomic_state_update_retries_transient_onedrive_lock(tmp_path,monkeypatch):
    from redeem.execution import tyger
    real=tyger.os.replace;calls=[]
    def locked(a,b):
        calls.append(True)
        if len(calls)<3:raise PermissionError('sharing violation')
        real(a,b)
    monkeypatch.setattr(tyger.os,'replace',locked)
    monkeypatch.setattr(tyger.time,'sleep',lambda seconds:None)
    tyger.write_json(tmp_path/'state.json',{'run_id':'42'})
    assert json.loads((tmp_path/'state.json').read_text())=={'run_id':'42'} and len(calls)==3


@pytest.mark.parametrize('windows_flag',(None,0x08000000))
@pytest.mark.parametrize('download',(False,True))
def test_command_hides_console_and_preserves_binary_pipes(monkeypatch,windows_flag,download):
    import io,subprocess
    from types import SimpleNamespace
    if windows_flag is None:monkeypatch.delattr(subprocess,'CREATE_NO_WINDOW',raising=False)
    else:monkeypatch.setattr(subprocess,'CREATE_NO_WINDOW',windows_flag,raising=False)
    uploaded=io.BytesIO(b'NPY\x00\xff\r\n');output=io.BytesIO() if download else None
    def run(command,**kwargs):
        assert command==['tyger','buffer','read']
        assert kwargs['creationflags']==(windows_flag or 0)
        assert kwargs['stdin'] is uploaded and uploaded.read()==b'NPY\x00\xff\r\n'
        assert kwargs['stderr'] is subprocess.PIPE and kwargs['timeout']==17 and not kwargs['check']
        assert not kwargs.get('text') and not kwargs.get('shell')
        if download:
            assert kwargs['stdout'] is output
            output.write(b'NPZ\x00\xff\r\n')
        else:assert kwargs['stdout'] is subprocess.PIPE
        return SimpleNamespace(returncode=0,stdout=b'ok\n')
    monkeypatch.setattr(subprocess,'run',run)
    result=runtime()._command(['buffer','read'],stdin=uploaded,stdout=output,timeout=17)
    assert result==('' if download else 'ok')
    if download:assert output.getvalue()==b'NPZ\x00\xff\r\n'


def test_hidden_command_error_stays_sanitized(monkeypatch):
    import subprocess
    from types import SimpleNamespace
    monkeypatch.setattr(subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=2,stdout=b'',stderr=b'secret-signed-url'))
    with pytest.raises(RuntimeError,match='exit 2') as error:runtime()._command(['run','show','42'])
    assert 'secret-signed-url' not in str(error.value)


@pytest.mark.skipif(__import__('os').name!='nt',reason='Windows console attachment check')
def test_windows_child_has_no_console():
    import sys
    probe=TygerRuntime(server_url='https://example.invalid',image='unused',model_sha256='a'*64,executable=sys.executable)
    assert probe._command(['-c','import ctypes; print(ctypes.windll.kernel32.GetConsoleWindow())'])=='0'


@pytest.mark.parametrize('wrong_service',(False,True))
def test_cancel_only_recorded_run_and_explicit_retry_after_confirmed_cancel(tmp_path,monkeypatch,wrong_service):
    from threading import Event
    from redeem.execution.control import ProcessingCancelled
    cancel=Event();calls=[];created=[];canceled=[];payload=tmp_path/'input.npy';payload.write_bytes(b'NPY-test')
    def command(self,args,*,stdin=None,stdout=None,timeout=60,cancel=None):
        calls.append(args)
        if args==['--version']:return 'test'
        if args==['login','status']:
            service='https://other.invalid' if wrong_service and signal.is_set() else 'https://example.invalid'
            return 'You are logged in to '+service+' as test'
        if args[:2]==['buffer','create']:return 'buffer-'+str(len(calls))
        if args[:2]==['buffer','write']:stdin.read();return ''
        if args[:2]==['run','create']:
            value=str(42+len(created));created.append(value);return value
        if args[:2]==['run','cancel']:canceled.append(args[2]);return ''
        if args[:2]==['run','show']:
            if args[2]=='42' and not canceled:signal.set();return json.dumps({'status':'Running'})
            return json.dumps({'status':'Canceled' if args[2]=='42' else 'Succeeded'})
        if args[:2]==['buffer','read']:stdout.write(b'complete-result');return ''
        raise AssertionError(args)
    signal=cancel
    monkeypatch.setattr(TygerRuntime,'_command',command)
    messages=[]
    with pytest.raises(ProcessingCancelled) as stopped:runtime().run_inference(payload,tmp_path,'worker',cancel=cancel,progress=messages.append)
    state=json.loads((tmp_path/'tyger_state.json').read_text(encoding='utf-8'))
    assert state['run_id']=='42' and created==['42']
    assert stopped.value.remote_uncertain is wrong_service
    assert canceled==([] if wrong_service else ['42'])
    assert not (tmp_path/'results.npz').exists()
    if not wrong_service:
        assert state['remote_status']=='Canceled'
        output,record=runtime().run_inference(payload,tmp_path,'worker',cancel=Event(),progress=messages.append)
        assert record['run_id']=='43' and created==['42','43'] and output.read_bytes()==b'complete-result'
        assert len(list(tmp_path.glob('canceled-*.json')))==1
        assert any('uploading' in value for value in messages) and any('run 42' in value for value in messages)


def test_cancel_upload_never_submits_and_retains_attempt_evidence(tmp_path,monkeypatch):
    from threading import Event
    from redeem.execution.control import ProcessingCancelled
    signal=Event();calls=[]
    def command(self,args,*,stdin=None,stdout=None,timeout=60,cancel=None):
        calls.append(args)
        if args==['--version']:return 'test'
        if args==['login','status']:return 'You are logged in to https://example.invalid as test'
        if args[:2]==['buffer','create']:return 'buffer-'+str(len(calls))
        if args[:2]==['buffer','write']:signal.set();raise ProcessingCancelled()
        raise AssertionError(args)
    monkeypatch.setattr(TygerRuntime,'_command',command)
    path=tmp_path/'input.npy';path.write_bytes(b'input')
    with pytest.raises(ProcessingCancelled):runtime().run_inference(path,tmp_path,'worker',cancel=signal)
    state=json.loads((tmp_path/'tyger_state.json').read_text(encoding='utf-8'))
    assert state['stage']=='canceled_before_submission' and not state.get('run_id')
    assert not any(args[:2]==['run','create'] for args in calls)


def test_cancellable_command_preserves_actual_binary_streams(tmp_path):
    import sys
    from threading import Event,Timer
    from redeem.execution.control import ProcessingCancelled
    runner=TygerRuntime(server_url='https://example.invalid',image='unused',model_sha256='a'*64,executable=sys.executable)
    source=tmp_path/'binary.in';target=tmp_path/'binary.out';source.write_bytes(bytes(range(256))*30)
    with source.open('rb') as inp,target.open('wb') as out:
        runner._command(['-c','import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())'],stdin=inp,stdout=out,cancel=Event())
    assert target.read_bytes()==source.read_bytes()
    signal=Event();timer=Timer(.4,signal.set);timer.start()
    try:
        with pytest.raises(ProcessingCancelled):runner._command(['-c','import time; time.sleep(60)'],cancel=signal)
    finally:timer.cancel()


@pytest.mark.parametrize('field,value',(('attempt','../../outside'),('run_id','--help')))
def test_invalid_cancel_state_cannot_redirect_archive_or_cancel_command(tmp_path,monkeypatch,field,value):
    calls=cli(monkeypatch,'Canceled');path=tmp_path/'input.npy';path.write_bytes(b'NPY\x00\xff\r\n')
    with pytest.raises(RuntimeError):runtime().run_inference(path,tmp_path,'worker')
    state_path=tmp_path/'tyger_state.json';state=json.loads(state_path.read_text(encoding='utf-8'))
    state[field]=value;state_path.write_text(json.dumps(state),encoding='utf-8');calls.clear()
    with pytest.raises(ValueError,match='Invalid recorded Tyger'):runtime().run_inference(path,tmp_path,'worker')
    assert not any(args[:2]==['run','cancel'] for args in calls)
    assert not list(tmp_path.glob('canceled-*.json'))
