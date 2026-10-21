"""Dependency-free progress outside timed GPU regions, with a runner side channel."""
import json
import os
from pathlib import Path
import sys
import shutil
import time


def duration(seconds):
    if seconds is None:return '--:--'
    seconds=max(0,int(seconds));hours,seconds=divmod(seconds,3600);minutes,seconds=divmod(seconds,60)
    return f'{hours:d}:{minutes:02d}:{seconds:02d}' if hours else f'{minutes:02d}:{seconds:02d}'


class Display:
    def __init__(self,stream=None,interval=10):
        self.stream=stream or sys.stderr;self.interval=interval
        self.tty=self.stream.isatty();self.last_time=None;self.last_width=0

    def show(self,label,state=None,elapsed=0,force=False):
        now=time.monotonic()
        if not force and self.last_time is not None and now-self.last_time<(1 if self.tty else self.interval):return
        state=state or {};done=state.get('completed',0);total=state.get('total',0)
        fraction=min(1,max(0,done/total)) if total else 0
        bar='#'*int(fraction*20)+'-'*(20-int(fraction*20))
        elapsed=state.get('elapsed_seconds',elapsed)
        eta=state.get('eta_seconds')
        text=f'{label} [{bar}] {done:g}/{total:g} {fraction:5.1%} {state.get("unit","work")} | elapsed {duration(elapsed)} | ETA~ {duration(eta)} | {state.get("detail","")}'
        if self.tty:
            compact='#'*int(fraction*10)+'-'*(10-int(fraction*10))
            text=f'{label[:24]} [{compact}] {fraction:5.1%} {done:g}/{total:g} | {duration(elapsed)} ETA~{duration(eta)} | {state.get("detail","")}'
            text=text[:max(1,shutil.get_terminal_size((120,20)).columns-1)]
            self.stream.write('\r'+text.ljust(self.last_width));self.stream.flush();self.last_width=len(text)
        else:print(text,file=self.stream,flush=True)
        self.last_time=now

    def close(self):
        if self.tty and self.last_time is not None:print(file=self.stream,flush=True)


class Progress:
    """Call set/advance only before/after timing, never inside measured kernels."""
    def __init__(self,total,unit='work',label='progress'):
        self.total=total;self.unit=unit;self.label=label;self.completed=0
        self.started=time.monotonic();self.path=os.environ.get('FLASHDECODING_PROGRESS_FILE')
        self.display=None if self.path else Display()
        self.detail='starting';self.emit(force=True)

    def set(self,completed=None,detail=None,force=False):
        if completed is not None:self.completed=min(self.total,max(0,completed))
        if detail is not None:self.detail=detail
        self.emit(force)

    def advance(self,count=1,detail=None):
        self.set(self.completed+count,detail)

    def emit(self,force=False):
        elapsed=time.monotonic()-self.started
        eta=elapsed*(self.total-self.completed)/self.completed if self.completed>0 else None
        state=dict(completed=self.completed,total=self.total,unit=self.unit,detail=self.detail,
                   elapsed_seconds=elapsed,eta_seconds=eta,pid=os.getpid())
        if self.path:
            path=Path(self.path);path.parent.mkdir(parents=True,exist_ok=True)
            temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
            temp.write_text(json.dumps(state)+'\n');os.replace(temp,path)
        else:self.display.show(self.label,state,force=force)

    def finish(self,detail='completed'):
        self.set(self.total,detail,force=True)
        if self.display:self.display.close()


def read_state(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return None
